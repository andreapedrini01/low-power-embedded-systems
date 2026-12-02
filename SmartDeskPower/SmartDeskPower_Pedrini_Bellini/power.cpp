#include "power.h"
#include "config.h"

static uint32_t      last_micros32 = 0;
static uint64_t      high_micros64 = 0;

static bool          active_open = false;
static uint64_t      active_start_us;
static uint64_t      total_active_us;
static uint64_t      total_sleep_us;
static uint64_t      total_sniff_us;

static bool          load_flag = false;
static uint64_t      load_change_us;
static uint64_t      total_load_on_us;
static uint64_t      total_load_off_us;
static unsigned long last_latency_us = 0;

// Extend 32-bit micros() to 64-bit monotonic time to prevent 71.58-minute rollover.
static uint64_t micros64() {
  uint32_t now = (uint32_t)micros();
  if (now < last_micros32) {
    high_micros64 += (1ULL << 32);
  }
  last_micros32 = now;
  return high_micros64 | now;
}

// Reset all timing counters to zero.
void power_init() {
  last_micros32     = (uint32_t)micros();
  high_micros64     = 0;
  active_open       = false;
  total_active_us   = 0;
  total_sleep_us    = 0;
  total_sniff_us    = 0;
  load_flag         = false;
  total_load_on_us  = 0;
  total_load_off_us = 0;
  last_latency_us   = 0;
  load_change_us    = micros64();
}

// Start tracking active CPU execution time.
void power_mark_active_begin() {
  active_start_us = micros64();
  active_open = true;
}

// Stop tracking active CPU time and add delta to total.
void power_mark_active_end() {
  if (!active_open) return;
  total_active_us += micros64() - active_start_us;
  active_open = false;
}

// Sleep for ms milliseconds and log active sleep time.
void power_sleep(unsigned long ms) {
  bool was = active_open;
  if (was) power_mark_active_end();

  uint64_t t0 = micros64();
  delay(ms);
  total_sleep_us += micros64() - t0;

  if (was) power_mark_active_begin();
}

// Sleep for sniffing interval (250 ms) and log sniffing sleep time.
void power_sniff_sleep(unsigned long ms) {
  bool was = active_open;
  if (was) power_mark_active_end();

  uint64_t t0 = micros64();
  delay(ms);
  total_sniff_us += micros64() - t0;

  if (was) power_mark_active_begin();
}

uint64_t power_active_us() { return total_active_us; }
uint64_t power_sleep_us()  { return total_sleep_us; }
uint64_t power_sniff_us()  { return total_sniff_us; }

// Compute board energy in mJ: E = V_BUS * (I_ACTIVE * t_active + I_SLEEP * t_sleep).
float power_board_energy_mj() {
  float a_ms = (float)total_active_us / 1000.0f;
  float s_ms = (float)(total_sleep_us + total_sniff_us) / 1000.0f;
  float e_uj = V_BUS * (I_ACTIVE_MA * a_ms + I_LIGHT_SLEEP_UA * 0.001f * s_ms);
  return e_uj / 1000.0f;
}

// Set load status to ON and accumulate preceding OFF time.
void power_load_on() {
  if (load_flag) return;
  uint64_t now = micros64();
  total_load_off_us += now - load_change_us;
  load_change_us = now;
  load_flag = true;
}

// Set load status to OFF and accumulate preceding ON time.
void power_load_off() {
  if (!load_flag) return;
  uint64_t now = micros64();
  total_load_on_us += now - load_change_us;
  load_change_us = now;
  load_flag = false;
}

uint64_t power_load_on_us()  { return total_load_on_us; }
uint64_t power_load_off_us() { return total_load_off_us; }

// Energy saved by turning off peripherals: E_saved = LOAD_WATTS * t_off * 1000.
float power_load_saved_mj() {
  float off_s = (float)total_load_off_us / 1e6f;
  return LOAD_WATTS * off_s * 1000.0f;
}

// Record inference latency for the summary report.
void power_record_latency(unsigned long lat_us) {
  last_latency_us = lat_us;
}

// Return structured power metrics.
PowerMetrics power_get_metrics() {
  PowerMetrics m;
  m.active_time_ms = total_active_us / 1000;
  m.sleep_time_ms  = total_sleep_us / 1000;
  m.sniff_time_ms  = total_sniff_us / 1000;
  m.total_time_ms  = m.active_time_ms + m.sleep_time_ms + m.sniff_time_ms;

  float total_s = (float)m.total_time_ms / 1000.0f;
  m.duty_cycle_active_pct = (total_s > 0.0f) ? ((float)m.active_time_ms / (total_s * 10.0f)) : 0.0f;
  m.duty_cycle_sleep_pct  = (total_s > 0.0f) ? ((float)m.sleep_time_ms  / (total_s * 10.0f)) : 0.0f;
  m.duty_cycle_sniff_pct  = (total_s > 0.0f) ? ((float)m.sniff_time_ms  / (total_s * 10.0f)) : 0.0f;

  float a_s = (float)total_active_us / 1e6f;
  float s_s = (float)(total_sleep_us + total_sniff_us) / 1e6f;
  m.avg_current_ma     = (total_s > 0.0f) ? ((I_ACTIVE_MA * a_s + (I_LIGHT_SLEEP_UA * 0.001f) * s_s) / total_s) : 0.0f;
  m.avg_power_mw       = m.avg_current_ma * V_BUS;
  m.energy_consumed_mj = power_board_energy_mj();

  return m;
}

// Print timing, duty cycle, and energy summary to serial.
void power_print_summary() {
  uint64_t now = micros64();
  if (active_open) {
    total_active_us += now - active_start_us;
    active_start_us = now;
  }
  if (load_flag) {
    total_load_on_us += now - load_change_us;
  } else {
    total_load_off_us += now - load_change_us;
  }
  load_change_us = now;

  float total_s = (float)(total_active_us + total_sleep_us + total_sniff_us) / 1e6f;
  float duty    = total_s > 0 ? ((float)total_active_us / 1e6f / total_s * 100.0f) : 0.0f;

  Serial.println("--- System Power Summary ---");
  Serial.print("Session Duration:   "); Serial.print(total_s, 1);                              Serial.println(" s");
  Serial.print("Active Processing:  "); Serial.print((unsigned long)(total_active_us / 1000)); Serial.println(" ms");
  Serial.print("Active-Sense Sleep: "); Serial.print((unsigned long)(total_sleep_us / 1000));  Serial.println(" ms");
  Serial.print("Sniffing Sleep:     "); Serial.print((unsigned long)(total_sniff_us / 1000));  Serial.println(" ms");
  Serial.print("CPU Duty Cycle:     "); Serial.print(duty, 2);                                   Serial.println(" %");
  Serial.print("Board Energy:       "); Serial.print(power_board_energy_mj(), 2);                Serial.println(" mJ");
  Serial.print("Last Inference:     ");
  if (last_latency_us > 0) {
    Serial.print(last_latency_us / 1000.0f, 2);
    Serial.print(" ms (");
    Serial.print(last_latency_us);
    Serial.println(" us)");
  } else {
    Serial.println("N/A");
  }

  float on_s  = (float)total_load_on_us  / 1e6f;
  float off_s = (float)total_load_off_us / 1e6f;
  Serial.print("Desk Load ON:       "); Serial.print(on_s, 1);  Serial.println(" s");
  Serial.print("Desk Load OFF:      "); Serial.print(off_s, 1); Serial.println(" s");
  Serial.print("Desk Load Saved:    "); Serial.print(power_load_saved_mj(), 1); Serial.println(" mJ");
}
