#ifndef POWER_H
#define POWER_H

#include <Arduino.h>
#include <stdint.h>

// Metrics struct with 64-bit timing counters to prevent 71-minute overflow.
struct PowerMetrics {
  uint64_t total_time_ms;
  uint64_t active_time_ms;
  uint64_t sleep_time_ms;
  uint64_t sniff_time_ms;
  float duty_cycle_active_pct;
  float duty_cycle_sleep_pct;
  float duty_cycle_sniff_pct;
  float avg_current_ma;
  float avg_power_mw;
  float energy_consumed_mj;
};

// Reset execution and power timing accumulators.
void power_init();

// Track start of active CPU processing.
void power_mark_active_begin();

// Track end of active CPU processing and add elapsed time to total.
void power_mark_active_end();

// Put MCU in sleep for ms milliseconds, tracking sleep time.
void power_sleep(unsigned long ms);

// Sleep for 4 Hz duty-cycled sniffing (250 ms), tracked separately.
void power_sniff_sleep(unsigned long ms);

uint64_t power_active_us();
uint64_t power_sleep_us();
uint64_t power_sniff_us();

// Estimated board energy (mJ) from active/sleep duty cycle.
float power_board_energy_mj();

// Switch load tracker to ON.
void power_load_on();

// Switch load tracker to OFF.
void power_load_off();

uint64_t power_load_on_us();
uint64_t power_load_off_us();

// Estimated load energy saved (mJ) while peripherals were powered OFF.
float power_load_saved_mj();

// Store latency (us) of the last inference call.
void power_record_latency(unsigned long lat_us);

// Return structured power metrics.
PowerMetrics power_get_metrics();

// Print timing, duty cycle, and energy summary to serial.
void power_print_summary();

#endif // POWER_H
