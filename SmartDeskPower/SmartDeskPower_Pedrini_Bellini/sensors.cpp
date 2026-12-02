#include "sensors.h"
#include <Arduino_LSM9DS1.h>
#include <Wire.h>
#include <math.h>

static const uint8_t LSM9DS1_AG_ADDR        = 0x6B;
static const uint8_t LSM9DS1_STATUS_REG     = 0x17;
static const uint8_t LSM9DS1_CTRL_REG6_XL   = 0x20;
static const uint8_t LSM9DS1_CTRL_REG8      = 0x22;
static const uint8_t LSM9DS1_CTRL_REG9      = 0x23;
static const uint8_t LSM9DS1_OUT_X_L_XL     = 0x28;
static const uint8_t LSM9DS1_FIFO_CTRL      = 0x2E;

static const uint8_t LSM9DS1_XLDA_BIT       = 0x01;
static const uint8_t LSM9DS1_BDU_BIT        = 0x40;
static const uint8_t LSM9DS1_IF_ADD_INC_BIT = 0x04;
static const uint8_t LSM9DS1_SW_RESET_BIT   = 0x01;

// +/-4g full-scale sensitivity: 4 / 32768 g/LSB.
static const float   ACCEL_SCALE_G          = 4.0f / 32768.0f;
// +/-256 LSB (+/-0.03125 g) byte-tear guard (~0.0220 g, safely below real tearing).
static const int16_t TEAR_LSB_THRESH        = 180;
static const float   SPIKE_CONFIRM_G        = 0.0220f;
static const float   ANOMALY_DIAG_G         = 0.0250f;

static float   prev_ax = 0.0f;
static float   prev_ay = 0.0f;
static float   prev_az = 1.0f;
static int16_t prev_rx = 0;
static int16_t prev_ry = 0;
static int16_t prev_rz = 8192;

static unsigned long diag_sniff_tear_caught   = 0;
static unsigned long diag_sniff_glitch_caught = 0;
static unsigned long diag_win_tear_fixed      = 0;
static bool          win_had_fix              = false;
static int16_t       win_fix_raw[3]           = {0, 0, 0};
static int16_t       win_fix_ver[3]           = {0, 0, 0};

// Read one register from LSM9DS1 accel/gyro block on the internal Wire1 bus.
static bool read_ag_reg(uint8_t reg, uint8_t &val) {
  Wire1.beginTransmission(LSM9DS1_AG_ADDR);
  Wire1.write(reg);
  if (Wire1.endTransmission() != 0) {
    return false;
  }
  if (Wire1.requestFrom(LSM9DS1_AG_ADDR, (size_t)1) != 1 || !Wire1.available()) {
    return false;
  }
  val = (uint8_t)Wire1.read();
  return true;
}

// Write one register in LSM9DS1 accel/gyro block on the internal Wire1 bus.
static bool write_ag_reg(uint8_t reg, uint8_t val) {
  Wire1.beginTransmission(LSM9DS1_AG_ADDR);
  Wire1.write(reg);
  Wire1.write(val);
  return (Wire1.endTransmission() == 0);
}

// Check XLDA (new accelerometer sample ready) with explicit I2C error handling.
static bool accel_data_ready(bool &ready) {
  uint8_t status = 0;
  if (!read_ag_reg(LSM9DS1_STATUS_REG, status)) {
    ready = false;
    return false;
  }
  ready = ((status & LSM9DS1_XLDA_BIT) != 0);
  return true;
}

// Read 6 accelerometer output bytes directly from 0x28 without Arduino_LSM9DS1's 0x80 mask or -1 bug.
static bool read_accel_raw(int16_t &rx, int16_t &ry, int16_t &rz) {
  while (Wire1.available()) {
    Wire1.read();
  }

  Wire1.beginTransmission(LSM9DS1_AG_ADDR);
  Wire1.write(LSM9DS1_OUT_X_L_XL);
  if (Wire1.endTransmission(false) != 0) {
    return false;
  }
  if (Wire1.requestFrom(LSM9DS1_AG_ADDR, (size_t)6) != 6) {
    return false;
  }

  uint8_t buf[6];
  for (int i = 0; i < 6; i++) {
    int b = Wire1.read();
    if (b < 0) {
      return false;
    }
    buf[i] = (uint8_t)b;
  }

  rx = (int16_t)((uint16_t)buf[0] | ((uint16_t)buf[1] << 8));
  ry = (int16_t)((uint16_t)buf[2] | ((uint16_t)buf[3] << 8));
  rz = (int16_t)((uint16_t)buf[4] | ((uint16_t)buf[5] << 8));
  return true;
}

static inline int32_t abs_diff_i16(int16_t a, int16_t b) {
  int32_t d = (int32_t)a - (int32_t)b;
  return (d < 0) ? -d : d;
}

static inline void raw_to_g(int16_t rx, int16_t ry, int16_t rz, float &ax, float &ay, float &az) {
  ax = (float)rx * ACCEL_SCALE_G;
  ay = (float)ry * ACCEL_SCALE_G;
  az = (float)rz * ACCEL_SCALE_G;
}

static inline float dist3d(float x1, float y1, float z1, float x2, float y2, float z2) {
  float dx = x1 - x2;
  float dy = y1 - y2;
  float dz = z1 - z2;
  return sqrtf(dx * dx + dy * dy + dz * dz);
}

// Wait for XLDA, flushing any stale ready bit first when edge_sync is true.
static bool wait_accel_sample(int16_t &rx, int16_t &ry, int16_t &rz, uint32_t timeout_us, bool edge_sync) {
  bool ready = false;
  if (edge_sync && accel_data_ready(ready) && ready) {
    int16_t dx, dy, dz;
    read_accel_raw(dx, dy, dz);
  }

  unsigned long start_us = micros();
  while (true) {
    if (accel_data_ready(ready) && ready) {
      return read_accel_raw(rx, ry, rz);
    }
    if ((unsigned long)(micros() - start_us) > timeout_us) {
      return false;
    }
  }
}

// Print raw 16-bit triplet in hex for byte-tearing diagnostics.
static void print_raw_hex(int16_t rx, int16_t ry, int16_t rz) {
  Serial.print("0x"); Serial.print((uint16_t)rx, HEX);
  Serial.print(",0x"); Serial.print((uint16_t)ry, HEX);
  Serial.print(",0x"); Serial.print((uint16_t)rz, HEX);
}

// Enable Block Data Update (BDU=1), auto-increment (IF_ADD_INC=1), and bypass FIFO mode.
static bool enable_imu_bdu() {
  for (int attempt = 0; attempt < 3; attempt++) {
    uint8_t ctrl8 = 0;
    if (!read_ag_reg(LSM9DS1_CTRL_REG8, ctrl8)) {
      delay(2);
      continue;
    }

    uint8_t next = (ctrl8 | LSM9DS1_BDU_BIT | LSM9DS1_IF_ADD_INC_BIT) & (uint8_t)~LSM9DS1_SW_RESET_BIT;
    if (!write_ag_reg(LSM9DS1_CTRL_REG8, next)) {
      delay(2);
      continue;
    }
    write_ag_reg(LSM9DS1_CTRL_REG9, 0x00);
    write_ag_reg(LSM9DS1_FIFO_CTRL, 0x00);

    uint8_t verify = 0;
    if (read_ag_reg(LSM9DS1_CTRL_REG8, verify) &&
        ((verify & (LSM9DS1_BDU_BIT | LSM9DS1_IF_ADD_INC_BIT)) == (LSM9DS1_BDU_BIT | LSM9DS1_IF_ADD_INC_BIT))) {
      return true;
    }
    delay(2);
  }
  return false;
}

bool sensors_read_imu_regs(uint8_t &ctrl_reg8, uint8_t &ctrl_reg6_xl, uint8_t &fifo_ctrl) {
  return read_ag_reg(LSM9DS1_CTRL_REG8, ctrl_reg8) &&
         read_ag_reg(LSM9DS1_CTRL_REG6_XL, ctrl_reg6_xl) &&
         read_ag_reg(LSM9DS1_FIFO_CTRL, fifo_ctrl);
}

void sensors_print_diag() {
  uint8_t c8 = 0, c6 = 0, fc = 0;
  if (sensors_read_imu_regs(c8, c6, fc)) {
    Serial.print("IMU regs: CTRL_REG8=0x");
    if (c8 < 0x10) Serial.print('0');
    Serial.print(c8, HEX);
    Serial.print(" (BDU=");
    Serial.print((c8 & LSM9DS1_BDU_BIT) ? 1 : 0);
    Serial.print(", INC=");
    Serial.print((c8 & LSM9DS1_IF_ADD_INC_BIT) ? 1 : 0);
    Serial.print(") CTRL_REG6_XL=0x");
    if (c6 < 0x10) Serial.print('0');
    Serial.print(c6, HEX);
    Serial.print(" FIFO_CTRL=0x");
    if (fc < 0x10) Serial.print('0');
    Serial.println(fc, HEX);
  } else {
    Serial.println("IMU regs: read failed");
  }
  Serial.print("IMU diag: sniff_tears=");
  Serial.print(diag_sniff_tear_caught);
  Serial.print(", sniff_glitches=");
  Serial.print(diag_sniff_glitch_caught);
  Serial.print(", win_fixes=");
  Serial.println(diag_win_tear_fixed);
}

// Init LSM9DS1, enable BDU, and store baseline 3-axis gravity reading.
bool sensors_init() {
  if (!IMU.begin()) {
    Serial.println("IMU init failed");
    return false;
  }

  bool bdu_ok = enable_imu_bdu();
  uint8_t c8 = 0, c6 = 0, fc = 0;
  sensors_read_imu_regs(c8, c6, fc);

  if (bdu_ok) {
    Serial.print("IMU ready (LSM9DS1, BDU=1, CTRL_REG8=0x");
  } else {
    Serial.print("WARN: IMU BDU setup failed (CTRL_REG8=0x");
  }
  if (c8 < 0x10) Serial.print('0');
  Serial.print(c8, HEX);
  Serial.print(", CTRL_REG6_XL=0x");
  if (c6 < 0x10) Serial.print('0');
  Serial.print(c6, HEX);
  Serial.print(", FIFO_CTRL=0x");
  if (fc < 0x10) Serial.print('0');
  Serial.print(fc, HEX);
  Serial.println(")");

  sensors_sniff_reset();
  return true;
}

// Reset 3-axis baseline to fresh, verified gravity vector before entering sniffing mode.
void sensors_sniff_reset() {
  int16_t rx = 0, ry = 0, rz = 0;
  if (wait_accel_sample(rx, ry, rz, 15000UL, true)) {
    int16_t vx = 0, vy = 0, vz = 0;
    if (read_accel_raw(vx, vy, vz) && (vx != rx || vy != ry || vz != rz)) {
      rx = vx;
      ry = vy;
      rz = vz;
    }
    prev_rx = rx;
    prev_ry = ry;
    prev_rz = rz;
    raw_to_g(rx, ry, rz, prev_ax, prev_ay, prev_az);
  }
}

// Poll IMU at 119 Hz until a complete window (119 samples) is buffered, with 1500 ms lockup guard.
bool sensors_acquire_window(AccelWindow &w) {
  w.count = 0;
  win_had_fix = false;

  // Flush any stale XLDA sample from prior sleep so sample 0 aligns to a fresh ODR edge.
  bool ready = false;
  if (accel_data_ready(ready) && ready) {
    int16_t dx, dy, dz;
    read_accel_raw(dx, dy, dz);
  }

  unsigned long start_ms = millis();
  int16_t last_rx = 0, last_ry = 0, last_rz = 0;

  while (w.count < WINDOW_SAMPLES) {
    if (accel_data_ready(ready) && ready) {
      int16_t rx = 0, ry = 0, rz = 0;
      if (read_accel_raw(rx, ry, rz)) {
        // Re-read within the same 8.4 ms ODR slot on sample 0 or large axis jumps to reject torn reads.
        bool suspicious = (w.count == 0) ||
                          (abs_diff_i16(rx, last_rx) >= TEAR_LSB_THRESH) ||
                          (abs_diff_i16(ry, last_ry) >= TEAR_LSB_THRESH) ||
                          (abs_diff_i16(rz, last_rz) >= TEAR_LSB_THRESH);
        if (suspicious) {
          int16_t vx = 0, vy = 0, vz = 0;
          if (read_accel_raw(vx, vy, vz) && (vx != rx || vy != ry || vz != rz)) {
            if (w.count > 0) {
              diag_win_tear_fixed++;
              win_had_fix = true;
              win_fix_raw[0] = rx; win_fix_raw[1] = ry; win_fix_raw[2] = rz;
              win_fix_ver[0] = vx; win_fix_ver[1] = vy; win_fix_ver[2] = vz;
            }
            rx = vx;
            ry = vy;
            rz = vz;
          }
        }

        last_rx = rx;
        last_ry = ry;
        last_rz = rz;
        raw_to_g(rx, ry, rz, w.ax[w.count], w.ay[w.count], w.az[w.count]);
        w.count++;
      }
    }
    if (millis() - start_ms > 1500) {
      Serial.println("ERR: sensor acquisition timeout");
      return false;
    }
  }
  return (w.count == WINDOW_SAMPLES);
}

// Single-sample read with same-ODR tear verification and 1-2 ODR confirmation for >0.022 g spikes.
float sensors_read_single_delta() {
  int16_t rx = 0, ry = 0, rz = 0;
  if (!wait_accel_sample(rx, ry, rz, 12000UL, false)) {
    return 0.0f;
  }

  float ax, ay, az;
  raw_to_g(rx, ry, rz, ax, ay, az);
  float delta = dist3d(ax, ay, az, prev_ax, prev_ay, prev_az);

  if (delta < WAKE_DELTA_G) {
    prev_rx = rx; prev_ry = ry; prev_rz = rz;
    prev_ax = ax; prev_ay = ay; prev_az = az;
    return delta;
  }

  // Immediate same-ODR re-read catches mid-read MSB/LSB tearing without extra ODR wait.
  int16_t vx = 0, vy = 0, vz = 0;
  if (read_accel_raw(vx, vy, vz) && (vx != rx || vy != ry || vz != rz)) {
    float vax, vay, vaz;
    raw_to_g(vx, vy, vz, vax, vay, vaz);
    float vdelta = dist3d(vax, vay, vaz, prev_ax, prev_ay, prev_az);
    if (vdelta < WAKE_DELTA_G) {
      diag_sniff_tear_caught++;
      if (delta > ANOMALY_DIAG_G) {
        uint8_t c8 = 0;
        read_ag_reg(LSM9DS1_CTRL_REG8, c8);
        Serial.print("[DIAG] Sniff tear suppressed (CTRL_REG8=0x");
        Serial.print(c8, HEX);
        Serial.print(") d="); Serial.print(delta, 4);
        Serial.print(" raw=["); print_raw_hex(rx, ry, rz);
        Serial.print("] ver=["); print_raw_hex(vx, vy, vz);
        Serial.println("]");
      }
      prev_rx = vx; prev_ry = vy; prev_rz = vz;
      prev_ax = vax; prev_ay = vay; prev_az = vaz;
      return vdelta;
    }
    rx = vx; ry = vy; rz = vz;
    ax = vax; ay = vay; az = vaz;
    delta = vdelta;
  }

  // For >=0.022 g jumps (256 LSB glitch band), require persistence at ODR+1 or ODR+2 (keeps 60 Hz typing).
  if (delta >= SPIKE_CONFIRM_G) {
    int16_t n1x = 0, n1y = 0, n1z = 0;
    if (wait_accel_sample(n1x, n1y, n1z, 12000UL, true)) {
      float n1ax, n1ay, n1az;
      raw_to_g(n1x, n1y, n1z, n1ax, n1ay, n1az);
      float d1 = dist3d(n1ax, n1ay, n1az, prev_ax, prev_ay, prev_az);
      if (d1 >= WAKE_DELTA_G) {
        prev_rx = n1x; prev_ry = n1y; prev_rz = n1z;
        prev_ax = n1ax; prev_ay = n1ay; prev_az = n1az;
        return delta;
      }

      int16_t n2x = 0, n2y = 0, n2z = 0;
      if (wait_accel_sample(n2x, n2y, n2z, 12000UL, true)) {
        float n2ax, n2ay, n2az;
        raw_to_g(n2x, n2y, n2z, n2ax, n2ay, n2az);
        float d2 = dist3d(n2ax, n2ay, n2az, prev_ax, prev_ay, prev_az);
        if (d2 >= WAKE_DELTA_G) {
          prev_rx = n2x; prev_ry = n2y; prev_rz = n2z;
          prev_ax = n2ax; prev_ay = n2ay; prev_az = n2az;
          return delta;
        }

        // Single-sample outlier returned to baseline across two subsequent ODRs; keep clean baseline.
        diag_sniff_glitch_caught++;
        if (delta > ANOMALY_DIAG_G) {
          uint8_t c8 = 0;
          read_ag_reg(LSM9DS1_CTRL_REG8, c8);
          Serial.print("[DIAG] Sniff 1-ODR glitch suppressed (CTRL_REG8=0x");
          Serial.print(c8, HEX);
          Serial.print(") d="); Serial.print(delta, 4);
          Serial.print(" prev=["); print_raw_hex(prev_rx, prev_ry, prev_rz);
          Serial.print("] s1=["); print_raw_hex(rx, ry, rz);
          Serial.print("] s2=["); print_raw_hex(n1x, n1y, n1z);
          Serial.println("]");
        }
        prev_rx = n2x; prev_ry = n2y; prev_rz = n2z;
        prev_ax = n2ax; prev_ay = n2ay; prev_az = n2az;
        return d2;
      }
    }
  }

  prev_rx = rx; prev_ry = ry; prev_rz = rz;
  prev_ax = ax; prev_ay = ay; prev_az = az;
  return delta;
}

void sensors_report_window_diag(const AccelWindow &w, float wake_delta) {
  if (!win_had_fix && wake_delta <= ANOMALY_DIAG_G) {
    return;
  }

  uint8_t c8 = 0;
  read_ag_reg(LSM9DS1_CTRL_REG8, c8);

  if (win_had_fix) {
    Serial.print("[DIAG] Window tear corrected (CTRL_REG8=0x");
    Serial.print(c8, HEX);
    Serial.print(") raw=["); print_raw_hex(win_fix_raw[0], win_fix_raw[1], win_fix_raw[2]);
    Serial.print("] ver=["); print_raw_hex(win_fix_ver[0], win_fix_ver[1], win_fix_ver[2]);
    Serial.println("]");
    win_had_fix = false;
  }

  if (wake_delta > ANOMALY_DIAG_G && w.count > 0) {
    float az_min = w.az[0], az_max = w.az[0];
    for (int i = 1; i < w.count; i++) {
      if (w.az[i] < az_min) az_min = w.az[i];
      if (w.az[i] > az_max) az_max = w.az[i];
    }
    Serial.print("[DIAG] Anomaly wake->gate (CTRL_REG8=0x");
    Serial.print(c8, HEX);
    Serial.print(") wake_delta="); Serial.print(wake_delta, 4);
    Serial.print(" az_range=["); Serial.print(az_min, 4);
    Serial.print(".."); Serial.print(az_max, 4);
    Serial.println("]");
  }
}
