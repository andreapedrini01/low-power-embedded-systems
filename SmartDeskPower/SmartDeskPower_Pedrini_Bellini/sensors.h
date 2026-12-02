#ifndef SENSORS_H
#define SENSORS_H

#include <Arduino.h>
#include "config.h"

// 1-second capture window of 3-axis accelerometer samples (119 Hz).
struct AccelWindow {
  float ax[WINDOW_SAMPLES];
  float ay[WINDOW_SAMPLES];
  float az[WINDOW_SAMPLES];
  int   count;
};

// Initialize LSM9DS1 IMU over I2C. Returns true if communication succeeds.
bool sensors_init();

// Block until WINDOW_SAMPLES (119) are acquired from the IMU.
bool sensors_acquire_window(AccelWindow &w);

// Reset 3-axis baseline to current instantaneous acceleration before entering sniffing mode.
void sensors_sniff_reset();

// Read a single sample with a 12 ms timeout; returns 3D Euclidean delta for 4 Hz sniffing.
float sensors_read_single_delta();

// Read key LSM9DS1 accel/gyro registers directly over Wire1 for runtime diagnostics.
bool sensors_read_imu_regs(uint8_t &ctrl_reg8, uint8_t &ctrl_reg6_xl, uint8_t &fifo_ctrl);

// Print runtime LSM9DS1 register state and suppressed-glitch counters to serial.
void sensors_print_diag();

// Print compact diagnostic summary if an anomalous wake or capture tear occurred.
void sensors_report_window_diag(const AccelWindow &w, float wake_delta);

#endif // SENSORS_H
