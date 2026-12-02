#include "features.h"
#include "active_model.h"
#include <math.h>

// Compute 8 tilt-invariant statistics on a DC-removed (zero-mean) 1D sample buffer.
static void channel_stats(const float *data, int n, float out[8]) {
  if (n <= 0) {
    for (int k = 0; k < 8; k++) out[k] = 0.0f;
    return;
  }

  float sum = 0.0f;
  for (int i = 0; i < n; i++) {
    sum += data[i];
  }
  float mean = sum / n;

  // Subtract window DC mean before computing dynamic statistics to ensure tilt invariance.
  float var = 0.0f, abs_sum = 0.0f;
  float first_ac = data[0] - mean;
  float mn = first_ac, mx = first_ac;
  int zc = 0;

  for (int i = 0; i < n; i++) {
    float ac = data[i] - mean;
    var     += ac * ac;
    abs_sum += fabsf(ac);
    if (ac < mn) mn = ac;
    if (ac > mx) mx = ac;
    if (i > 0 && (((data[i - 1] - mean) >= 0.0f) != (ac >= 0.0f))) {
      zc++;
    }
  }
  var /= n;
  float std_val = sqrtf(var);

  out[0] = 0.0f;            // DC component zeroed for orientation invariance
  out[1] = std_val;
  out[2] = std_val;         // Dynamic AC RMS equals std after DC removal
  out[3] = mn;
  out[4] = mx;
  out[5] = mx - mn;
  out[6] = abs_sum / n;
  out[7] = (n > 1) ? ((float)zc / n) : 0.0f;
}

// Compute 32 tilt-invariant channel statistics and 1 AC burstiness metric from a 119-sample window.
void features_extract(const AccelWindow &w, float out[N_FEATURES]) {
  int n = w.count;
  if (n > WINDOW_SAMPLES) n = WINDOW_SAMPLES;
  if (n < 1) n = 1;

  float mag[WINDOW_SAMPLES];
  float mag_sum = 0.0f;
  for (int i = 0; i < n; i++) {
    mag[i] = sqrtf(w.ax[i] * w.ax[i] + w.ay[i] * w.ay[i] + w.az[i] * w.az[i]);
    mag_sum += mag[i];
  }
  float mag_mean = mag_sum / n;

  channel_stats(w.ax, n, &out[0]);
  channel_stats(w.ay, n, &out[8]);
  channel_stats(w.az, n, &out[16]);
  channel_stats(mag,  n, &out[24]);

  const int SUB_N = 12;
  int n_subs = (n + SUB_N - 1) / SUB_N;
  if (n_subs > 16) n_subs = 16;
  float sub_rms[16];
  float sub_sum = 0.0f;

  // Compute burstiness on DC-removed magnitude so static gravity does not mask vibration envelope.
  for (int s = 0; s < n_subs; s++) {
    int start = s * SUB_N;
    int end   = start + SUB_N;
    if (end > n) end = n;
    int cnt = end - start;

    float sq = 0.0f;
    for (int i = start; i < end; i++) {
      float ac = mag[i] - mag_mean;
      sq += ac * ac;
    }
    sub_rms[s] = sqrtf(sq / cnt);
    sub_sum += sub_rms[s];
  }

  float sub_mean = sub_sum / n_subs;
  float sub_var  = 0.0f;
  for (int s = 0; s < n_subs; s++) {
    float d = sub_rms[s] - sub_mean;
    sub_var += d * d;
  }
  out[32] = sqrtf(sub_var / n_subs);
}

// In-place Z-score standardization: (f - NORM_MEAN) / NORM_STD.
void features_normalize(float f[N_FEATURES]) {
  for (int i = 0; i < N_FEATURES; i++) {
    float s = NORM_STD[i];
    f[i] = (s > 1e-8f) ? (f[i] - NORM_MEAN[i]) / s : 0.0f;
  }
}

// Two-pass variance of a single axis buffer.
static float axis_var(const float *data, int n) {
  float sum = 0.0f;
  for (int i = 0; i < n; i++) {
    sum += data[i];
  }
  float mean = sum / n;
  float var = 0.0f;
  for (int i = 0; i < n; i++) {
    float d = data[i] - mean;
    var += d * d;
  }
  return var / n;
}

// 3D dynamic AC RMS sqrt(var_x + var_y + var_z) to capture both horizontal friction and vertical impacts.
float features_window_rms(const AccelWindow &w) {
  int n = w.count;
  if (n > WINDOW_SAMPLES) n = WINDOW_SAMPLES;
  if (n <= 1) return 0.0f;

  float total_var = axis_var(w.ax, n) + axis_var(w.ay, n) + axis_var(w.az, n);
  return sqrtf(total_var > 0.0f ? total_var : 0.0f);
}
