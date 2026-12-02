#!/usr/bin/env python3
"""Cross-Desk Fine-Tuning Pipeline for SmartDeskPower.

Adapts pre-trained MLP weights to a new desk surface by:
1. Loading frozen base weights and normalization constants from model.h.
2. Extracting 33 tilt-invariant (DC-removed) statistical features from calibration windows.
3. Freezing pre-trained Layer 1 (33 -> 12) and Layer 2 (12 -> 6) weights.
4. Optimizing classification output layer weights (6 -> 5) via softmax cross-entropy gradient descent.
5. Exporting the calibrated header model_finetuned.h.

Authors: Andrea Pedrini, Pietro Bellini
"""

import os
import re
import sys
import csv
import math
import argparse

CLASSES = ["idle", "typing", "writing", "handling", "incidental"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
WINDOW_SAMPLES = 119
N_CLASSES = 5
N_FEATURES = 33

L1_IN, L1_OUT = 33, 12
L2_IN, L2_OUT = 12, 6
L3_IN, L3_OUT = 6, 5


def parse_c_array(text, name):
    """Extract float array values from a C header file."""
    match = re.search(rf"{name}\[[^\]]+\]\s*=\s*\{{([^}}]+)\}}", text)
    if not match:
        raise ValueError(f"Array '{name}' not found in base header.")
    return [float(x.replace("f", "").strip()) for x in match.group(1).split(",")]


def load_base_model(base_header):
    """Load pre-trained normalization and MLP weights from base model.h."""
    if not os.path.exists(base_header):
        raise FileNotFoundError(
            f"Base model header '{base_header}' not found. "
            "Train and export model.h before running cross-desk fine-tuning."
        )
    with open(base_header, "r", encoding="utf-8") as f:
        text = f.read()

    return {
        "norm_mean": parse_c_array(text, "NORM_MEAN"),
        "norm_std": parse_c_array(text, "NORM_STD"),
        "w1": parse_c_array(text, "MLP_W1"),
        "b1": parse_c_array(text, "MLP_B1"),
        "w2": parse_c_array(text, "MLP_W2"),
        "b2": parse_c_array(text, "MLP_B2"),
        "w3": parse_c_array(text, "MLP_W3"),
        "b3": parse_c_array(text, "MLP_B3"),
    }


def channel_stats(x):
    """Compute 8 tilt-invariant statistics on a DC-removed 1D array."""
    n = len(x)
    mean_val = sum(x) / n
    centered = [v - mean_val for v in x]
    var_val = sum(v * v for v in centered) / n
    std_val = math.sqrt(var_val)
    rms_val = std_val
    min_val = min(centered)
    max_val = max(centered)
    range_val = max_val - min_val
    mean_abs = sum(abs(v) for v in centered) / n

    zc = sum(1 for i in range(1, n) if (centered[i - 1] >= 0) != (centered[i] >= 0))
    zcr = zc / n

    return [0.0, std_val, rms_val, min_val, max_val, range_val, mean_abs, zcr]


def extract_features(window):
    """Extract 33 tilt-invariant features matching firmware features_extract()."""
    ax = [r[0] for r in window]
    ay = [r[1] for r in window]
    az = [r[2] for r in window]
    mag = [math.sqrt(ax[i]**2 + ay[i]**2 + az[i]**2) for i in range(len(window))]
    mag_mean = sum(mag) / len(mag)
    mag_ac = [v - mag_mean for v in mag]

    feats = []
    feats.extend(channel_stats(ax))
    feats.extend(channel_stats(ay))
    feats.extend(channel_stats(az))
    feats.extend(channel_stats(mag))

    sub_n = 12
    n_subs = int(math.ceil(len(mag_ac) / sub_n))
    sub_rms = []
    for s in range(n_subs):
        start = s * sub_n
        end = min(start + sub_n, len(mag_ac))
        chunk = mag_ac[start:end]
        sub_rms.append(math.sqrt(sum(v * v for v in chunk) / len(chunk)))

    sub_mean = sum(sub_rms) / len(sub_rms)
    sub_var = sum((v - sub_mean)**2 for v in sub_rms) / len(sub_rms)
    feats.append(math.sqrt(sub_var))

    return feats


def load_dataset(dataset_dir):
    """Load CSV files for all 5 classes and segment into 119-sample windows."""
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Dataset directory '{dataset_dir}' not found. "
            "Real recorded calibration data is strictly required; synthetic fallback is disabled."
        )

    windows = []
    labels = []
    for label in CLASSES:
        path = os.path.join(dataset_dir, f"{label}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing required calibration file '{path}'. "
                "Real recorded data is strictly required; synthetic data generation is disabled."
            )
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)
            rows = []
            for r in reader:
                if len(r) >= 3:
                    try:
                        rows.append([float(r[0]), float(r[1]), float(r[2])])
                    except ValueError:
                        pass
        n_win = len(rows) // WINDOW_SAMPLES
        if n_win == 0:
            raise ValueError(
                f"File '{path}' contains only {len(rows)} samples "
                f"(requires at least 1 full window of {WINDOW_SAMPLES} samples)."
            )
        print(f"Loaded '{label}': {n_win} windows ({len(rows)} samples)")
        for w in range(n_win):
            windows.append(rows[w * WINDOW_SAMPLES:(w + 1) * WINDOW_SAMPLES])
            labels.append(CLASS_TO_IDX[label])
    return windows, labels


def forward_frozen_layers(feat_norm, base):
    """Compute layer 2 activations through frozen Layers 1 and 2."""
    w1, b1 = base["w1"], base["b1"]
    w2, b2 = base["w2"], base["b2"]

    h1 = [0.0] * L1_OUT
    for j in range(L1_OUT):
        s = b1[j]
        for i in range(L1_IN):
            s += feat_norm[i] * w1[i * L1_OUT + j]
        h1[j] = s if s > 0.0 else 0.0

    h2 = [0.0] * L2_OUT
    for j in range(L2_OUT):
        s = b2[j]
        for i in range(L2_IN):
            s += h1[i] * w2[i * L2_OUT + j]
        h2[j] = s if s > 0.0 else 0.0

    return h2


def softmax(logits):
    """Numerically stable softmax normalization."""
    mx = max(logits)
    exps = [math.exp(v - mx) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def train_output_layer(H_train, y_train, base, epochs=150, lr=0.05, l2_reg=0.005):
    """Train output layer weights (6 -> 5) via cross-entropy gradient descent."""
    N = len(H_train)
    w = list(base["w3"])
    b = list(base["b3"])

    for epoch in range(epochs):
        grad_w = [0.0] * (L3_IN * L3_OUT)
        grad_b = [0.0] * L3_OUT
        total_loss = 0.0
        correct = 0

        for k in range(N):
            h = H_train[k]
            target = y_train[k]

            logits = [b[j] for j in range(L3_OUT)]
            for j in range(L3_OUT):
                for i in range(L3_IN):
                    logits[j] += h[i] * w[i * L3_OUT + j]

            probs = softmax(logits)
            pred = max(range(L3_OUT), key=lambda idx: probs[idx])
            if pred == target:
                correct += 1

            total_loss -= math.log(max(probs[target], 1e-12))

            for j in range(L3_OUT):
                err = probs[j] - (1.0 if j == target else 0.0)
                grad_b[j] += err / N
                for i in range(L3_IN):
                    grad_w[i * L3_OUT + j] += (err * h[i]) / N

        for idx in range(len(w)):
            w[idx] -= lr * (grad_w[idx] + l2_reg * w[idx])
        for idx in range(len(b)):
            b[idx] -= lr * grad_b[idx]

        if (epoch + 1) % 50 == 0 or epoch == epochs - 1:
            acc = (correct / N) * 100.0
            print(f"  Epoch {epoch+1:3d}/{epochs}: Loss = {total_loss/N:.4f}, Calib Accuracy = {acc:.1f}%")

    return w, b


def export_finetuned_header(base, norm_mean, norm_std, w3, b3, filepath):
    """Export calibrated weights and normalization constants to C++ header."""
    lines = []
    lines.append("#ifndef MODEL_FINETUNED_H")
    lines.append("#define MODEL_FINETUNED_H")
    lines.append("")
    lines.append("// Calibrated for target desk surface via finetune.py")
    lines.append('#include "config.h"')
    lines.append("")
    lines.append("static const char* CLASS_LABELS[N_CLASSES] = {")
    labels_str = ", ".join([f'"{name}"' for name in CLASSES])
    lines.append(f"  {labels_str}")
    lines.append("};")
    lines.append("")

    lines.append(f"// Feature normalization parameters ({len(norm_mean)} features)")
    lines.append("static const float NORM_MEAN[N_FEATURES] = {")
    lines.append("  " + ", ".join([f"{v:.6f}f" for v in norm_mean]))
    lines.append("};")
    lines.append("static const float NORM_STD[N_FEATURES] = {")
    lines.append("  " + ", ".join([f"{v:.6f}f" for v in norm_std]))
    lines.append("};")
    lines.append("")

    lines.append(f"// MLP architecture: {N_FEATURES} -> {L1_OUT} -> {L2_OUT} -> {L3_OUT}")
    lines.append(f"#define L1_IN  {L1_IN}")
    lines.append(f"#define L1_OUT {L1_OUT}")
    lines.append(f"#define L2_IN  {L2_IN}")
    lines.append(f"#define L2_OUT {L2_OUT}")
    lines.append(f"#define L3_IN  {L3_IN}")
    lines.append(f"#define L3_OUT {L3_OUT}")
    lines.append("")

    def dump_array(name, arr):
        elems = ", ".join([f"{v:.6f}f" for v in arr])
        return f"static const float {name}[{len(arr)}] = {{\n  {elems}\n}};"

    lines.append(dump_array("MLP_W1", base["w1"]))
    lines.append(dump_array("MLP_B1", base["b1"]))
    lines.append(dump_array("MLP_W2", base["w2"]))
    lines.append(dump_array("MLP_B2", base["b2"]))
    lines.append(dump_array("MLP_W3", w3))
    lines.append(dump_array("MLP_B3", b3))
    lines.append("")
    lines.append("#endif // MODEL_FINETUNED_H")
    lines.append("")

    content = "\n".join(lines)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"\n[OK] Calibrated model header saved to: {filepath}")


def main():
    parser = argparse.ArgumentParser(description="Cross-Desk Fine-Tuning Pipeline")
    parser.add_argument("--calib-dir", default="dataset",
                        help="Target cross-desk calibration dataset folder (default: dataset)")
    parser.add_argument("--base-header", default="SmartDeskPower_Pedrini_Bellini/model.h",
                        help="Base model header path for frozen weights and normalization")
    parser.add_argument("--out-header", default="SmartDeskPower_Pedrini_Bellini/model_finetuned.h",
                        help="Output header path")
    args = parser.parse_args()

    print(f"Loading base weights and normalization from: '{args.base_header}'")
    base = load_base_model(args.base_header)

    print(f"Loading calibration dataset from: '{args.calib_dir}'")
    windows, labels = load_dataset(args.calib_dir)

    print(f"Extracting 33 tilt-invariant features from {len(windows)} windows...")
    feats = [extract_features(w) for w in windows]

    # Preserve base normalization constants so frozen Layers 1 and 2 keep consistent inputs.
    norm_mean = base["norm_mean"]
    norm_std = [s if s > 1e-8 else 1.0 for s in base["norm_std"]]

    feats_norm = [
        [(f[i] - norm_mean[i]) / norm_std[i] for i in range(N_FEATURES)]
        for f in feats
    ]

    print("Computing hidden layer representations through frozen Layers 1 and 2...")
    H2 = [forward_frozen_layers(fn, base) for fn in feats_norm]

    print("Fine-tuning classification output layer (6 -> 5)...")
    w3, b3 = train_output_layer(H2, labels, base, epochs=150, lr=0.05, l2_reg=0.005)

    export_finetuned_header(base, norm_mean, norm_std, w3, b3, args.out_header)


if __name__ == "__main__":
    main()
