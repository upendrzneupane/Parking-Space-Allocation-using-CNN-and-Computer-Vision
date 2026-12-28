"""Hyper-parameter tuning (Report Section 5.2, Step 12).

Changes one hyper-parameter at a time from the baseline (learning rate, batch
size, number of epochs, number of convolution filters, kernel size) and
records the validation accuracy, training time and model size of each.

To keep it quick on a laptop it trains on a balanced subset of the training
data. It validates on a *harder* version of the validation set: every
validation image plus a night/fog/noise copy of it. That way the differences
between settings are visible and don't all show 99.9 %. BatchNorm momentum is
set to 0.9 in these short trials (instead of 0.99 in full training) so its
statistics settle within a few epochs; it is the same for every setting.

Output: reports/hyperparameter_tuning.csv and reports/hyperparameter_tuning.png

Usage: python -m tools.tune            (about 10-15 minutes on a CPU)
"""
import argparse
import csv
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.slots import ROOT  # noqa: E402
from tools.train import load_split, make_ds  # noqa: E402

BASE = {"learning_rate": 1e-3, "batch_size": 64, "epochs": 4, "base_filters": 32, "kernel_size": 3}
VARIATIONS = [
    ("baseline", {}),
    ("learning_rate", {"learning_rate": 3e-3}),
    ("learning_rate", {"learning_rate": 3e-4}),
    ("batch_size", {"batch_size": 32}),
    ("batch_size", {"batch_size": 128}),
    ("epochs", {"epochs": 2}),
    ("epochs", {"epochs": 6}),
    ("base_filters", {"base_filters": 16}),
    ("base_filters", {"base_filters": 48}),
    ("kernel_size", {"kernel_size": 5}),
]


def subsample(X, y, per_class, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], min(per_class, (y == c).sum()), replace=False)
                          for c in (0, 1)])
    rng.shuffle(idx)
    return X[idx], y[idx]


def main():
    argparse.ArgumentParser(description="Hyper-parameter tuning (Report Step 12). Takes about 20 minutes on a CPU; "
                                        "writes reports/hyperparameter_tuning.csv and .png").parse_args()
    import tensorflow as tf
    from src.model import build_model
    Xtr, ytr, _ = load_split("train", extra_conditions=0.4, seed=1)
    Xtr, ytr = subsample(Xtr, ytr, 1500)
    Xva, yva, _ = load_split("val", extra_conditions=1.0, seed=2)
    print(f"tuning subset: train {len(Xtr)} | hard validation {len(Xva)}")
    results = []
    for name, change in VARIATIONS:
        cfg = {**BASE, **change}
        tf.keras.utils.set_random_seed(42)
        # bn_momentum 0.9: BatchNorm statistics settle within these short trial runs
        # (identical for every setting, so the comparison stays fair)
        model = build_model(cfg["learning_rate"], cfg["base_filters"], cfg["kernel_size"], bn_momentum=0.9)
        t0 = time.time()
        h = model.fit(make_ds(Xtr, ytr, cfg["batch_size"], True), validation_data=make_ds(Xva, yva, 256, False),
                      epochs=cfg["epochs"], verbose=0)
        secs = time.time() - t0
        row = {"changed": name if name == "baseline" else f"{name} = {change[name]}", **cfg,
               "val_accuracy": round(max(h.history["val_accuracy"]), 4),
               "final_val_accuracy": round(h.history["val_accuracy"][-1], 4),
               "train_seconds": round(secs), "parameters": model.count_params()}
        results.append(row)
        print(f"{row['changed']:<24} best val acc {row['val_accuracy']:.4f}  final {row['final_val_accuracy']:.4f}  "
              f"{row['train_seconds']:>4}s  {row['parameters']:,} params")

    with open(os.path.join(ROOT, "reports", "hyperparameter_tuning.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader(); w.writerows(results)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels = [r["changed"] for r in results][::-1]
    vals = [r["val_accuracy"] * 100 for r in results][::-1]
    cols = ["#e8a33d" if l == "baseline" else "#2f6fb0" for l in labels]
    bars = ax.barh(labels, vals, color=cols)
    for b, r in zip(bars, results[::-1]):
        ax.text(b.get_width() + 0.1, b.get_y() + b.get_height() / 2,
                f"{b.get_width():.2f}%  ({r['train_seconds']}s)", va="center", fontsize=8)
    ax.set_xlim(max(0, min(vals) - 5), 100.8)
    ax.set_xlabel("best validation accuracy on hard validation set (%)")
    ax.set_title("Hyper-parameter tuning (one change at a time from the baseline)")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "reports", "hyperparameter_tuning.png"), dpi=130)


if __name__ == "__main__":
    main()
