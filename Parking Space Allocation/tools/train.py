"""Train the parking-occupancy CNN (Report Section 5.2, Steps 7-12).

Usage (from the project root):
  python -m tools.train                      # train on all sources
  python -m tools.train --epochs 30 --batch 64
  python -m tools.train --exclude-source lot_b --out models/cross_lot.keras
      (trains without lot B so it can be tested on a completely unseen lot)

If the validation accuracy is below the 90 % target (Step 11), the script
automatically retrains with a lower learning rate (Step 12).
"""
import argparse
import csv
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import CLASS_NAMES, enhance_uint8  # noqa: E402
from src.slots import ROOT  # noqa: E402

TARGET_ACCURACY = 0.90


def simulate_condition(img, rng):
    """Extra training copies that imitate difficult real conditions on the RAW image
    (before preprocessing): dusk/night, haze, sensor noise."""
    kind = rng.integers(3)
    if kind == 0:   # dusk / night
        return cv2.convertScaleAbs(img, alpha=rng.uniform(0.2, 0.6), beta=rng.uniform(-25, 0))
    if kind == 1:   # fog / haze
        a = rng.uniform(0.35, 0.6)
        return cv2.addWeighted(img, 1 - a, np.full_like(img, int(rng.uniform(170, 230))), a, 0)
    n = rng.normal(0, rng.uniform(8, 25), img.shape)   # rain / sensor noise
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def load_split(split, exclude=(), extra_conditions=0.0, seed=0, oversample=None):
    """oversample: {source_prefix: n} repeats images of small sources n times (training only)."""
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "dataset", "manifest.csv"), encoding="utf-8"))
            if r["split"] == split and r["source"] not in exclude]
    rng = np.random.default_rng(seed)
    X, y = [], []
    for r in rows:
        img = cv2.imread(os.path.join(ROOT, "dataset", r["path"]))
        lab = CLASS_NAMES.index(r["label"])
        reps = 1
        for prefix, n in (oversample or {}).items():
            if r["source"].startswith(prefix):
                reps = n
        for _ in range(reps):
            X.append(enhance_uint8(img)); y.append(lab)
        if extra_conditions and rng.random() < extra_conditions:
            X.append(enhance_uint8(simulate_condition(img, rng))); y.append(lab)
    return np.stack(X), np.array(y, dtype=np.int32), rows


def make_ds(X, y, batch, shuffle):
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(len(X), seed=42, reshuffle_each_iteration=True)
    return ds.batch(batch).map(lambda a, b: (tf.cast(a, tf.float32) / 255.0, b)).prefetch(2)


def plot_history(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = range(1, len(hist["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, hist["accuracy"], label="train")
    ax[0].plot(ep, hist["val_accuracy"], label="validation")
    ax[0].axhline(TARGET_ACCURACY, ls="--", c="grey", lw=1, label="90 % target")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, hist["loss"], label="train")
    ax[1].plot(ep, hist["val_loss"], label="validation")
    ax[1].set_title("Loss (cross-entropy)"); ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--exclude-source", nargs="*", default=[])
    ap.add_argument("--out", default="models/parking_cnn.keras")
    ap.add_argument("--extra-conditions", type=float, default=0.4,
                    help="fraction of training images that also get a night/fog/noise copy")
    ap.add_argument("--init", help="start from an existing model (fine-tuning) instead of from scratch")
    ap.add_argument("--oversample-cnrpark", type=int, default=6,
                    help="repeat each CNRPark (real weather) training image this many times - it is a small set")
    args = ap.parse_args()

    import tensorflow as tf
    from tensorflow import keras
    from src.model import build_model
    tf.keras.utils.set_random_seed(42)

    print("Loading dataset ...")
    Xtr, ytr, _ = load_split("train", args.exclude_source, args.extra_conditions, seed=1,
                             oversample={"cnrpark": args.oversample_cnrpark})
    Xva, yva, _ = load_split("val", args.exclude_source, args.extra_conditions, seed=2)
    print(f"train {len(Xtr)}  |  val {len(Xva)}  |  empty/occupied in train: {np.bincount(ytr)}")

    # class weights: there are far more occupied than empty slots
    counts = np.bincount(ytr, minlength=2)
    class_weight = {i: len(ytr) / (2.0 * c) for i, c in enumerate(counts)}

    out_path = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lr = args.lr
    history = {}
    for attempt in range(1, 4):
        model = build_model(lr)
        if args.init:
            model.set_weights(keras.models.load_model(os.path.join(ROOT, args.init), compile=False).get_weights())
            print("initialised from", args.init)
        if attempt == 1:
            model.summary()
        stem = os.path.splitext(os.path.basename(out_path))[0]
        os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
        cbs = [
            keras.callbacks.ModelCheckpoint(out_path, monitor="val_accuracy", save_best_only=True),
            keras.callbacks.CSVLogger(os.path.join(ROOT, "reports", f"{stem}_training_log.csv")),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
        ]
        t0 = time.time()
        h = model.fit(make_ds(Xtr, ytr, args.batch, True), validation_data=make_ds(Xva, yva, 256, False),
                      epochs=args.epochs, class_weight=class_weight, callbacks=cbs, verbose=2)
        history = {k: [float(v) for v in vals] for k, vals in h.history.items()}
        best = max(history["val_accuracy"])
        print(f"\nAttempt {attempt}: best validation accuracy {best:.4f} "
              f"({time.time() - t0:.0f}s, learning rate {lr})")
        if best >= TARGET_ACCURACY:   # Step 11 - accuracy verification
            print("Target accuracy reached -> model approved for deployment.")
            break
        lr /= 3                        # Step 12 - hyper-parameter tuning, then retrain
        print("Below target -> retraining with learning rate", lr)

    stem = os.path.splitext(os.path.basename(out_path))[0]
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", f"{stem}_history.json"), "w") as f:
        json.dump(history, f, indent=1)
    plot_history(history, os.path.join(ROOT, "reports", f"{stem}_training_curves.png"))
    if max(history["val_accuracy"]) < TARGET_ACCURACY:
        print(f"WARNING: target {TARGET_ACCURACY:.0%} not reached - train for more epochs or add more data.")
    print("Saved model ->", out_path)


if __name__ == "__main__":
    main()
