"""Evaluate the trained CNN (Report Section 5.2, Step 10 - Performance Evaluation).

Produces, in reports/:
  * <model>_metrics.json           accuracy, precision, recall, F1 (overall, per lot, per condition)
  * <model>_confusion_matrix.png   confusion matrix on the test set
  * <model>_robustness.png         accuracy under simulated night / glare / rain-noise / fog / blur
  * <model>_errors.png             examples the model got wrong (if any)

Usage (from the project root):
  python -m tools.evaluate
  python -m tools.evaluate --model models/cross_lot.keras --source lot_b --split all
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
from src.preprocessing import CLASS_NAMES, preprocess_crop  # noqa: E402
from src.slots import ROOT  # noqa: E402

POS = CLASS_NAMES.index("occupied")   # "positive" class = occupied


# ---------- simulated environmental conditions (applied to the raw crop) ----------
def night(img):   return cv2.convertScaleAbs(img, alpha=0.35, beta=-10)
def glare(img):   return cv2.convertScaleAbs(img, alpha=1.3, beta=60)
def noise(img):
    n = np.random.default_rng(0).normal(0, 18, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
def fog(img):     return cv2.addWeighted(img, 0.55, np.full_like(img, 200), 0.45, 0)
def blur(img):    return cv2.GaussianBlur(img, (7, 7), 0)


CONDITIONS = {"normal": None, "night (dark)": night, "sun glare": glare,
              "rain / sensor noise": noise, "fog / haze": fog, "motion blur": blur}


def metrics(y_true, y_pred):
    tp = int(((y_pred == POS) & (y_true == POS)).sum())
    tn = int(((y_pred != POS) & (y_true != POS)).sum())
    fp = int(((y_pred == POS) & (y_true != POS)).sum())
    fn = int(((y_pred != POS) & (y_true == POS)).sum())
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)            # Eq. (iii)
    prec = tp / max(tp + fp, 1)                             # Eq. (vi)
    rec = tp / max(tp + fn, 1)                              # Eq. (vii)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"accuracy": round(acc, 4), "precision": round(prec, 4), "recall": round(rec, 4),
            "f1_score": round(f1, 4), "TP": tp, "TN": tn, "FP": fp, "FN": fn, "n": tp + tn + fp + fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/parking_cnn.keras")
    ap.add_argument("--split", default="test", help="test | val | train | all")
    ap.add_argument("--source", nargs="*", default=None,
                    help="only these sources (lot_a lot_b external cnrpark_sunny cnrpark_overcast cnrpark_rainy)")
    ap.add_argument("--tag", help="name for the output files (default: the model's file name)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.model import FastPredictor, load_model

    model = FastPredictor(load_model(os.path.join(ROOT, args.model)))
    stem = args.tag or os.path.splitext(os.path.basename(args.model))[0]

    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "dataset", "manifest.csv"), encoding="utf-8"))
            if (args.split == "all" or r["split"] == args.split)
            and (args.source is None or r["source"] in args.source)]
    raw = [cv2.imread(os.path.join(ROOT, "dataset", r["path"])) for r in rows]
    y = np.array([CLASS_NAMES.index(r["label"]) for r in rows])
    src = np.array([r["source"] for r in rows])
    print(f"Evaluating {args.model} on {len(rows)} images (split={args.split}, source={args.source or 'all'})")

    def predict(images):
        X = np.stack([preprocess_crop(im) for im in images])
        probs = np.concatenate([model(X[i:i + 512]) for i in range(0, len(X), 512)])
        return probs

    t0 = time.perf_counter()
    probs = predict(raw)
    dt = time.perf_counter() - t0
    pred = probs.argmax(1)

    result = {"model": args.model, "split": args.split, "overall": metrics(y, pred), "per_source": {},
              "robustness": {}}
    for s in sorted(set(src)):
        m = src == s
        result["per_source"][s] = metrics(y[m], pred[m])
    for name, fn in CONDITIONS.items():
        p = pred if fn is None else predict([fn(im) for im in raw]).argmax(1)
        result["robustness"][name] = metrics(y, p)

    # inference speed on a realistic batch (one full parking lot = 66 slots)
    batch = np.stack([preprocess_crop(im) for im in raw[:66]])
    model(batch)
    t = time.perf_counter()
    for _ in range(20):
        model(batch)
    per_lot_ms = (time.perf_counter() - t) / 20 * 1000
    result["speed"] = {"images_per_second_incl_preprocessing": round(len(raw) / dt, 1),
                       "ms_per_66_slot_lot_cnn_only": round(per_lot_ms, 2)}

    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", f"{stem}_metrics.json"), "w") as f:
        json.dump(result, f, indent=1)

    # ---- confusion matrix ----
    o = result["overall"]
    cm = np.array([[o["TN"], o["FP"]], [o["FN"], o["TP"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Vacant", "Occupied"]); ax.set_yticks([0, 1], ["Vacant", "Occupied"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix ({args.split}, n={o['n']})\naccuracy {o['accuracy']*100:.2f} %")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "reports", f"{stem}_confusion_matrix.png"), dpi=130)
    plt.close(fig)

    # ---- robustness chart ----
    names = list(result["robustness"])
    accs = [result["robustness"][n]["accuracy"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.barh(names[::-1], accs[::-1], color="#2f6fb0")
    ax.axvline(90, ls="--", c="grey", lw=1); ax.text(90.3, -0.6, "90 % target", fontsize=8, color="grey")
    ax.set_xlim(min(50, min(accs) - 5), 100); ax.set_xlabel("accuracy (%)")
    ax.set_title("Accuracy under simulated conditions (test set)")
    for b, a in zip(bars, accs[::-1]):
        ax.text(b.get_width() - 0.5, b.get_y() + b.get_height() / 2, f"{a:.1f}%", va="center", ha="right",
                color="white", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "reports", f"{stem}_robustness.png"), dpi=130)
    plt.close(fig)

    # ---- misclassified examples ----
    wrong = np.where(pred != y)[0][:24]
    if len(wrong):
        tiles = []
        for i in wrong:
            t = cv2.resize(raw[i], (192, 96))
            cv2.putText(t, f"true {CLASS_NAMES[y[i]][:3]} pred {CLASS_NAMES[pred[i]][:3]} {probs[i].max():.2f}",
                        (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
            tiles.append(t)
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(os.path.join(ROOT, "reports", f"{stem}_errors.png"), grid)

    print(json.dumps({k: result[k] for k in ("overall", "per_source", "speed")}, indent=1))
    print("robustness:", {k: v["accuracy"] for k, v in result["robustness"].items()})


if __name__ == "__main__":
    main()
