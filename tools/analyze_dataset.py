"""Dataset attribute table and data analysis (supervisor meetings 3 and 8).

For every slot image in dataset/ this script records 11 input attributes plus
the output label, and saves them to reports/dataset_attributes.csv:

  Identification : image, source (parking lot), slot_id, frame, time_s, split
  Input features : mean_brightness, contrast, edge_density, saturation,
                   dark_pixel_ratio, colour_variance
  Output (target): label   (occupied / empty)

It then analyses the data and saves:
  reports/dataset_analysis.png       class balance, feature distributions by class
  reports/dataset_summary.json       counts and per-class feature statistics

Usage (after tools.build_dataset):  python -m tools.analyze_dataset
"""
import csv
import json
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.slots import ROOT  # noqa: E402

FEATURES = ["mean_brightness", "contrast", "edge_density", "saturation", "dark_pixel_ratio", "colour_variance"]
FPS = {"lot_a": 24.0, "lot_b": 30.0}


def features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(gray, 80, 160)
    return {
        "mean_brightness": round(float(gray.mean()), 2),          # overall light level 0-255
        "contrast": round(float(gray.std()), 2),                  # spread of grey levels
        "edge_density": round(float((edges > 0).mean()), 4),      # share of edge pixels (car outlines)
        "saturation": round(float(hsv[..., 1].mean()), 2),        # colourfulness (car paint vs grey tarmac)
        "dark_pixel_ratio": round(float((gray < 60).mean()), 4),  # dark areas: tyres, windows, shadows
        "colour_variance": round(float(img.reshape(-1, 3).std(0).mean()), 2),
    }


def parse(path, source):
    """Returns (slot_id, frame_or_photo_time, time_s) from the image file name."""
    name = os.path.splitext(os.path.basename(path))[0]
    m = re.match(r"lot_[ab]_f(\d+)_(\w+)$", name)
    if m:
        frame = int(m.group(1))
        return m.group(2), frame, round(frame / FPS[source], 2)
    m = re.match(r"cnrpark_\w+?_(\d{4})_(\d+)$", name)          # CNRPark photo taken at HHMM
    if m:
        hhmm = m.group(1)
        return m.group(2), hhmm, int(hhmm[:2]) * 3600 + int(hhmm[2:]) * 60
    return "", "", ""


def main():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "dataset", "manifest.csv"), encoding="utf-8")))
    out = []
    for r in rows:
        img = cv2.imread(os.path.join(ROOT, "dataset", r["path"]))
        slot, frame, t = parse(r["path"], r["source"])
        out.append({"image": r["path"], "source": r["source"], "slot_id": slot, "frame": frame, "time_s": t,
                    "split": r["split"], **features(img), "label": r["label"]})
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "dataset_attributes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)

    # ---------------- analysis ----------------
    labels = np.array([o["label"] for o in out])
    summary = {"total_images": len(out), "attributes": list(out[0]), "input_features": FEATURES,
               "output": "label", "missing_values": 0, "by_split": {}, "by_source": {}, "feature_stats": {}}
    for key in ("split", "source"):
        for v in sorted(set(o[key] for o in out)):
            sel = [o for o in out if o[key] == v]
            summary[f"by_{key}"][v] = {"empty": sum(o["label"] == "empty" for o in sel),
                                       "occupied": sum(o["label"] == "occupied" for o in sel)}
    for ftr in FEATURES:
        vals = np.array([o[ftr] for o in out])
        e, o_ = vals[labels == "empty"], vals[labels == "occupied"]
        pooled = np.sqrt((e.var() + o_.var()) / 2) or 1
        summary["feature_stats"][ftr] = {
            "empty_mean": round(float(e.mean()), 3), "occupied_mean": round(float(o_.mean()), 3),
            "empty_std": round(float(e.std()), 3), "occupied_std": round(float(o_.std()), 3),
            "separation_cohens_d": round(float(abs(o_.mean() - e.mean()) / pooled), 2)}
    X = np.array([[o[f] for f in FEATURES] for o in out])
    summary["feature_correlation"] = {FEATURES[i]: {FEATURES[j]: round(float(c), 2) for j, c in enumerate(row)}
                                      for i, row in enumerate(np.corrcoef(X.T))}
    with open(os.path.join(ROOT, "reports", "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(3, 4)
    C = {"empty": "#2fbf71", "occupied": "#e5484d"}

    ax = fig.add_subplot(gs[0, 0:2])
    groups = [(g, "split") for g in ("train", "val", "test")] + \
             [(g, "source") for g in sorted(summary["by_source"])]
    xs = np.arange(len(groups))
    em = [summary[f"by_{k}"][g]["empty"] for g, k in groups]
    oc = [summary[f"by_{k}"][g]["occupied"] for g, k in groups]
    ax.bar(xs, oc, color=C["occupied"], label="occupied")
    ax.bar(xs, em, bottom=oc, color=C["empty"], label="empty")
    for x, a, b in zip(xs, em, oc):
        ax.text(x, a + b, f"{a + b:,}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs, [g.replace("cnrpark_", "cnr\n") for g, _ in groups], fontsize=8)
    ax.set_title("Images per split and per source (lot / real weather)")
    ax.axvline(2.5, c="grey", lw=0.8, ls=":"); ax.legend(fontsize=8); ax.set_ylim(0, max(np.add(em, oc)) * 1.12)

    ax = fig.add_subplot(gs[0, 2])
    ax.pie([sum(labels == "occupied"), sum(labels == "empty")], labels=["occupied", "empty"],
           colors=[C["occupied"], C["empty"]], autopct="%1.1f%%", startangle=90, textprops={"fontsize": 9})
    ax.set_title("Class balance (output label)")

    ax = fig.add_subplot(gs[0, 3])
    im = ax.imshow(np.corrcoef(X.T), cmap="RdBu_r", vmin=-1, vmax=1)
    short = ["bright", "contrast", "edges", "satur.", "dark", "col.var"]
    ax.set_xticks(range(6), short, rotation=45, fontsize=7); ax.set_yticks(range(6), short, fontsize=7)
    ax.set_title("Feature correlation"); fig.colorbar(im, ax=ax, fraction=0.046)

    for i, ftr in enumerate(FEATURES):
        ax = fig.add_subplot(gs[1 + i // 3, i % 3 if i < 3 else i % 3])
        for lab in ("empty", "occupied"):
            ax.hist(X[labels == lab, i], bins=40, alpha=0.6, color=C[lab], label=lab, density=True)
        d = summary["feature_stats"][ftr]["separation_cohens_d"]
        ax.set_title(f"{ftr}  (separation d = {d})", fontsize=9); ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7)

    ax = fig.add_subplot(gs[1:, 3])
    ds = [summary["feature_stats"][f]["separation_cohens_d"] for f in FEATURES]
    order = np.argsort(ds)
    ax.barh([FEATURES[k] for k in order], [ds[k] for k in order], color="#2f6fb0")
    ax.set_title("How well each feature separates\nempty from occupied (Cohen's d)", fontsize=9)
    ax.tick_params(labelsize=8)
    fig.suptitle(f"Dataset analysis – {len(out):,} parking-slot images, 12 attributes", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "reports", "dataset_analysis.png"), dpi=120)
    print(json.dumps({k: summary[k] for k in ("total_images", "by_split", "by_source")}, indent=1))
    print({f: summary["feature_stats"][f]["separation_cohens_d"] for f in FEATURES})


if __name__ == "__main__":
    main()
