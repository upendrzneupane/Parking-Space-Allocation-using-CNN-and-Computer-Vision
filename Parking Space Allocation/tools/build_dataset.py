"""Build the labelled slot-image dataset (Report Section 5.1 'Data Collection' + Step 7).

Sources
  * videos/lot_a.mp4  + config/lot_a.json + config/labels_lot_a.json
  * videos/lot_b.mp4  + config/lot_b.json + config/labels_lot_b.json
  * data_external/train_data/{train,test}/{empty,occupied}/*.jpg  (third lot, pre-cropped)
  * data_external/cnrpark_{sunny,overcast,rainy}/  CNRPark-EXT camera 1 photos in REAL
    sunny, overcast and rainy weather + camera1.csv slot boxes + hand-made labels.json.
    These are split by PARKING SPACE: every 3rd space is test-only, so test images
    come from spaces the model never saw in training.

Video frames are split by TIME (first 70 % -> train, next 15 % -> validation,
last 15 % -> test) so the test images come from a part of the video the model
never saw during training.

Output
  dataset/{train,val,test}/{empty,occupied}/*.jpg
  dataset/manifest.csv   (path, split, label, source)

Usage
  python -m tools.build_dataset            (from the project root)
"""
import argparse
import csv
import glob
import json
import os
import random
import shutil
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import resize  # noqa: E402
from src.slots import ROOT, Stabilizer, crop_all, load_lot, resolve  # noqa: E402

OUT = os.path.join(ROOT, "dataset")


def label_for(labels, slot_id, frame_idx):
    for start, end, lab in labels["slots"].get(slot_id, []):
        if start <= frame_idx <= end:
            return lab
    return labels["default"]


def split_for(frac):
    return "train" if frac < 0.70 else ("val" if frac < 0.85 else "test")


def from_video(lot_name, step, rows):
    lot = load_lot(os.path.join(ROOT, "config", f"{lot_name}.json"))
    with open(os.path.join(ROOT, "config", f"labels_{lot_name}.json"), encoding="utf-8") as f:
        labels = json.load(f)
    stab = Stabilizer()
    stab.set_reference(cv2.imread(resolve(lot["reference_image"])))
    cap = cv2.VideoCapture(resolve(lot["source"]))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            offset = stab.update(frame)
            split = split_for(idx / n)
            for slot, crop in zip(lot["slots"], crop_all(frame, lot, offset)):
                lab = label_for(labels, slot["id"], idx)
                if lab == "ignore":
                    continue
                rel = f"{split}/{lab}/{lot_name}_f{idx:04d}_{slot['id']}.jpg"
                cv2.imwrite(os.path.join(OUT, rel), resize(crop), [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append((rel, split, lab, lot_name))
        idx += 1
    print(f"{lot_name}: {n} frames processed")


def from_external(rows, seed=42):
    rnd = random.Random(seed)
    base = os.path.join(ROOT, "data_external", "train_data")
    for src_split in ("train", "test"):
        for lab in ("empty", "occupied"):
            for p in sorted(glob.glob(os.path.join(base, src_split, lab, "*"))):
                img = cv2.imread(p)
                if img is None:
                    continue
                split = "test" if src_split == "test" else ("val" if rnd.random() < 0.15 else "train")
                rel = f"{split}/{lab}/external_{src_split}_{os.path.splitext(os.path.basename(p))[0]}.jpg"
                cv2.imwrite(os.path.join(OUT, rel), resize(img), [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append((rel, split, lab, "external"))
    print("external crops added")


CNR_SCALE = 1000 / 2592          # camera*.csv boxes are for 2592x1944 photos; ours are 1000x750


def cnr_slots(folder):
    with open(os.path.join(folder, "camera1.csv"), encoding="utf-8") as f:
        lines = [l for l in f.read().split("\n")[1:] if l.strip()]
    return [tuple(int(v) for v in l.split(",")) for l in lines]


def cnr_label(lab, sid, t):
    if f"{sid}@all" in lab["ignore"] or f"{sid}@{t}" in lab["ignore"]:
        return "ignore"
    occ = lab["occupied"].get(str(sid))
    return "occupied" if occ == "always" or (occ and t in occ) else "empty"


def cnr_split(i):
    return "test" if i % 3 == 2 else ("val" if i % 10 == 1 else "train")


def from_cnrpark(rows):
    for weather in ("sunny", "overcast", "rainy"):
        folder = os.path.join(ROOT, "data_external", f"cnrpark_{weather}")
        if not os.path.isdir(folder):
            continue
        with open(os.path.join(folder, "labels.json"), encoding="utf-8") as f:
            lab = json.load(f)
        slots = cnr_slots(folder)
        n = 0
        for t in lab["times"]:
            img = cv2.imread(os.path.join(folder, "images", f"{lab['date']}_{t}.jpg"))
            for i, (sid, x, y, w, h) in enumerate(slots):
                label = cnr_label(lab, sid, t)
                if label == "ignore":
                    continue
                x0, y0 = int(x * CNR_SCALE), int(y * CNR_SCALE)
                crop = img[y0:int((y + h) * CNR_SCALE), x0:int((x + w) * CNR_SCALE)]
                split = cnr_split(i)
                rel = f"{split}/{label}/cnrpark_{weather}_{t}_{sid}.jpg"
                cv2.imwrite(os.path.join(OUT, rel), resize(crop), [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append((rel, split, label, f"cnrpark_{weather}"))
                n += 1
        print(f"cnrpark {weather}: {n} slot images")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step-a", type=int, default=3, help="use every Nth frame of lot A")
    ap.add_argument("--step-b", type=int, default=4, help="use every Nth frame of lot B")
    args = ap.parse_args()

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    for s in ("train", "val", "test"):
        for c in ("empty", "occupied"):
            os.makedirs(os.path.join(OUT, s, c))

    rows = []
    from_video("lot_a", args.step_a, rows)
    from_video("lot_b", args.step_b, rows)
    from_external(rows)
    from_cnrpark(rows)

    with open(os.path.join(OUT, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "label", "source"])
        w.writerows(rows)

    print("\nDataset summary")
    print(f"{'split':<6} {'empty':>7} {'occupied':>9} {'total':>7}")
    for s in ("train", "val", "test"):
        e = sum(1 for r in rows if r[1] == s and r[2] == "empty")
        o = sum(1 for r in rows if r[1] == s and r[2] == "occupied")
        print(f"{s:<6} {e:>7} {o:>9} {e + o:>7}")
    print(f"total  {len(rows)} images -> {OUT}")


if __name__ == "__main__":
    main()
