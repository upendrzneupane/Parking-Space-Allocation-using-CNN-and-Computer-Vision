"""System-level evaluation on full videos (Report Objective 2).

Runs the complete real-time pipeline (stabiliser + preprocessing + CNN +
temporal smoothing) on every frame of a labelled video and compares each
slot's status with the ground truth in config/labels_<lot>.json.
Transition frames (car half-way in/out) are skipped. By default only the last
15 % of each video is scored - the part that was held out from training.

  python -m tools.evaluate_video                 (both demo lots)
  python -m tools.evaluate_video --lots lot_a
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.detector import ParkingDetector  # noqa: E402
from src.model import FastPredictor, load_model  # noqa: E402
from src.slots import ROOT, resolve  # noqa: E402
from tools.build_dataset import label_for  # noqa: E402
from tools.evaluate import metrics  # noqa: E402

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lots", nargs="*", default=["lot_a", "lot_b"])
    ap.add_argument("--model", default="models/parking_cnn.keras")
    ap.add_argument("--from-fraction", type=float, default=0.85,
                    help="score only frames after this point of the video (0.85 = the held-out test part; "
                         "0 = whole video, which includes frames used for training)")
    args = ap.parse_args()
    predictor = FastPredictor(load_model(resolve(args.model)))
    results = {}
    for lot in args.lots:
        det = ParkingDetector(os.path.join(ROOT, "config", f"{lot}.json"), model=predictor)
        with open(os.path.join(ROOT, "config", f"labels_{lot}.json"), encoding="utf-8") as f:
            labels = json.load(f)
        cap = cv2.VideoCapture(resolve(det.lot["source"]))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        y_true, y_pred, idx, t0, frame_errors = [], [], 0, time.time(), 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            det.process(frame)
            if idx < args.from_fraction * n_frames:   # still processed (keeps smoothing realistic), not scored
                idx += 1
                continue
            wrong = 0
            for s in det.lot["slots"]:
                lab = label_for(labels, s["id"], idx)
                if lab == "ignore":
                    continue
                t = 1 if lab == "occupied" else 0
                p = 1 if det.status[s["id"]]["status"] == "occupied" else 0
                y_true.append(t); y_pred.append(p); wrong += t != p
            frame_errors += wrong > 0
            idx += 1
        secs = time.time() - t0
        m = metrics(np.array(y_true), np.array(y_pred))
        m.update({"frames_scored": idx - int(np.ceil(args.from_fraction * n_frames)), "frames_total": idx, "frames_with_any_error": frame_errors,
                  "fps_full_pipeline": round(idx / secs, 1)})
        results[lot] = m
        print(f"{lot}: {m['frames_scored']} test frames, {m['n']} slot decisions, accuracy {m['accuracy']*100:.2f} %, "
              f"precision {m['precision']:.4f}, recall {m['recall']:.4f}, F1 {m['f1_score']:.4f}, "
              f"{m['fps_full_pipeline']} fps, frames with any error: {frame_errors}")
    with open(os.path.join(ROOT, "reports", "video_evaluation.json"), "w") as f:
        json.dump({"scored_from_fraction": args.from_fraction, **results}, f, indent=1)


if __name__ == "__main__":
    main()
