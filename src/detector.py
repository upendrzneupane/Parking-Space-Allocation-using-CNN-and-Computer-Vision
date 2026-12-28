"""Real-time parking occupancy detector (Report Section 5.2, Steps 2-9, 13-15).

    frame --> stabilise --> cut out every slot --> preprocess --> CNN (batch)
          --> softmax probabilities --> temporal smoothing --> slot status
"""
import time
from collections import deque

import cv2
import numpy as np

from .model import FastPredictor, load_model
from .preprocessing import CLASS_NAMES, preprocess_batch
from .slots import Stabilizer, crop_all, load_lot, resolve

OCC = CLASS_NAMES.index("occupied")

GREEN = (60, 200, 60)
RED = (40, 40, 230)
BLUE = (255, 160, 0)


class ParkingDetector:
    def __init__(self, config_path, model_path=None, model=None, smoothing=5, stabilize=True):
        self.lot = load_lot(config_path)
        self.predict = model if model is not None else FastPredictor(load_model(model_path))
        self.smoothing = smoothing
        self.history = {s["id"]: deque(maxlen=smoothing) for s in self.lot["slots"]}
        self.stabilizer = Stabilizer() if stabilize else None
        ref = self.lot.get("reference_image")
        if self.stabilizer is not None and ref:
            img = cv2.imread(resolve(ref))
            if img is not None:
                self.stabilizer.set_reference(img)
        self.offset = (0.0, 0.0)
        self.status = {}          # slot id -> dict(status, confidence)
        self.last_ms = 0.0

    def reset(self):
        for h in self.history.values():
            h.clear()

    def process(self, frame):
        t0 = time.perf_counter()
        if self.stabilizer is not None:
            self.offset = self.stabilizer.update(frame)
        crops = crop_all(frame, self.lot, self.offset)
        probs = self.predict(preprocess_batch(crops))
        status = {}
        for slot, p in zip(self.lot["slots"], probs):
            h = self.history[slot["id"]]
            h.append(float(p[OCC]))
            p_occ = float(np.mean(h))                    # smoothing removes flicker
            occupied = p_occ >= 0.5
            status[slot["id"]] = {
                "status": "occupied" if occupied else "vacant",
                "confidence": round(p_occ if occupied else 1 - p_occ, 3),
            }
        self.status = status
        self.last_ms = (time.perf_counter() - t0) * 1000
        return self.status

    # -------------------------------------------------------------- drawing
    def draw(self, frame, highlight=None, show_ids=True, reserved=()):
        out = frame.copy()
        overlay = frame.copy()
        dx, dy = self.offset
        for s in self.lot["slots"]:
            st = self.status.get(s["id"])
            if st is None:
                continue
            pts = (s["_pts"] + np.array([dx, dy], np.float32)).astype(np.int32)
            col = GREEN if st["status"] == "vacant" else RED
            if s["id"] == highlight or (s["id"] in reserved and st["status"] == "vacant"):
                col = BLUE
            cv2.fillPoly(overlay, [pts], col)
            cv2.polylines(out, [pts], True, col, 2)
        out = cv2.addWeighted(overlay, 0.22, out, 0.78, 0)
        scale = max(0.35, min(1.0, out.shape[1] / 2400))
        if show_ids:
            for s in self.lot["slots"]:
                cx, cy = s["center"]
                cv2.putText(out, s["id"], (int(cx + dx - 14 * scale * 2), int(cy + dy + 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        if highlight:
            s = next((x for x in self.lot["slots"] if x["id"] == highlight), None)
            ent = self.lot.get("entrance")
            if s and ent:
                cv2.arrowedLine(out, tuple(int(v) for v in ent),
                                (int(s["center"][0] + dx), int(s["center"][1] + dy)), BLUE, 3, tipLength=0.04)
        status = self.status
        free = sum(1 for k, v in status.items() if v["status"] == "vacant" and k not in reserved)
        total = len(self.lot["slots"])
        banner = f"Free: {free}/{total}"
        cv2.rectangle(out, (0, 0), (int(330 * scale * 1.4) + 40, int(48 * scale * 1.4) + 10), (30, 30, 30), -1)
        cv2.putText(out, banner, (12, int(40 * scale * 1.4)), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * scale * 1.4,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return out

    def summary(self):
        total = len(self.lot["slots"])
        free = sum(1 for v in self.status.values() if v["status"] == "vacant")
        return {"total": total, "vacant": free, "occupied": total - free,
                "occupancy_pct": round(100 * (total - free) / max(total, 1), 1)}
