"""Parking slot layout handling (Report Section 5.2, Step 6 - Parking Slot Segmentation).

A parking lot is described by a JSON file in config/ that lists every slot as
four corner points [[x, y], ...] in clockwise order (top-left first). The
points can form any quadrilateral, so angled CCTV views work too: each slot is
"un-warped" with a perspective transform into a straight rectangle.
"""
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_lot(config_path):
    with open(config_path, encoding="utf-8") as f:
        lot = json.load(f)
    lot["config_path"] = config_path
    for s in lot["slots"]:
        pts = np.array(s["points"], dtype=np.float32)
        s["_pts"] = pts
        s["center"] = pts.mean(axis=0).tolist()
    return lot


def save_lot(lot, config_path):
    clean = {k: v for k, v in lot.items() if not k.startswith("_") and k != "config_path"}
    clean["slots"] = [{"id": s["id"], "points": [[int(x), int(y)] for x, y in s["points"]]}
                      for s in lot["slots"]]
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=1)


def resolve(path):
    """Paths inside config files are relative to the project root."""
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def crop_slot(frame, pts, offset=(0.0, 0.0)):
    """Cut one slot out of the frame and straighten it into a rectangle."""
    p = pts + np.array(offset, dtype=np.float32)
    w = int(round(max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[3]))))
    h = int(round(max(np.linalg.norm(p[3] - p[0]), np.linalg.norm(p[2] - p[1]))))
    w, h = max(w, 8), max(h, 8)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(p, dst)
    return cv2.warpPerspective(frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def crop_all(frame, lot, offset=(0.0, 0.0)):
    return [crop_slot(frame, s["_pts"], offset) for s in lot["slots"]]


class Stabilizer:
    """Compensates for camera movement (wind on a pole, drone drift).

    The first frame (or a stored reference image) is the reference. For every
    new frame we estimate how far the picture has shifted with phase
    correlation, and move the slot outlines by the same amount.
    """

    def __init__(self, scale=0.5, max_shift=60):
        self.scale = scale
        self.max_shift = max_shift
        self.ref = None
        self.offset = (0.0, 0.0)

    def _prep(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=self.scale, fy=self.scale)
        return np.float32(g)

    def set_reference(self, frame):
        self.ref = self._prep(frame)
        self.window = cv2.createHanningWindow(self.ref.shape[::-1], cv2.CV_32F)
        self.offset = (0.0, 0.0)

    def update(self, frame):
        if self.ref is None:
            self.set_reference(frame)
            return self.offset
        cur = self._prep(frame)
        if cur.shape != self.ref.shape:
            self.set_reference(frame)
            return self.offset
        (dx, dy), response = cv2.phaseCorrelate(self.ref, cur, self.window)
        dx, dy = dx / self.scale, dy / self.scale
        if response > 0.05 and abs(dx) < self.max_shift and abs(dy) < self.max_shift:
            self.offset = (dx, dy)
        return self.offset
