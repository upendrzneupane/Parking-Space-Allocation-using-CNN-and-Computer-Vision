"""Slot set-up with a white paper (used by app.py).

AutoPlan: the normal way. The paper is only shown to the camera; the slots start by themselves.
A4Setup : manual way with capture and user confirmation."""
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np

from .a4_slots import brighten, detect_layout, drawing_cut_off, straighten, to_frame


def _grid(slots):
    """Slot centres, independent of size and position of the drawing."""
    c = np.float32([np.float32(s).mean(0) for s in slots])
    return (c - c.min(0)) / np.maximum(np.ptp(c, 0), 0.05)


def same_grid(a, b):
    return len(a) == len(b) and float(np.abs(_grid(a) - _grid(b)).max()) < 0.12


class AutoPlan:
    """Finds the drawn slots without any click and notices when another drawing is shown."""
    NEED = 3                     # the same slots must be seen this many times in a row (2 when there are 4 or more)

    def __init__(self):
        self.last, self.count, self.checked = None, 0, 0.0

    def update(self, frame, det):
        """-> (layout or None, True when it is the drawing that is already monitored)."""
        cur = det.lot["slots"]
        if cur and det.paper_ok and self.count == 0 and time.time() - self.checked < 1.0:
            return None, False
        self.checked = time.time()
        corners, slots = detect_layout(frame)
        det.hint = ""
        if len(slots) < 2:
            self.last, self.count = None, 0
            if not (cur and det.paper_ok) and drawing_cut_off(brighten(frame)):
                det.hint = "Move the paper back: all lines must be in the picture"
            return None, False
        if cur and det.paper_ok and self._known(slots, corners, cur):
            self.last, self.count = None, 0
            return None, False
        self.count = self.count + 1 if self.last is not None and same_grid(self.last, slots) else 1
        self.last = slots
        if self.count < (2 if len(slots) >= 4 else self.NEED):
            return None, False
        self.last, self.count = None, 0
        layout = {"mapping": "auto", "corners": corners.tolist(), "reference": straighten(frame, corners),
                  "frame_size": tuple(int(v) for v in frame.shape[1::-1]),
                  "slots": [{"id": f"S{i + 1}", "type": "any", "paper": p.tolist()} for i, p in enumerate(slots)]}
        return layout, bool(cur) and same_grid([s["paper"] for s in cur], slots)

    @staticmethod
    def _known(slots, corners, cur):
        """All slots seen now are slots that are monitored already (some may be hidden by a hand or a car)."""
        for p in slots:
            q = to_frame(p, corners)
            m, a = q.mean(0), cv2.contourArea(q)
            if not any(cv2.pointPolygonTest(s["_pts"].reshape(-1, 1, 2), (float(m[0]), float(m[1])), False) >= 0
                       and 0.6 < a / max(1.0, cv2.contourArea(s["_pts"])) < 1.6 for s in cur):
                return False
        return True


class A4Setup:
    def __init__(self):
        self.active = False
        self.recent = deque(maxlen=6)       # (frame, corners, slots) of the last search rounds
        self.pending = None
        self.lock = threading.Lock()

    def start(self):
        self.recent.clear()
        self.pending, self.active = None, True

    def stop(self):
        self.pending, self.active = None, False

    def search(self, frame):
        self.recent.append((frame, *detect_layout(frame, whole_paper=True)))

    def info(self):
        last = self.recent[-1] if self.recent else (None, None, [])
        return {"active": self.active, "paper": last[1] is not None, "slots": len(last[2])}

    def draw(self, frame):
        out = frame.copy()
        _, corners, slots = self.recent[-1] if self.recent else (None, None, [])
        f = max(0.45, frame.shape[1] / 1600)
        text = "Show the A4 paper with your parking slots"
        if corners is not None:
            cv2.polylines(out, [np.int32(corners)], True, (255, 160, 0), 3)
            text = f"Paper found - {len(slots)} slots" if slots else "Paper found - no closed slots yet"
            draw_slots(out, corners, [(f"S{i + 1}", p) for i, p in enumerate(slots)], f)
        (w, h), _ = cv2.getTextSize(text, 0, 0.8 * f, 2)
        cv2.rectangle(out, (0, 0), (w + 24, h + 18), (30, 30, 30), -1)
        cv2.putText(out, text, (12, h + 8), 0, 0.8 * f, (255, 255, 255), max(1, round(2 * f)), cv2.LINE_AA)
        return out

    def capture(self):
        """Freeze the slots. The slot count seen most often in the last rounds is used, so one bad frame is ignored."""
        rounds = list(self.recent)
        good = [r for r in rounds if r[2]]
        if not good:
            paper = any(r[1] is not None for r in rounds)
            return None, ("The paper is visible, but no closed slot was found. Draw every slot as a closed box with a "
                          "thick black pen and hold the paper still.") if paper else \
                ("No A4 paper was found. Show the whole white paper, with all four corners inside the picture.")
        n = Counter(len(r[2]) for r in good).most_common(1)[0][0]
        frame, corners, slots = [r for r in good if len(r[2]) == n][-1]
        named = [(f"S{i + 1}", p) for i, p in enumerate(slots)]
        with self.lock:
            self.pending = {"corners": corners, "frame": frame, "slots": dict(named),
                            "reference": straighten(frame, corners)}
        img = straighten(frame, corners)
        h, w = img.shape[:2]
        draw_slots(img, np.float32([[0, 0], [w, 0], [w, h], [0, h]]), named, 1.5)
        return {"image": cv2.resize(img, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA),
                "slots": [i for i, _ in named]}, None

    def confirm(self, chosen, mapping, source):
        """chosen: {slot id: 'any' | 'car' | 'bike'} -> layout. Unticked areas are left out, IDs stay unique."""
        with self.lock:
            p = self.pending
            if p is None:
                return None
            layout = {"source": source, "mapping": "view" if mapping == "view" else "paper",
                      "corners": p["corners"].tolist(), "frame_size": tuple(int(v) for v in p["frame"].shape[1::-1]),
                      "reference": p["reference"],
                      "slots": [{"id": i, "type": chosen[i] if chosen[i] in ("car", "bike") else "any",
                                 "paper": q.tolist()} for i, q in p["slots"].items() if i in chosen]}
            return layout if layout["slots"] else None


def draw_slots(img, corners, named, f):
    for name, p in named:
        q = to_frame(p, corners)
        cv2.polylines(img, [np.int32(q)], True, (60, 200, 60), max(2, round(3 * f)))
        (w, h), _ = cv2.getTextSize(name, 0, 0.7 * f, 2)
        c = 0.86 * q[0] + 0.14 * q[2]
        x, y = int(c[0]), int(c[1] + h / 2)
        cv2.rectangle(img, (x - 4, y - h - 5), (x + w + 4, y + 6), (60, 200, 60), -1)
        cv2.putText(img, name, (x, y), 0, 0.7 * f, (10, 20, 10), max(1, round(2 * f)), cv2.LINE_AA)
