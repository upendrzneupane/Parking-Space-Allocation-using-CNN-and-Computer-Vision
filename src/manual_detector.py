"""Live Tracking: status of the slots that the user drew on a white paper.

ManualDetector extends the existing ParkingDetector, so the rest of the system (dashboard, allocation,
database) uses it in the same way. A slot is OCCUPIED when one of these is seen in it:

  1. a car or bike, real or on a photo   -> vehicle detector (src/vehicle.py)       -> Car / Bike
  2. the written word CAR or BIKE        -> text recognition (src/words.py)         -> Car / Bike
  3. another vehicle-like object, for    -> the project's own CNN (parking_cnn). It was trained on tarmac,
     example a car seen from above          so the white paper around the object is replaced first.

An empty slot is VACANT. A status changes only after several equal results in a row.
"""
import time
from collections import Counter, deque

import cv2
import numpy as np

from .a4_slots import PaperTracker, brighten, ink_mask, paper_content, straighten, to_frame
from .detector import BLUE, GREEN, OCC, RED, ParkingDetector
from .preprocessing import preprocess_batch
from .slots import crop_slot

ENTER_FRAMES = 3        # equal results needed before a slot becomes OCCUPIED
LEAVE_FRAMES = 5        # equal results needed before a slot becomes VACANT
UNKNOWN_FRAMES = 8      # longer check when the vehicle type is not known
CNN_SURE = 0.90
TARMAC = (118, 120, 122)
GREY = (140, 140, 140)


class ManualDetector(ParkingDetector):
    """layout: dict with name, source, mapping ('auto', 'paper' or 'view'), corners, frame_size, reference (picture of the
    straightened paper) and slots [{'id', 'type', 'paper': 4x2 list in 0..1}]. None = not configured yet."""

    def __init__(self, layout, model, vehicles, strict=False, words=None):
        self.predict, self.vehicles, self.strict, self.words = model, vehicles, strict, words
        self.lot = {"name": "Live Tracking", "slots": [], "entrance": None}
        self.offset, self.stabilizer, self.last_ms, self.status = (0.0, 0.0), None, 0.0, {}
        self.boxes, self.tracker, self.paper_ok, self.mapping = [], None, True, "auto"
        self.set_layout(layout)

    # -------------------------------------------------------------- layout
    def set_layout(self, layout):
        self.layout, self.status, self.boxes, self.read_at, self.hint = layout, {}, [], 0.0, ""
        self.tracker, self.waiting, self.paper_ok, self.mapping = None, False, True, "auto"
        if not layout:
            self.lot["slots"] = []
            return
        self.mapping = layout["mapping"]
        self.corners = np.float32(layout["corners"])
        self.reference = layout["reference"]
        if self.mapping != "view":
            self.tracker = PaperTracker(self.corners, self.reference)
        else:
            self.waiting = True                                       # the paper still covers the camera view
        self.mem = {s["id"]: {"votes": deque(maxlen=UNKNOWN_FRAMES), "types": deque(maxlen=15), "since": 0,
                              "cnn0": deque(maxlen=10), "state": None, "vehicle": None, "by": None} for s in layout["slots"]}
        self.lot["slots"] = [{"id": s["id"], "type": s.get("type", "any"), "paper": np.float32(s["paper"])}
                             for s in layout["slots"]]
        self._place(layout["frame_size"])

    def _place(self, size):
        """Paper coordinates -> pixels of the camera picture."""
        w, h = size
        c = self.corners if self.mapping != "view" else np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        for s in self.lot["slots"]:
            p = to_frame(s["paper"], c).astype(np.float32)
            s["points"], s["center"], s["_pts"] = np.round(p).astype(int).tolist(), p.mean(0).tolist(), p
        ys = [s["_pts"][:, 1].max() for s in self.lot["slots"]] or [h]
        self.lot["entrance"] = [int(c[:, 0].mean()), int(min(h - 1, max(ys) + 0.06 * h))]

    def same_grid(self, layout):
        """The same drawing was found again (paper moved, turned or shown again): slot IDs and reservations stay."""
        self.layout = {**layout, "mapping": self.mapping}
        self.corners, self.reference = np.float32(layout["corners"]), layout["reference"]
        self.tracker = PaperTracker(self.corners, self.reference)
        for s, n in zip(self.lot["slots"], layout["slots"]):
            s["paper"] = np.float32(n["paper"])
        self._place(layout["frame_size"])

    # -------------------------------------------------------------- vehicles
    def _find_vehicles(self, frame):
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = 0, 0, w, h
        if self.mapping != "view":                                    # look closely at the paper only
            lo, hi = self.corners.min(0), self.corners.max(0)
            m = 0.12 * (hi - lo)
            x0, y0 = max(0, int(lo[0] - m[0])), max(0, int(lo[1] - 2 * m[1]))
            x1, y1 = min(w, int(hi[0] + m[0])), min(h, int(hi[1] + m[1]))
            if x1 - x0 < 40 or y1 - y0 < 40:
                return []
        out = self.vehicles(frame[y0:y1, x0:x1])
        for v in out:
            b = v["box"]
            v["box"] = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
        return out

    def _assign(self, boxes):
        """Every vehicle belongs to at most one slot: the one its lower part (wheels) stands in."""
        pairs = []
        for i, v in enumerate(boxes):
            x0, y0, x1, y1 = v["box"]
            ground = np.float32([[x0, y0 + 0.4 * (y1 - y0)], [x1, y0 + 0.4 * (y1 - y0)], [x1, y1], [x0, y1]])
            ga = cv2.contourArea(ground)
            for s in self.lot["slots"]:
                sa = cv2.contourArea(s["_pts"])
                if (x1 - x0) * (y1 - y0) > 4 * sa or ga <= 0 or sa <= 0:
                    continue                                          # much bigger than the slot: not parked here
                inter = cv2.intersectConvexConvex(ground, cv2.convexHull(s["_pts"]))[0]
                share = max(inter / ga, 0.8 * inter / sa)
                if share >= 0.40:
                    pairs.append((share * (0.5 + v["conf"]), i, s["id"]))
        used, out = set(), {}
        for _, i, sid in sorted(pairs, reverse=True):
            if i not in used and sid not in out:
                used.add(i); out[sid] = boxes[i]
        return out

    # -------------------------------------------------------------- one detection round
    def process(self, frame, start=None, moving=False):
        """start: corners from the picture-by-picture tracking. moving: the paper moves fast, only follow it."""
        t0 = time.perf_counter()
        slots = self.lot["slots"]
        if not slots:
            return self.status
        frame = brighten(frame)
        if self.waiting:                                              # 'view' mode: wait until the paper is gone
            if self._paper_still_there(frame):
                self.last_ms = (time.perf_counter() - t0) * 1000
                return self.status
            self.waiting = False
        if self.tracker is not None:
            if start is not None:
                self.tracker.corners = np.float32(start)
            self.corners = self.tracker.update(frame)
            self.paper_ok = self.tracker.visible
        self._place(frame.shape[1::-1])
        if self.tracker is not None and not self.paper_ok:            # paper was taken away: keep the last status
            self.boxes = []
            self.last_ms = (time.perf_counter() - t0) * 1000
            return self.status

        if moving and time.time() - self.read_at < 1.0:               # blurred: read the slots a moment later
            self.last_ms = (time.perf_counter() - t0) * 1000
            return self.status
        self.read_at = time.time()
        p_occ, content, object_ok, written = self._cnn(frame)
        # words and empty slots need no vehicle search (the slowest step): only when something solid is there
        search = content is None or any(c > 0.02 for c in content.values())
        boxes = self._find_vehicles(frame) if search else []
        inside = self._assign(boxes)
        status = {}
        for s in slots:
            sid, m = s["id"], self.mem[s["id"]]
            v = inside.get(sid)
            unknown = not self.strict and p_occ[sid] >= CNN_SURE and object_ok[sid]
            seen = "vehicle" if v else "text" if sid in written else "object" if unknown else "none"
            votes = m["votes"]
            votes.append(seen)
            if v or seen == "text":
                kind = v["type"] if v else written[sid]
                if m["by"] != seen:                                   # a word was replaced by a photo or the reverse
                    m["types"].clear()
                m["by"] = seen
                if kind:
                    m["types"].append(kind)
                m["conf"] = v["conf"] if v else 1.0
            last = list(votes)
            clear = all(x in ("vehicle", "text") for x in last[-ENTER_FRAMES:]) and len(last) >= ENTER_FRAMES
            if m["state"] is None:                                    # first result after the paper was found
                if clear:
                    m["state"] = "occupied"
                elif last[-ENTER_FRAMES:].count("none") == ENTER_FRAMES:
                    m["state"] = "vacant"
            if m["state"] != "occupied":
                if clear or (len(last) == UNKNOWN_FRAMES and "none" not in last):
                    m["state"], m["since"] = "occupied", 0
                    if not clear:
                        m["by"] = "object"
            else:
                still_there = content[sid] >= 0.10 if content is not None else p_occ[sid] >= 0.5 and object_ok[sid]
                m["since"] = 0 if seen != "none" else m["since"] + 1
                # the detector may miss a parked vehicle for a moment; the slot is free when nothing is there
                if m["since"] >= (25 if still_there else LEAVE_FRAMES):
                    m["state"], m["by"] = "vacant", None
                    m["types"].clear(); votes.clear()
            if m["state"] is None:
                continue
            occ = m["state"] == "occupied"
            m["vehicle"] = (Counter(m["types"]).most_common(1)[0][0] if m["types"] else "vehicle") if occ else None
            conf = (m.get("conf", p_occ[sid]) if m["by"] != "object" else p_occ[sid]) if occ else \
                1 - (v["conf"] if v else 0.0)
            status[sid] = {"status": m["state"], "confidence": round(float(conf), 3), "vehicle": m["vehicle"],
                           "by": m["by"] if occ else None, "cnn_occupied": round(float(p_occ[sid]), 3)}
        self.status, self.boxes = status, boxes
        self.last_ms = (time.perf_counter() - t0) * 1000
        return status

    def _paper_still_there(self, frame):
        t = PaperTracker(self.corners, self.reference)
        t.update(frame)
        return t.visible

    def _cnn(self, frame):
        """The existing CNN on every slot -> P(occupied), share of the slot that is
        filled, 'could be a vehicle', written words."""
        slots = self.lot["slots"]
        if self.mapping == "view":                                    # normal camera view: same as the old system
            p = self.predict(preprocess_batch([crop_slot(frame, s["_pts"]) for s in slots]))[:, OCC]
            # The CNN may be used when it knows this ground. On a ground it does not know it calls everything
            # occupied, so it must have seen this slot, or a quarter of all slots, clearly empty before.
            for s, q in zip(slots, p):
                m = self.mem[s["id"]]
                m["cnn0"].append(float(q))
                if len(m["cnn0"]) == m["cnn0"].maxlen and np.median(m["cnn0"]) < 0.3:
                    m["empty_seen"] = True
            seen = [bool(self.mem[s["id"]].get("empty_seen")) for s in slots]
            ok = {s["id"]: e or sum(seen) >= max(2, 0.25 * len(slots)) for s, e in zip(slots, seen)}
            return {s["id"]: float(q) for s, q in zip(slots, p)}, None, ok, {}
        paper = straighten(frame, self.corners, self.reference.shape[1::-1])
        mask, solid = paper_content(paper)
        h, w = solid.shape
        _, lab = cv2.connectedComponents(solid, connectivity=8)
        ink = ink_mask(paper) if self.words is not None else None
        crops, content, ok, written = [], {}, {}, {}
        for s in slots:
            sid, m = s["id"], s["paper"].mean(0)
            q = m + (s["paper"] - m) * 0.90                           # stay away from the hand-drawn lines
            area = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(area, np.round(q * [w, h]).astype(np.int32), 1)
            total, inside = max(1, int(area.sum())), (solid > 0) & (area > 0)
            obj = np.zeros((h, w), np.uint8)
            fits = False
            if inside.sum() > 0.02 * total:
                pts = np.argwhere((mask > 0) & (area > 0))[:, ::-1].astype(np.int32)
                cv2.fillConvexPoly(obj, cv2.convexHull(pts), 1)       # white parts of a car on white paper too
                obj &= area
                whole = int(np.isin(lab, np.unique(lab[inside])).sum())
                (_, _), (a, b), _ = cv2.minAreaRect(pts)
                shape = max(a, b) / max(1.0, min(a, b))
                # a parked vehicle stands inside its slot, fills a good part of it and is longer than wide;
                # a hand reaches in from outside, a cup is round, a pen is thin
                # a printed photo may be square, but it is a clean rectangle
                card = float(obj.sum()) / max(1.0, a * b) > 0.86
                fits = inside.sum() >= 0.75 * whole and obj.sum() >= 0.18 * total and shape <= 4.5 and \
                    (shape >= 1.3 or card)
            if ink is not None:                                       # thin lines = writing; thick writing counts
                found, kind, exact = self._word(sid, ink, q)          # when the word can be read
                if found and (inside.sum() <= 0.02 * total or exact or (kind and self._only_ink(paper, ink, q))):
                    written[sid] = kind
            content[sid], ok[sid] = float(inside.sum()) / total, bool(fits)
            pq = (q * [2 * w, 2 * h]).astype(np.float32)
            m = crop_slot(cv2.GaussianBlur(cv2.resize(obj * 255, paper.shape[1::-1]), (5, 5), 0), pq)[..., None] / 255.0
            crops.append((crop_slot(paper, pq) * m + np.array(TARMAC) * (1 - m)).astype(np.uint8))
        p = self.predict(preprocess_batch(crops))[:, OCC]
        return {s["id"]: float(q) for s, q in zip(slots, p)}, content, ok, written

    @staticmethod
    def _only_ink(paper, ink, q):
        """Dark strokes with white paper between them, no colours: thick writing and not a photo."""
        pq = (q * ink.shape[1::-1]).astype(np.float32)
        t, img = crop_slot(ink, pq) > 127, crop_slot(paper, pq)
        p = np.argwhere(t)
        if len(p) < 20:
            return False
        (y0, x0), (y1, x1) = p.min(0), p.max(0)
        t, img = t[y0:y1 + 1, x0:x1 + 1], img[y0:y1 + 1, x0:x1 + 1]
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rest = g[~cv2.dilate(t.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)]
        return 0.08 < t.mean() < 0.72 and len(rest) > 50 and (rest > 0.72 * np.percentile(g, 95)).mean() > 0.80

    def _word(self, sid, ink, q):
        """-> (something is written in this slot, 'car' / 'bike' / None when the word is not known, read exactly?)."""
        t = crop_slot(ink, (q * ink.shape[1::-1]).astype(np.float32))
        h, w = t.shape
        t = (t > 127).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
        for i in range(1, n):                                         # dots, scratches and a slot line at the side
            x, y, bw, bh, a = st[i]
            side = x == 0 or y == 0 or x + bw >= w or y + bh >= h
            if a < 0.0006 * w * h or (side and min(bw / w, bh / h) < 0.05):
                t[lab == i] = 0
        p = np.argwhere(t)
        if len(p) < 0.006 * w * h or np.ptp(p, 0).max() < 0.15 * max(h, w) or np.ptp(p, 0).min() < 0.05 * min(h, w):
            return False, None, False
        small = cv2.GaussianBlur(cv2.resize(t * 255, (48, 48), interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32)
        m = self.mem[sid]
        old, kind, age = m.get("word", (None, None, 0))
        if old is None or age > 12 or np.abs(old - small).mean() > 0.25 * small.mean():
            m["word"] = (small, self.words(t), 0)                     # read again only when the writing changed
        else:
            m["word"] = (old, kind, age + 1)
        return True, *m["word"][1]

    # -------------------------------------------------------------- output
    def summary(self):
        total = len(self.lot["slots"])
        occ = sum(1 for v in list(self.status.values()) if v["status"] == "occupied")
        free = len(self.status) - occ
        return {"total": total, "vacant": free, "occupied": occ, "occupancy_pct": round(100 * occ / max(total, 1), 1)}

    def draw(self, frame, highlight=None, show_ids=True, reserved=(), corners=None, live=False):
        out, over = frame.copy(), frame.copy()
        f = max(0.45, max(frame.shape) / 1600)
        th = max(1, round(2 * f))
        status, slots = self.status, list(self.lot["slots"])
        shape = {s["id"]: s["_pts"] for s in slots}
        if self.mapping != "view":                                    # exactly where the paper is in this picture
            place = corners if corners is not None else self.corners if self.paper_ok and not live else None
            if place is None:
                shape = {}
            else:
                shape = {s["id"]: to_frame(s["paper"], place).astype(np.float32) for s in slots}
        else:
            for v in list(self.boxes):
                x0, y0, x1, y1 = (int(t) for t in v["box"])
                cv2.rectangle(out, (x0, y0), (x1, y1), (0, 215, 255), 1)
        shown = [s for s in slots if s["id"] in shape]
        for s in shown:
            st = status.get(s["id"])
            occ = st and st["status"] == "occupied"
            col = GREY if st is None else RED if occ else BLUE if s["id"] in reserved or s["id"] == highlight else GREEN
            pts = shape[s["id"]].astype(np.int32)
            cv2.fillPoly(over, [pts], col); cv2.polylines(out, [pts], True, col, th + 1)
        out = cv2.addWeighted(over, 0.22, out, 0.78, 0)
        for s in shown:
            st = status.get(s["id"])
            name = "" if st is None else (st["vehicle"] or "").upper() if st["status"] == "occupied" else \
                "RESERVED" if s["id"] in reserved else ""
            q = shape[s["id"]]                                        # corner that is top-left in the picture now
            k = int(np.argmin(q.sum(1)))
            x, y = 0.93 * q[k] + 0.07 * q[(k + 2) % 4] + [0, 16 * f]
            for t, dy in ((s["id"], 0), (name, 22 * f)):
                if t:
                    cv2.putText(out, t, (int(x), int(y + dy)), 0, 0.62 * f, (0, 0, 0), th + 2, cv2.LINE_AA)
                    cv2.putText(out, t, (int(x), int(y + dy)), 0, 0.62 * f, (255, 255, 255), th, cv2.LINE_AA)
        if highlight:
            s = shape.get(highlight)
            if s is not None:
                h, w = frame.shape[:2]
                ys = max(q[:, 1].max() for q in shape.values())
                door = (int(np.mean([q[:, 0].mean() for q in shape.values()])), int(min(h - 1, ys + 0.06 * h)))
                cv2.arrowedLine(out, door, tuple(int(v) for v in s.mean(0)), BLUE, th + 1,
                                tipLength=0.05)
        free = sum(1 for k, v in list(status.items()) if v["status"] == "vacant" and k not in reserved)
        self._banner(out, f"Free: {free}/{len(slots)}" if slots else self.hint or "Show your paper with the parking slots", f)
        if self.waiting:
            self._banner(out, "Take the paper away to start monitoring", f, 1)
        elif slots and not shape:
            self._banner(out, self.hint or "Drawing not visible - last status is kept", f, 1)
        return out

    @staticmethod
    def _banner(img, text, f, row=0):
        (w, h), _ = cv2.getTextSize(text, 0, 0.8 * f, 2)
        y = int(row * (h + 18))
        cv2.rectangle(img, (0, y), (w + 24, y + h + 18), (30, 30, 30), -1)
        cv2.putText(img, text, (12, y + h + 8), 0, 0.8 * f, (255, 255, 255), max(1, round(2 * f)), cv2.LINE_AA)
