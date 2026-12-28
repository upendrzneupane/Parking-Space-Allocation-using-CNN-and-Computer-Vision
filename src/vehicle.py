"""Vehicle detector: finds real cars and bikes in the camera picture and tells them apart.

The project's own CNN (models/parking_cnn.keras) has two classes, empty and occupied, so it cannot
say WHICH vehicle is in a slot. This extra detector (YOLOX, Apache-2.0 licence, trained on the public
COCO dataset) adds the vehicle type. It runs with OpenCV's DNN module: no extra library is needed.
"""
import threading

import cv2
import numpy as np

# COCO class -> name used in this project
TYPES = {1: "bike", 2: "car", 3: "bike", 5: "car", 7: "car"}      # bicycle, car, motorcycle, bus, truck


class VehicleDetector:
    def __init__(self, path, size=640, conf=0.35):
        self.net = cv2.dnn.readNetFromONNX(path)
        self.size, self.conf = size, conf
        self.lock = threading.Lock()                                  # one picture at a time
        g, st = [], []
        for s in (8, 16, 32):
            n = size // s
            yy, xx = np.mgrid[:n, :n]
            g.append(np.stack([xx, yy], -1).reshape(-1, 2)); st.append(np.full((n * n, 1), s))
        self.grid, self.stride = np.concatenate(g).astype(np.float32), np.concatenate(st).astype(np.float32)

    def __call__(self, img, conf=None):
        """-> list of dicts: type, conf, box [x0, y0, x1, y1] in pixels of img."""
        conf = conf or self.conf
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)
        rs = cv2.resize(img, (max(1, round(w * r)), max(1, round(h * r))),
                        interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        pad[:rs.shape[0], :rs.shape[1]] = rs
        with self.lock:
            self.net.setInput(pad.transpose(2, 0, 1)[None].astype(np.float32))
            o = self.net.forward()[0].copy()
        ids = np.array(sorted(TYPES))
        p = o[:, 5:][:, ids] * o[:, 4:5]
        keep = np.where(p.max(1) >= conf)[0]
        if len(keep) == 0:
            return []
        p = p[keep]
        xy = (o[keep, :2] + self.grid[keep]) * self.stride[keep]
        wh = np.exp(o[keep, 2:4]) * self.stride[keep]
        boxes = np.concatenate([xy - wh / 2, wh], 1) / r
        out = []
        for i in np.array(cv2.dnn.NMSBoxes(boxes.tolist(), p.max(1).tolist(), conf, 0.45)).reshape(-1):
            x, y, bw, bh = boxes[i]
            out.append({"type": TYPES[int(ids[p[i].argmax()])], "conf": float(p[i].max()),
                        "box": [float(x), float(y), float(x + bw), float(y + bh)]})
        return out
