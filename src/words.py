"""Reads the words CAR / BIKE that are written by hand in a parking slot (CRNN text recognition model from the
OpenCV Zoo, Apache-2.0 licence; it runs with OpenCV's DNN module)."""
import threading
from difflib import SequenceMatcher

import cv2
import numpy as np

LETTERS = "0123456789abcdefghijklmnopqrstuvwxyz"
WORDS = {"car": "car", "cars": "car", "bike": "bike", "bikes": "bike", "bicycle": "bike", "motorbike": "bike",
         "motorcycle": "bike", "scooter": "bike"}


class WordReader:
    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(path)
        self.lock = threading.Lock()

    def _read(self, img):
        blob = cv2.dnn.blobFromImage(cv2.resize(img, (100, 32), interpolation=cv2.INTER_AREA), 1 / 127.5, mean=127.5)
        with self.lock:
            self.net.setInput(blob)
            k = self.net.forward()[:, 0].argmax(1)
        return "".join(LETTERS[x - 1] for i, x in enumerate(k) if x and (i == 0 or k[i - 1] != x))

    def __call__(self, ink):
        """ink: mask of the pen strokes in one slot -> ('car' / 'bike' / None when it is another word, read exactly?).
        The paper may be held in any direction, so all four directions are tried."""
        p = np.argwhere(ink > 0)
        if len(p) < 20:
            return None, False
        (y0, x0), (y1, x1) = p.min(0), p.max(0)
        t = np.where(ink[y0:y1 + 1, x0:x1 + 1] > 0, 0, 255).astype(np.uint8)
        t = cv2.copyMakeBorder(t, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        best, kind = 0.0, None
        for turn in range(4):
            img = np.rot90(t, turn).copy()
            wide = img.shape[1] >= img.shape[0]                       # a word is wider than high
            text = self._read(img)
            for w, k in WORDS.items():
                s = SequenceMatcher(None, text, w).ratio() - (0 if wide else 0.15)
                if s > best:
                    best, kind = s, k
        return (kind, best > 0.99) if best >= 0.62 else (None, False)
