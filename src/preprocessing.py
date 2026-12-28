"""Image preprocessing (Report Section 5.2, Steps 3-5).

Every parking-slot image goes through the same steps, both when the CNN is
trained and when it runs live, so the model always sees the same kind of input:

1. Gaussian filtering        -> removes sensor / compression noise   (Step 4)
2. CLAHE contrast enhancement -> evens out shadows and lighting       (Step 4)
3. Resize to a fixed size     -> 96 x 48 pixels                       (Step 5)
4. Normalisation              -> pixel values scaled to 0..1          (Step 5)
"""
import cv2
import numpy as np

IMG_W, IMG_H = 96, 48          # CNN input size (width x height). Slots are ~2:1.
CLASS_NAMES = ["empty", "occupied"]

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def denoise(img_bgr):
    """Step 4a - Gaussian filter to remove noise."""
    return cv2.GaussianBlur(img_bgr, (3, 3), 0)


def enhance_contrast(img_bgr):
    """Step 4b - CLAHE on the lightness channel (keeps colours natural)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = _clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def resize(img_bgr):
    """Step 5a - resize to the fixed CNN input size (landscape orientation)."""
    h, w = img_bgr.shape[:2]
    if h > w:  # a portrait slot crop is rotated so cars are always horizontal
        img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(img_bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)


def enhance_uint8(img_bgr):
    """Steps 1-3 (resize, denoise, contrast). Returns RGB uint8 (compact for storage)."""
    img = resize(img_bgr)
    img = denoise(img)
    img = enhance_contrast(img)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess_crop(img_bgr):
    """Full pipeline for one parking-slot crop (Step 5b normalisation included).
    Returns (IMG_H, IMG_W, 3) float32 RGB with values in [0, 1]."""
    return enhance_uint8(img_bgr).astype(np.float32) / 255.0


def preprocess_batch(crops):
    if not crops:
        return np.zeros((0, IMG_H, IMG_W, 3), np.float32)
    return np.stack([preprocess_crop(c) for c in crops])
