"""Unit tests for the Parking Space Allocation System.
Run from the project root:  python -m pytest tests/test_parking.py -v
"""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.allocation import Allocator
from src.database import Database
from src.detector import ParkingDetector
from src.model import FastPredictor, load_model
from src.preprocessing import CLASS_NAMES, preprocess_crop
from src.slots import ROOT, crop_slot, load_lot

LOT_A = os.path.join(ROOT, "config", "lot_a.json")


@pytest.fixture(scope="module")
def predictor():
    return FastPredictor(load_model(os.path.join(ROOT, "models", "parking_cnn.keras")))


@pytest.fixture(scope="module")
def frame():
    ok, img = cv2.VideoCapture(os.path.join(ROOT, "videos", "lot_a.mp4")).read()
    assert ok
    return img


def slot(lot, sid):
    return next(s for s in lot["slots"] if s["id"] == sid)


def test_1_preprocessing(frame):
    x = preprocess_crop(frame[95:142, 50:157])
    assert x.shape == (48, 96, 3) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_2_slot_layout():
    assert len(load_lot(LOT_A)["slots"]) == 68


def test_3_slot_cropping(frame):
    s = slot(load_lot(LOT_A), "A1")
    assert crop_slot(frame, s["_pts"]).shape == (47, 107, 3)


def test_4_model_output(predictor):
    p = predictor(np.zeros((4, 48, 96, 3), np.float32))
    assert p.shape == (4, 2)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)


def test_5_occupied_slot(predictor, frame):
    s = slot(load_lot(LOT_A), "A1")
    p = predictor(preprocess_crop(crop_slot(frame, s["_pts"]))[None])[0]
    assert CLASS_NAMES[int(p.argmax())] == "occupied"


def test_6_vacant_slot(predictor, frame):
    s = slot(load_lot(LOT_A), "A7")
    p = predictor(preprocess_crop(crop_slot(frame, s["_pts"]))[None])[0]
    assert CLASS_NAMES[int(p.argmax())] == "empty"


def test_7_nearest_allocation():
    lot = load_lot(LOT_A)
    status = {s["id"]: {"status": "occupied"} for s in lot["slots"]}
    status["A7"]["status"] = status["E11"]["status"] = "vacant"
    alloc = Allocator(lot)
    assert alloc.allocate(status)["slot"] == "E11"      # nearest to entrance
    assert alloc.allocate(status)["slot"] == "A7"       # E11 is now reserved
    assert alloc.allocate(status) is None               # lot is full


def test_8_reservation_cleared():
    lot = load_lot(LOT_A)
    alloc = Allocator(lot)
    alloc.allocate({"E11": {"status": "vacant"}})
    assert "E11" in alloc.reserved()
    assert alloc.reserved({"E11": {"status": "occupied"}}) == {}


def test_9_database(tmp_path):
    db = Database(str(tmp_path / "test.db"))
    db.snapshot("lot_a", {"total": 68, "vacant": 14, "occupied": 54})
    db.event("lot_a", "B8", "vacant")
    assert db.history("lot_a")[0]["vacant"] == 14
    assert db.recent_events("lot_a")[0]["slot"] == "B8"


def test_10_full_frame(predictor, frame):
    det = ParkingDetector(LOT_A, model=predictor)
    det.process(frame)
    assert det.summary() == {"total": 68, "vacant": 11, "occupied": 57, "occupancy_pct": 83.8}
