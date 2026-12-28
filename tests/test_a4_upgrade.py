"""Tests for the A4 paper slots, vehicle status and reservations.
Run from the project root:  python -m pytest tests -v      (needs: pip install pytest)
"""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.a4_slots import detect_layout, straighten, to_frame
from src.database import Database
from src.manual_detector import ManualDetector
from src.model import FastPredictor, load_model
from src.slots import ROOT
from src.vehicle import VehicleDetector
from src.words import WordReader
from src.a4_setup import AutoPlan

QUAD = np.float32([[300, 110], [1000, 100], [1080, 620], [230, 630]])


def camera_picture(rows=2, cols=3, words=True, quad=QUAD):
    """A white A4 paper with hand-made boxes and the words CAR / BIKE, seen by a camera on a brown table."""
    p = np.full((840, 1188, 3), 245, np.uint8)
    xs, ys = np.linspace(80, 1108, cols + 1).astype(int), np.linspace(60, 780, rows + 1).astype(int)
    for x in xs:
        cv2.line(p, (x, ys[0]), (x + 5, ys[-1]), (25, 25, 25), 9)
    for y in ys:
        cv2.line(p, (xs[0], y), (xs[-1], y + 4), (25, 25, 25), 9)
    if words:
        for r in range(rows):
            for c in range(cols):
                cv2.putText(p, ["CAR", "BIKE"][(r + c) % 2], (xs[c] + 70, ys[r] + 200), 2, 2, (25, 25, 25), 6)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [1188, 0], [1188, 840], [0, 840]]), quad)
    out = np.full((720, 1280, 3), (60, 85, 120), np.uint8)
    mask = cv2.warpPerspective(np.full((840, 1188), 255, np.uint8), M, (1280, 720))
    out[mask > 0] = cv2.warpPerspective(p, M, (1280, 720), flags=cv2.INTER_AREA)[mask > 0]
    return np.clip(out + np.random.default_rng(0).normal(0, 4, out.shape), 0, 255).astype(np.uint8)


def layout_of(frame):
    corners, slots = detect_layout(frame)
    return {"mapping": "paper", "source": "0", "corners": corners.tolist(), "frame_size": frame.shape[1::-1],
            "reference": straighten(frame, corners),
            "slots": [{"id": f"S{i + 1}", "type": "any", "paper": s.tolist()} for i, s in enumerate(slots)]}


class FakeVehicles:
    """Stands in for the camera seeing a vehicle in one slot."""
    now = []

    def __call__(self, img):
        return [dict(v, box=list(v["box"])) for v in self.now]


@pytest.fixture(scope="module")
def cnn():
    return FastPredictor(load_model(os.path.join(ROOT, "models", "parking_cnn.keras")))


@pytest.fixture(scope="module")
def vehicles():
    return VehicleDetector(os.path.join(ROOT, "models", "vehicle_yolox_s.onnx"))


@pytest.mark.parametrize("rows,cols", [(1, 2), (2, 3), (2, 5), (3, 4)])
def test_paper_and_slots(rows, cols):
    assert len(detect_layout(camera_picture(rows, cols))[1]) == rows * cols
    corners, slots = detect_layout(camera_picture(rows, cols), whole_paper=True)
    assert np.abs(corners - QUAD).max() < 6
    assert len(slots) == rows * cols


def test_no_paper():
    assert detect_layout(np.full((720, 1280, 3), 90, np.uint8)) == (None, [])


@pytest.fixture(scope="module")
def words():
    return WordReader(os.path.join(ROOT, "models", "text_reader_crnn.onnx"))


def show(det, plan, frame, times):
    """What the live loop does with every camera picture. Nobody clicks anything."""
    for _ in range(times):
        layout, same = plan.update(frame, det)
        if layout:
            det.same_grid(layout) if same else det.set_layout(layout)
        st = det.process(frame)
    return st


def test_automatic_words_and_empty_slots(cnn, vehicles, words):
    det, plan = ManualDetector(None, cnn, vehicles, words=words), AutoPlan()
    st = show(det, plan, camera_picture(2, 3, words=True), 8)
    assert [st[f"S{i}"]["vehicle"] for i in range(1, 7)] == ["car", "bike", "car", "bike", "car", "bike"]
    assert all(v["status"] == "occupied" and v["by"] == "text" for v in st.values())
    st = show(det, plan, camera_picture(2, 3, words=False), 9)                 # same boxes, nothing written
    assert all(v["status"] == "vacant" for v in st.values())
    st = show(det, plan, camera_picture(2, 5, words=False), 24)                # another drawing is noticed
    assert len(st) == 10


def test_vehicle_arrives_and_leaves(cnn):
    f = camera_picture(words=False)
    fake = FakeVehicles()
    det = ManualDetector(layout_of(f), cnn, fake)
    det.process(f)
    q = np.float32(det.lot["slots"][1]["points"])
    lo = det.corners.min(0) - 0.12 * np.ptp(det.corners, 0) * [1, 2]          # the detector gets a crop of the picture
    lo = np.maximum(lo, 0).astype(int)
    box = [*(q.min(0) + 15 - lo), *(q.max(0) - 15 - lo)]
    fake.now = [{"type": "bike", "conf": 0.8, "box": box}]
    empty, f = f, f.copy()
    cv2.fillConvexPoly(f, np.int32(q.mean(0) + (q - q.mean(0)) * 0.6), (40, 40, 160))      # the thing in the slot
    det = ManualDetector(layout_of(empty), cnn, fake)
    det.process(f)
    assert "S2" not in det.process(f)                                          # two pictures are not enough
    st = det.process(f)
    assert st["S2"]["status"] == "occupied" and st["S2"]["vehicle"] == "bike"
    assert [k for k, v in st.items() if v["status"] == "occupied"] == ["S2"]
    fake.now, f = [], empty
    det.process(f)
    assert det.process(f)["S2"]["status"] == "occupied"                        # a short miss changes nothing
    for _ in range(4):
        st = det.process(f)
    assert st["S2"]["status"] == "vacant"


def test_slots_follow_the_paper(cnn):
    f = camera_picture()
    det = ManualDetector(layout_of(f), cnn, FakeVehicles())
    det.process(f)
    before = np.float32(det.lot["slots"][0]["points"])
    moved = camera_picture(quad=QUAD + np.float32([60, -40]))
    for _ in range(3):
        det.process(moved)
    assert np.abs(np.float32(det.lot["slots"][0]["points"]) - before - [60, -40]).max() < 5


def test_reservations(tmp_path):
    db = Database(str(tmp_path / "t.db"))
    code = db.reserve("a4_camera", "S1", "Asha", "BA 1 PA 1")
    assert code and db.reserve("a4_camera", "S1", "Bikash") is None            # no duplicate
    assert db.reserve("lot_a", "S1", "Bikash")                                 # same name in another lot is fine
    assert db.reservations("a4_camera")["S1"]["name"] == "Asha"
    assert db.cancel_reservation("a4_camera", "S1", "WRONG1") == "wrong_code"
    assert db.cancel_reservation("a4_camera", "S1", code) == "ok"
    assert db.reservations("a4_camera") == {}
    assert db.reserve("a4_camera", "S1", "Bikash")


def test_layout_is_saved(tmp_path):
    db = Database(str(tmp_path / "t.db"))
    lay = layout_of(camera_picture())
    png = cv2.imencode(".png", lay["reference"])[1].tobytes()
    db.save_layout("a4_camera", lay, png)
    back = Database(str(tmp_path / "t.db")).load_layout("a4_camera")
    assert [s["id"] for s in back["slots"]] == [f"S{i}" for i in range(1, 7)]
    assert np.allclose(back["slots"][3]["paper"], lay["slots"][3]["paper"])
    assert to_frame(back["slots"][0]["paper"], back["corners"]).shape == (4, 2)
