"""Web dashboard for "Parking Space Allocation using CNN and Computer Vision" (Report Steps 13-15).

Run from the project root:
    python app.py                 -> open http://127.0.0.1:5000
    python app.py --port 8000 --model models/parking_cnn.keras

Each parking lot in config/*.json gets its own background worker that reads its video source (video file, webcam index such as "0", or an RTSP/HTTP CCTV URL), runs the CNN on every slot, updates the database and streams the annotated video to the browser.
"""
import argparse
import base64
import glob
import json
import os
import threading
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory  # noqa: E402

from src.a4_setup import A4Setup, AutoPlan  # noqa: E402
from src.a4_slots import FlowTracker  # noqa: E402
from src.allocation import Allocator  # noqa: E402
from src.database import Database  # noqa: E402
from src.detector import ParkingDetector  # noqa: E402
from src.manual_detector import ManualDetector  # noqa: E402
from src.model import FastPredictor, load_model  # noqa: E402
from src.preprocessing import CLASS_NAMES, preprocess_crop  # noqa: E402
from src.slots import ROOT, resolve  # noqa: E402
from src.vehicle import VehicleDetector  # noqa: E402
from src.words import WordReader  # noqa: E402

app = Flask(__name__)
STATE = {"predictor": None, "workers": {}, "db": None, "lots": {}, "vehicles": None, "words": None, "a4_source": "", "strict": False}
LOCK = threading.Lock()
RESERVE_LOCK = threading.Lock()      # one reservation or allocation at a time
WATCHED = {}                         # lot -> time when the dashboard asked for it last
A4_KEY = "a4_camera"                 # the lot whose slots are drawn by the user on an A4 paper


def open_source(src):
    """'0' / '1' -> webcam, anything else -> file path or stream URL."""
    if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
        return cv2.VideoCapture(int(src))
    if "://" in str(src):
        return cv2.VideoCapture(src)
    return cv2.VideoCapture(resolve(src))


class LotWorker(threading.Thread):
    def __init__(self, lot_key, config_path, source=None, detect_every=2):
        super().__init__(daemon=True)
        self.key = lot_key
        self.det = ParkingDetector(config_path, model=STATE["predictor"])
        self.source = source or self.det.lot["source"]
        self.alloc = Allocator(self.det.lot)
        self.detect_every = detect_every
        self.jpeg = None
        self.frame_cond = threading.Condition()
        self.fps = 0.0
        self.highlight = None
        self.running = True
        self.prev = {}
        self.current = {}
        self.last_snapshot = 0
        self.error = None

    def run(self):
        cap = open_source(self.source)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        src_fps = src_fps if 1 < src_fps < 120 else 25
        is_file = not (str(self.source).isdigit() or "://" in str(self.source))
        i, t_last, frames = 0, time.time(), 0
        while self.running:
            t0 = time.time()
            if t0 - WATCHED.get(A4_KEY, 0) < 4 and t0 - WATCHED.get(self.key, 0) > 4:
                time.sleep(0.5)                   # Live Tracking is open and nobody looks at this lot: save power
            ok, frame = cap.read()
            if not ok:
                if is_file:                       # loop demo videos forever
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.error = f"Cannot read from source {self.source}"
                time.sleep(1)
                cap.release(); cap = open_source(self.source)
                continue
            if i % self.detect_every == 0:
                status = self.det.process(frame)
                self._log(status)
            reserved = self.alloc.reserved(self.det.status)
            hl = self.highlight if self.highlight in reserved else None
            out = self.det.draw(frame, highlight=hl, reserved=booked(self.key))
            w = out.shape[1]
            if w > 1280:
                out = cv2.resize(out, (1280, int(out.shape[0] * 1280 / w)))
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self.frame_cond:
                self.jpeg = buf.tobytes()
                self.frame_cond.notify_all()
            i += 1; frames += 1
            if time.time() - t_last >= 1:
                self.fps = frames / (time.time() - t_last); frames, t_last = 0, time.time()
            if is_file:                            # play files at their natural speed
                time.sleep(max(0, 1 / src_fps - (time.time() - t0)))

    def _log(self, status):
        db = STATE["db"]
        for sid, st in status.items():
            if self.prev.get(sid) not in (None, st["status"]):
                db.event(self.key, sid, st["status"])
            self.prev[sid] = st["status"]
            now = (st["status"], st.get("vehicle"))
            if self.current.get(sid) != now:
                db.slot_status(self.key, sid, *now)
                self.current[sid] = now
        if time.time() - self.last_snapshot > 3:
            db.snapshot(self.key, self.det.summary())
            self.last_snapshot = time.time()

    def stream(self):
        while True:
            with self.frame_cond:
                self.frame_cond.wait(timeout=2)
                jpg = self.jpeg
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"


class A4Worker(LotWorker):
    """Camera lot whose slots come from an A4 paper. One thread reads the camera, one thread does the detection,
    so the video stays smooth and the camera is opened only once for set-up and monitoring."""

    def __init__(self):
        threading.Thread.__init__(self, daemon=True)
        self.key = A4_KEY
        layout = STATE["db"].load_layout(A4_KEY)               # reuse the last confirmed slots
        if layout:
            layout["reference"] = cv2.imdecode(np.frombuffer(layout["reference_png"], np.uint8), cv2.IMREAD_COLOR)
        self.det = ManualDetector(layout, STATE["predictor"], STATE["vehicles"], STATE["strict"], STATE["words"])
        self.setup, self.plan, self.flow = A4Setup(), AutoPlan(), FlowTracker()
        self.source = STATE["a4_source"] or (layout["source"] if layout else "0")
        self.alloc = Allocator(self.det.lot)
        self.layout_id, self.layout_ts = (layout["id"], layout["ts"]) if layout else (0, 0)
        self.jpeg, self.frame_cond = None, threading.Condition()
        self.fps, self.highlight, self.running, self.error = 0.0, None, True, None
        self.prev, self.current, self.last_snapshot = {}, {}, 0
        self.latest, self.new_frame, self.reopen = None, threading.Event(), False
        self.det_lock = threading.Lock()                       # a new layout never arrives in the middle of a round

    def _show(self, img):
        if img.shape[1] > 1280:
            img = cv2.resize(img, (1280, int(img.shape[0] * 1280 / img.shape[1])))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.frame_cond:
            self.jpeg = buf.tobytes()
            self.frame_cond.notify_all()

    def _open(self):
        is_cam = str(self.source).isdigit()
        cap = None
        if is_cam and os.name == "nt":                         # opens much faster on Windows
            cap = cv2.VideoCapture(int(self.source), cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release(); cap = None
        cap = cap or open_source(self.source)
        if is_cam:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap

    def run(self):
        threading.Thread(target=self._detect_loop, daemon=True).start()
        cap = self._open()
        is_file = not (str(self.source).isdigit() or "://" in str(self.source))
        t_last, frames, misses, shown = time.time(), 0, 0, 0.0
        while self.running:
            t0 = time.time()
            if self.reopen:
                self.reopen, self.latest = False, None
                cap.release(); cap = self._open()
                is_file, misses = not (str(self.source).isdigit() or "://" in str(self.source)), 0
            ok, frame = cap.read()
            if not ok:
                if is_file and self.latest is not None and misses < 3:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0); misses += 1
                    continue
                misses += 1
                if misses < 10 and self.latest is not None:    # a webcam may drop a few frames: no restart
                    time.sleep(0.05)
                    continue
                self.error, self.fps = f"Cannot read from camera {self.source}", 0.0
                blank = np.full((720, 1280, 3), 28, np.uint8)
                cv2.putText(blank, f"No picture from camera {self.source}", (330, 340), 0, 1.1, (230, 230, 230), 2)
                cv2.putText(blank, "Connect it, close other programs that use it, or choose another camera number.",
                            (170, 390), 0, 0.75, (150, 150, 150), 1, cv2.LINE_AA)
                self._show(blank)
                time.sleep(1.5)
                cap.release(); cap = self._open()
                continue
            misses, self.error = 0, None
            frames += 1
            if time.time() - t_last >= 1:
                self.fps = frames / (time.time() - t_last); frames, t_last = 0, time.time()
            number = self.flow.add(frame)
            self.latest = (number, frame)
            self.new_frame.set()
            if time.time() - shown < 0.06:                     # 15 pictures per second are enough to look at
                continue
            shown = time.time()
            try:
                if self.setup.active:
                    out = self.setup.draw(frame)
                else:
                    reserved = self.alloc.reserved(self.det.status)
                    hl = self.highlight if self.highlight in reserved else None
                    out = self.det.draw(frame, highlight=hl, reserved=booked(self.key), corners=self.flow.now(),
                                        live=True)
            except (KeyError, IndexError, cv2.error):          # layout is being changed at this moment
                out = frame
            self._show(out)
            if is_file:
                time.sleep(max(0, 1 / 25 - (time.time() - t0)))

    def _detect_loop(self):
        blank = np.full((120, 160, 3), 200, np.uint8)          # first use of a model is slow: do it before the paper
        try:                                                   # is shown
            STATE["vehicles"](blank)
            for n in (4, 8):
                STATE["predictor"](np.zeros((n, 48, 96, 3), np.float32))
        except Exception as e:
            print("warm-up:", repr(e))
        while self.running:
            if not self.new_frame.wait(timeout=1):
                continue
            self.new_frame.clear()
            if self.latest is None:
                continue
            number, frame = self.latest
            try:
                if self.setup.active:
                    self.setup.search(frame)
                    time.sleep(0.05)
                else:
                    if self.det.mapping == "auto":             # nobody has to click: the paper is enough
                        layout, same = self.plan.update(frame, self.det)
                        if layout and same:
                            with self.det_lock:
                                self.det.same_grid(layout)
                                self.flow.correct(number, layout["corners"])
                        elif layout:
                            with RESERVE_LOCK:
                                self.use_layout({**layout, "source": self.source})
                                BOOKED[A4_KEY] = STATE["db"].reservations(A4_KEY)
                                self.flow.correct(number, layout["corners"])
                    with self.det_lock:
                        paper = self.det.mapping != "view"
                        status = self.det.process(frame, self.flow.at(number) if paper else None,
                                                  paper and self.flow.speed > 0.7)
                        if paper and self.det.lot["slots"]:
                            if self.det.paper_ok:
                                self.flow.correct(number, self.det.corners)
                            else:
                                self.flow.reset()
                        if status:
                            self._log(status)
            except Exception as e:                             # one bad frame must not stop the monitoring
                print("A4 detection:", repr(e))
                time.sleep(0.3)

    def use_layout(self, layout):
        ok, png = cv2.imencode(".jpg", layout["reference"], [cv2.IMWRITE_JPEG_QUALITY, 88])
        with self.det_lock:
            self.layout_id = STATE["db"].save_layout(A4_KEY, layout, png.tobytes())
            self.layout_ts = time.time()
            self.det.set_layout(layout)
            self.alloc.reservations.clear()
            self.highlight, self.prev, self.current, self.last_snapshot = None, {}, {}, 0
        self.setup.stop()


BOOKED = {}                          # small cache: the video asks for the reservations on every frame


def booked(lot):
    """Slots of this lot that are reserved by users: slot -> name, vehicle number, time."""
    return BOOKED[lot] if lot in BOOKED else BOOKED.setdefault(lot, STATE["db"].reservations(lot))


def worker(lot_key):
    if lot_key not in STATE["lots"]:
        abort(404, f"unknown lot {lot_key}")
    with LOCK:
        w = STATE["workers"].get(lot_key)
        if w is None:
            w = A4Worker() if lot_key == A4_KEY else \
                LotWorker(lot_key, STATE["lots"][lot_key], STATE.get("source_override", {}).get(lot_key))
            STATE["workers"][lot_key] = w
            w.start()
    return w


# ------------------------------------------------------------------ pages
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed/<lot>")
def video_feed(lot):
    return Response(worker(lot).stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/reports/<path:name>")
def reports(name):
    return send_from_directory(os.path.join(ROOT, "reports"), name)


# ------------------------------------------------------------------ API
@app.route("/api/lots")
def api_lots():
    out = []
    for key, path in STATE["lots"].items():
        if key == A4_KEY:
            layout = STATE["db"].load_layout(A4_KEY)
            out.append({"key": key, "name": "Live Tracking", "slots": len(layout["slots"]) if layout else 0})
            continue
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        out.append({"key": key, "name": cfg.get("name", key), "slots": len(cfg["slots"])})
    return jsonify(out)


def slot_state(status, is_reserved):
    """Occupancy (camera) and reservation (user) are kept apart; this is what the driver sees."""
    if status == "occupied":
        return "OCCUPIED"
    if status == "vacant":
        return "RESERVED" if is_reserved else "VACANT"
    return "RESERVED" if is_reserved else "UNKNOWN"


@app.route("/api/status/<lot>")
def api_status(lot):
    w = worker(lot)
    WATCHED[lot] = time.time()
    d = w.det
    slots = []
    reserved = w.alloc.reserved(d.status)
    users = booked(lot)
    for s in d.lot["slots"]:
        st = d.status.get(s["id"], {"status": "unknown", "confidence": 0})
        slots.append({"id": s["id"], "status": st["status"], "confidence": st["confidence"],
                      "reserved": s["id"] in reserved, "points": s["points"],
                      "state": slot_state(st["status"], s["id"] in users or s["id"] in reserved),
                      "vehicle": st.get("vehicle"), "seen_as": st.get("by"), "type": s.get("type"), "reservation": users.get(s["id"])})
    extra = {}
    if lot == A4_KEY:
        extra = {"a4": {"configured": bool(d.lot["slots"]), "mapping": d.mapping, "paper_visible": d.paper_ok,
                        "waiting": d.waiting, "hint": d.hint, "source": str(w.source), "setup": w.setup.info()}}
    return jsonify({"lot": lot, "name": d.lot.get("name"), "summary": d.summary(), "slots": slots, **extra,
                    "layout_id": getattr(w, "layout_id", 0),
                    "reserved": reserved, "fps": round(w.fps, 1), "cnn_ms": round(d.last_ms, 1),
                    "camera_offset": [round(d.offset[0], 1), round(d.offset[1], 1)], "error": w.error,
                    "entrance": d.lot.get("entrance"), "highlight": w.highlight if w.highlight in reserved else None})


@app.route("/api/allocate/<lot>", methods=["POST"])
def api_allocate(lot):
    w = worker(lot)
    with RESERVE_LOCK:                                         # slots reserved by users are not given away
        users = booked(lot)
        res = w.alloc.allocate({k: v for k, v in list(w.det.status.items()) if k not in users})
    if res is None:
        return jsonify({"ok": False, "message": "Parking lot is full - no vacant space available."})
    w.highlight = res["slot"]
    STATE["db"].allocation(lot, res["slot"], res["ticket"])
    return jsonify({"ok": True, **res})


@app.route("/api/release/<lot>/<slot>", methods=["POST"])
def api_release(lot, slot):
    w = worker(lot)
    w.alloc.release(slot)
    if w.highlight == slot:
        w.highlight = None
    return jsonify({"ok": True})


@app.route("/api/reserve/<lot>/<slot>", methods=["POST"])
def api_reserve(lot, slot):
    """Reserve one vacant slot. The answer contains the code that is needed to cancel it."""
    w = worker(lot)
    data = request.get_json(silent=True) or {}
    name = str(data.get("name") or "").strip()[:40]
    vehicle_no = str(data.get("vehicle_no") or "").strip()[:20]
    if not name:
        return jsonify({"ok": False, "message": "Please enter your name."}), 400
    if slot not in {s["id"] for s in w.det.lot["slots"]}:
        return jsonify({"ok": False, "message": f"There is no slot {slot}."}), 404
    with RESERVE_LOCK:
        status = w.det.status.get(slot, {}).get("status")
        if status == "occupied":
            return jsonify({"ok": False, "message": f"{slot} is occupied and cannot be reserved."}), 409
        if status != "vacant":
            return jsonify({"ok": False, "message": f"The status of {slot} is not known yet. Try again."}), 409
        if slot in w.alloc.reserved(w.det.status):
            return jsonify({"ok": False, "message": f"{slot} was just allocated to another driver."}), 409
        code = STATE["db"].reserve(lot, slot, name, vehicle_no)
        BOOKED[lot] = STATE["db"].reservations(lot)
    if code is None:
        return jsonify({"ok": False, "message": f"{slot} is already reserved."}), 409
    return jsonify({"ok": True, "slot": slot, "code": code})


@app.route("/api/cancel_reservation/<lot>/<slot>", methods=["POST"])
def api_cancel_reservation(lot, slot):
    worker(lot)
    data = request.get_json(silent=True) or {}
    with RESERVE_LOCK:
        res = STATE["db"].cancel_reservation(lot, slot, data.get("code") or "")
        BOOKED[lot] = STATE["db"].reservations(lot)
    if res == "ok":
        return jsonify({"ok": True})
    msg = "Wrong reservation code." if res == "wrong_code" else f"{slot} is not reserved."
    return jsonify({"ok": False, "message": msg}), 403 if res == "wrong_code" else 409


# ------------------------------------------------------------------ slots from an A4 paper
@app.route("/api/a4/setup", methods=["POST"])
def api_a4_setup():
    w = worker(A4_KEY)
    data = request.get_json(silent=True) or {}
    src = str(data.get("source", w.source))
    if src != str(w.source):
        if not (src.isdigit() and len(src) == 1):
            return jsonify({"ok": False, "message": "The camera number must be 0 to 9."}), 400
        w.source, w.reopen = src, True
    if data.get("auto"):                                       # leave the manual layout, search by itself again
        with w.det_lock:
            w.det.set_layout(None)
            w.layout_id = 0
    if "active" in data:
        w.setup.start() if data["active"] else w.setup.stop()
    return jsonify({"ok": True})


@app.route("/api/a4/capture", methods=["POST"])
def api_a4_capture():
    w = worker(A4_KEY)
    if not w.setup.active:
        return jsonify({"ok": False, "message": "Start the slot set-up first."}), 409
    res, msg = w.setup.capture()
    if res is None:
        return jsonify({"ok": False, "message": msg})
    ok, buf = cv2.imencode(".jpg", res["image"], [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jsonify({"ok": True, "slots": res["slots"], "active_reservations": len(booked(A4_KEY)),
                    "image": "data:image/jpeg;base64," + base64.b64encode(buf).decode()})


@app.route("/api/a4/confirm", methods=["POST"])
def api_a4_confirm():
    w = worker(A4_KEY)
    data = request.get_json(silent=True) or {}
    slots = data.get("slots")
    if not isinstance(slots, dict) or not slots:
        return jsonify({"ok": False, "message": "Choose at least one slot."}), 400
    w.flow.reset()
    with RESERVE_LOCK:
        layout = w.setup.confirm(slots, data.get("mapping"), w.source)
        if layout is None:
            return jsonify({"ok": False, "message": "Capture the paper first."}), 409
        w.use_layout(layout)
        BOOKED[A4_KEY] = STATE["db"].reservations(A4_KEY)
    return jsonify({"ok": True, "slots": len(layout["slots"])})


@app.route("/api/history/<lot>")
def api_history(lot):
    db = STATE["db"]
    since = worker(lot).layout_ts if lot == A4_KEY else 0          # only the slots that are drawn now
    return jsonify({"snapshots": db.history(lot, since=since), "events": db.recent_events(lot, since=since)})


@app.route("/api/metrics")
def api_metrics():
    p = os.path.join(ROOT, "reports", "parking_cnn_metrics.json")
    if not os.path.exists(p):
        return jsonify({})
    with open(p) as f:
        return jsonify(json.load(f))


def _read_upload():
    f = request.files.get("image")
    if f is None:
        abort(400, "no image uploaded")
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        abort(400, "could not read image")
    return img


@app.route("/api/classify", methods=["POST"])
def api_classify():
    """Classify ONE parking-slot picture (crop) with the CNN."""
    img = _read_upload()
    p = STATE["predictor"](preprocess_crop(img)[None])[0]
    k = int(p.argmax())
    return jsonify({"label": "vacant" if CLASS_NAMES[k] == "empty" else "occupied",
                    "probabilities": {"vacant": round(float(p[0]), 4), "occupied": round(float(p[1]), 4)}})


@app.route("/api/analyze/<lot>", methods=["POST"])
def api_analyze(lot):
    """Analyse a still photo of a whole lot using that lot's slot layout."""
    img = _read_upload()
    if lot == A4_KEY:                                          # a photo of any drawn paper
        layout, plan = None, AutoPlan()
        det = ManualDetector(None, STATE["predictor"], STATE["vehicles"])
        for _ in range(plan.NEED):
            layout, _ = plan.update(img, det)
        det = ManualDetector(layout, STATE["predictor"], STATE["vehicles"],
                             STATE["strict"], STATE["words"])
        for _ in range(8):                                     # the frame check needs several equal results
            det.process(img)
        return _analysis(det, img)
    det = ParkingDetector(STATE["lots"][lot], model=STATE["predictor"], smoothing=1)
    ref = cv2.imread(resolve(det.lot.get("reference_image", ""))) if det.lot.get("reference_image") else None
    if ref is not None and ref.shape[:2] != img.shape[:2]:
        img = cv2.resize(img, (ref.shape[1], ref.shape[0]))
    det.process(img)
    return _analysis(det, img)


def _analysis(det, img):
    out = det.draw(img)
    if out.shape[1] > 1280:
        out = cv2.resize(out, (1280, int(out.shape[0] * 1280 / out.shape[1])))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jsonify({"summary": det.summary(), "image": "data:image/jpeg;base64," + base64.b64encode(buf).decode()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/parking_cnn.keras")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--source", action="append", default=[],
                    help="override a lot's video source, e.g. --source lot_a=0 (webcam) "
                         "or --source lot_a=rtsp://user:pass@ip/stream")
    ap.add_argument("--a4-source", default="",
                    help="camera for the slots drawn on an A4 paper: 0, 1 ... or a stream URL (default: last used, else 0)")
    ap.add_argument("--strict-vehicles", action="store_true",
                    help="A4 lot: only count vehicles whose type (car or bike) was recognised")
    args = ap.parse_args()

    STATE["lots"] = {os.path.splitext(os.path.basename(p))[0]: p
                     for p in sorted(glob.glob(os.path.join(ROOT, "config", "*.json")))
                     if not os.path.basename(p).startswith("labels_")}
    STATE["source_override"] = dict(s.split("=", 1) for s in args.source)
    print("Loading CNN model", args.model)
    STATE["predictor"] = FastPredictor(load_model(os.path.join(ROOT, args.model)))
    STATE["db"] = Database()
    STATE["a4_source"], STATE["strict"] = args.a4_source, args.strict_vehicles
    vehicle_model = os.path.join(ROOT, "models", "vehicle_yolox_s.onnx")
    if os.path.exists(vehicle_model):
        print("Loading vehicle detector", os.path.basename(vehicle_model))
        STATE["vehicles"] = VehicleDetector(vehicle_model)
        reader = os.path.join(ROOT, "models", "text_reader_crnn.onnx")
        if os.path.exists(reader):
            print("Loading text reader", os.path.basename(reader))
            STATE["words"] = WordReader(reader)
        STATE["lots"][A4_KEY] = None                           # last in the list, the old lots stay as they were
    else:
        print("models/vehicle_yolox_s.onnx is missing: the A4 paper lot is switched off")
    print(f"Lots: {', '.join(STATE['lots'])}")
    print(f"Dashboard -> http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
