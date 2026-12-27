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

from src.allocation import Allocator  # noqa: E402
from src.database import Database  # noqa: E402
from src.detector import ParkingDetector  # noqa: E402
from src.model import FastPredictor, load_model  # noqa: E402
from src.preprocessing import CLASS_NAMES, preprocess_crop  # noqa: E402
from src.slots import ROOT, resolve  # noqa: E402

app = Flask(__name__)
STATE = {"predictor": None, "workers": {}, "db": None, "lots": {}}
LOCK = threading.Lock()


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
            out = self.det.draw(frame, highlight=hl)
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


def worker(lot_key):
    if lot_key not in STATE["lots"]:
        abort(404, f"unknown lot {lot_key}")
    with LOCK:
        w = STATE["workers"].get(lot_key)
        if w is None:
            w = LotWorker(lot_key, STATE["lots"][lot_key], STATE.get("source_override", {}).get(lot_key))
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
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        out.append({"key": key, "name": cfg.get("name", key), "slots": len(cfg["slots"])})
    return jsonify(out)


@app.route("/api/status/<lot>")
def api_status(lot):
    w = worker(lot)
    d = w.det
    slots = []
    reserved = w.alloc.reserved(d.status)
    for s in d.lot["slots"]:
        st = d.status.get(s["id"], {"status": "unknown", "confidence": 0})
        slots.append({"id": s["id"], "status": st["status"], "confidence": st["confidence"],
                      "reserved": s["id"] in reserved, "points": s["points"]})
    return jsonify({"lot": lot, "name": d.lot.get("name"), "summary": d.summary(), "slots": slots,
                    "reserved": reserved, "fps": round(w.fps, 1), "cnn_ms": round(d.last_ms, 1),
                    "camera_offset": [round(d.offset[0], 1), round(d.offset[1], 1)], "error": w.error,
                    "entrance": d.lot.get("entrance"), "highlight": w.highlight if w.highlight in reserved else None})


@app.route("/api/allocate/<lot>", methods=["POST"])
def api_allocate(lot):
    w = worker(lot)
    res = w.alloc.allocate(w.det.status)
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


@app.route("/api/history/<lot>")
def api_history(lot):
    db = STATE["db"]
    return jsonify({"snapshots": db.history(lot), "events": db.recent_events(lot)})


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
    det = ParkingDetector(STATE["lots"][lot], model=STATE["predictor"], smoothing=1)
    ref = cv2.imread(resolve(det.lot.get("reference_image", ""))) if det.lot.get("reference_image") else None
    if ref is not None and ref.shape[:2] != img.shape[:2]:
        img = cv2.resize(img, (ref.shape[1], ref.shape[0]))
    det.process(img)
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
    args = ap.parse_args()

    STATE["lots"] = {os.path.splitext(os.path.basename(p))[0]: p
                     for p in sorted(glob.glob(os.path.join(ROOT, "config", "*.json")))
                     if not os.path.basename(p).startswith("labels_")}
    STATE["source_override"] = dict(s.split("=", 1) for s in args.source)
    print("Loading CNN model", args.model)
    STATE["predictor"] = FastPredictor(load_model(os.path.join(ROOT, args.model)))
    STATE["db"] = Database()
    print(f"Lots: {', '.join(STATE['lots'])}")
    print(f"Dashboard -> http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
