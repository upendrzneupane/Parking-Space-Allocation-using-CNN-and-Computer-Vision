"""Command-line real-time detection (no web browser needed).

Examples (from the project root):
  python -m tools.detect --lot config/lot_a.json                    # lot's own demo video
  python -m tools.detect --lot config/lot_a.json --source 0         # webcam
  python -m tools.detect --lot config/lot_a.json --source rtsp://user:pass@192.168.1.10/stream
  python -m tools.detect --lot config/lot_b.json --image photo.jpg  # one still image
  python -m tools.detect --lot config/lot_a.json --save out.mp4 --no-window

Keys in the window:  q = quit,  a = allocate nearest vacant space,  p = pause
"""
import argparse
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.allocation import Allocator  # noqa: E402
from src.detector import ParkingDetector  # noqa: E402
from src.slots import ROOT, resolve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lot", default="config/lot_a.json")
    ap.add_argument("--model", default="models/parking_cnn.keras")
    ap.add_argument("--source", help="video file, webcam index (0) or stream URL; default = lot's video")
    ap.add_argument("--image", help="analyse a single still image instead of video")
    ap.add_argument("--save", help="write the annotated output to this file (.mp4 or .jpg)")
    ap.add_argument("--no-window", action="store_true", help="do not open a display window")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    det = ParkingDetector(resolve(args.lot), resolve(args.model), smoothing=1 if args.image else 5)
    alloc = Allocator(det.lot)

    if args.image:
        img = cv2.imread(args.image)
        det.process(img)
        out = det.draw(img)
        print(det.summary())
        for sid, st in det.status.items():
            print(f"  {sid:>4}: {st['status']:<8} ({st['confidence']*100:.1f}%)")
        if args.save:
            cv2.imwrite(args.save, out)
        if not args.no_window:
            cv2.imshow("Parking detection", out); cv2.waitKey(0)
        return

    src = args.source or det.lot["source"]
    cap = cv2.VideoCapture(int(src)) if str(src).isdigit() else cv2.VideoCapture(resolve(src) if "://" not in src else src)
    if not cap.isOpened():
        sys.exit(f"Cannot open source {src}")
    writer, highlight, n, paused = None, None, 0, False
    t_start = time.time()
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            det.process(frame)
            reserved = alloc.reserved(det.status)
            out = det.draw(frame, highlight=highlight if highlight in reserved else None)
            n += 1
            if n % 25 == 0:
                s = det.summary()
                print(f"frame {n:5d} | vacant {s['vacant']:3d}/{s['total']} | CNN {det.last_ms:5.1f} ms "
                      f"| {n / (time.time() - t_start):5.1f} fps")
            if args.save:
                if writer is None:
                    h, w = out.shape[:2]
                    fps = cap.get(cv2.CAP_PROP_FPS) or 25
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(out)
        if not args.no_window:
            cv2.imshow("Parking detection  (q quit | a allocate | p pause)", out)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("p"):
                paused = not paused
            if k == ord("a"):
                r = alloc.allocate(det.status)
                highlight = r["slot"] if r else None
                print("Allocated:", r or "lot is full")
        if args.max_frames and n >= args.max_frames:
            break
    if writer:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print("Final:", det.summary())


if __name__ == "__main__":
    main()
