"""Draw the parking slots for a NEW camera / parking lot.

  python -m tools.slot_picker --source my_lot_video.mp4 --out config/my_lot.json --name "College Parking"
  python -m tools.slot_picker --source 0 --out config/gate_cam.json          (webcam)
  python -m tools.slot_picker --edit config/lot_a.json                        (edit an existing layout)

Mouse / keys
  Left-click  4 times     -> corners of one slot (clockwise, start top-left)
  Right-click on a slot   -> delete it
  r                       -> rectangle mode: click 2 opposite corners instead of 4
  e                       -> set the ENTRANCE point (next left-click)
  u                       -> undo last slot
  s                       -> save,   q -> quit

The first frame is saved as the reference image used for camera-shake compensation.
New slots are named automatically S1, S2, ... (rename them in the JSON if you like).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.slots import ROOT, resolve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="video file, image or webcam index")
    ap.add_argument("--out", help="output JSON, e.g. config/my_lot.json")
    ap.add_argument("--name", default="My parking lot")
    ap.add_argument("--edit", help="existing config JSON to edit")
    args = ap.parse_args()

    if args.edit:
        with open(resolve(args.edit), encoding="utf-8") as f:
            cfg = json.load(f)
        out_path = resolve(args.edit)
        frame = cv2.imread(resolve(cfg["reference_image"]))
        if frame is None:
            sys.exit(f"reference image not found: {cfg['reference_image']}")
    else:
        if not (args.source and args.out):
            sys.exit("give --source and --out (or --edit)")
        src = args.source
        if src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            frame = cv2.imread(src)
        else:
            cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
            ok, frame = cap.read()
            if not ok:
                sys.exit(f"cannot read {src}")
        out_path = resolve(args.out)
        stem = os.path.splitext(os.path.basename(out_path))[0]
        ref_rel = f"config/{stem}_reference.jpg"
        cv2.imwrite(os.path.join(ROOT, ref_rel), frame)
        cfg = {"name": args.name, "source": src, "reference_image": ref_rel,
               "entrance": [frame.shape[1] // 2, frame.shape[0] - 1], "slots": []}

    state = {"pts": [], "rect": False, "entrance_mode": False}

    def next_id():
        nums = [int(s["id"][1:]) for s in cfg["slots"] if s["id"][1:].isdigit()]
        return f"S{max(nums, default=0) + 1}"

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            if state["entrance_mode"]:
                cfg["entrance"] = [x, y]; state["entrance_mode"] = False; return
            state["pts"].append([x, y])
            need = 2 if state["rect"] else 4
            if len(state["pts"]) == need:
                p = state["pts"]
                if state["rect"]:
                    (x0, y0), (x1, y1) = p
                    x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
                    p = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                cfg["slots"].append({"id": next_id(), "points": p})
                state["pts"] = []
        elif ev == cv2.EVENT_RBUTTONDOWN:
            for s in cfg["slots"]:
                if cv2.pointPolygonTest(np.array(s["points"], np.int32), (x, y), False) >= 0:
                    cfg["slots"].remove(s); break

    win = "Slot picker  (r rect-mode | e entrance | u undo | s save | q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        img = frame.copy()
        for s in cfg["slots"]:
            p = np.array(s["points"], np.int32)
            cv2.polylines(img, [p], True, (0, 255, 255), 2)
            c = p.mean(0).astype(int)
            cv2.putText(img, s["id"], (c[0] - 12, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        for q in state["pts"]:
            cv2.circle(img, tuple(q), 4, (255, 0, 255), -1)
        cv2.circle(img, tuple(cfg["entrance"]), 9, (255, 160, 0), -1)
        mode = "RECT (2 clicks)" if state["rect"] else "QUAD (4 clicks)"
        if state["entrance_mode"]:
            mode = "click the ENTRANCE"
        cv2.putText(img, f"{len(cfg['slots'])} slots | {mode}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)
        cv2.imshow(win, img)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            state["rect"] = not state["rect"]; state["pts"] = []
        elif k == ord("e"):
            state["entrance_mode"] = True
        elif k == ord("u") and cfg["slots"]:
            cfg["slots"].pop()
        elif k == ord("s"):
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=1)
            print(f"saved {len(cfg['slots'])} slots -> {out_path}")
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
