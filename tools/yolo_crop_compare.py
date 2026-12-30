"""How many held-out plane crops a YOLO model finds, at a few confidence cutoffs.

    python3 tools/yolo_crop_compare.py results/yolo/onnx_224/flight08.onnx
    python3 tools/yolo_crop_compare.py results/yolo/hailo_platform3/best_hailo_model --cutoffs 0.1 0.25

Any weights vision/learned.py can run: .pt (needs ultralytics), .onnx
(OpenCV), .hef or a Hailo export folder (the Hailo board, so on pi5; only
one program can use the board at a time). Uses the crops from
tools/yolo_dataset.py (results/yolo/data) of one flight (default flight08,
the one the compared models never trained on). Prints, per plane size, found /
total and how many crops had a box somewhere else; for the empty crops
("neg"), how many got any box. Same counting as tools/yolo_eval.py.
Results so far: docs/TUNING_LOG.md 3.10g.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from vision.learned import LearnedDetector  # noqa: E402
from yolo_eval import bucket, read_box  # noqa: E402

KEYS = ["10-20 px", "20-40 px", ">=40 px", "neg"]


def compare(weights, flight="flight08", cutoffs=(0.1, 0.15, 0.2, 0.25), imgsz=224):
    data = REPO / "results" / "yolo" / "data"
    rows = [r for r in csv.DictReader(open(data / "crops.csv")) if r["source"] == flight]
    det = LearnedDetector(weights, imgsz=imgsz, conf=min(cutoffs))
    tally = {th: {} for th in cutoffs}
    try:
        for r in rows:
            img = cv2.imread(str(data / "images" / flight / f"{r['file']}.jpg"))
            truth = read_box(data / "labels" / flight / f"{r['file']}.txt", img.shape[0])
            if r["kind"] == "pos" and truth is None:
                continue
            key = bucket(float(r["plane_w"])) if r["kind"] == "pos" else "neg"
            boxes = det.detect_crop(img)
            for th in cutoffs:
                pts = [(b[0], b[1]) for b in boxes if b[4] >= th]
                t = tally[th].setdefault(key, [0, 0, 0])
                t[2] += 1
                if truth is None:
                    t[1] += bool(pts)
                    continue
                g = max(10.0, max(truth[2], truth[3]) / 2)
                near = [math.dist(p, truth[:2]) <= g for p in pts]
                t[0] += any(near)
                t[1] += not all(near)
    finally:
        if hasattr(det, "close"):
            det.close()
    print(f"{weights} on {flight} crops")
    print(f"{'cutoff':<8}" + "".join(f"{k:>22}" for k in KEYS))
    for th, t in tally.items():
        cells = []
        for k in KEYS:
            if k not in t:
                cells.append(f"{'-':>22}")
            elif k == "neg":
                cells.append(f"{f'false {t[k][1]}/{t[k][2]}':>22}")
            else:
                cells.append(f"{f'{t[k][0]}/{t[k][2]} else {t[k][1]}':>22}")
        print(f"{th:<8}" + "".join(cells))
    return tally


def main():
    p = argparse.ArgumentParser(description="Count held-out plane crops a YOLO model finds.")
    p.add_argument("weights")
    p.add_argument("--flight", default="flight08")
    p.add_argument("--cutoffs", type=float, nargs="+", default=[0.1, 0.15, 0.2, 0.25])
    p.add_argument("--imgsz", type=int, default=224)
    a = p.parse_args()
    compare(a.weights, a.flight, a.cutoffs, a.imgsz)


if __name__ == "__main__":
    main()
