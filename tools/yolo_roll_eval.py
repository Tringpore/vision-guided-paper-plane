"""Roll from a two-class wing YOLO (tools/yolo_dataset.py --wings) vs colour, on held-out crops.

    python tools/yolo_roll_eval.py results/yolo/runs/wings_flight08/weights/last.pt --flight flight08

Roll = angle of the line from the left-wing box centre to the right-wing box
centre (as colour does with its two blobs, and as the labels define it).
YOLO: the most confident box of each class. Colour: its best wing pair.

Two tests, on the flight's plane crops (the model never saw that flight):
1. As cut: roll error against the hand labels. Labels jitter ~3.4 deg
   (TUNING_LOG 3.1), so differences below that mean little.
2. Rotated: each crop also rotated by known angles about its centre. The
   true roll changes by exactly that, so "change error" = |measured change -
   true change| doesn't depend on the labels' jitter at all.
A method "has roll" on a crop if it gives one whose midpoint is on the plane
(within the scorer's hit gate). Results by plane size.
"""

import argparse
import copy
import csv
import math
import statistics
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from scoring import gate, truth_from_label_csv  # noqa: E402
from vision.detector import Detector, load_config  # noqa: E402
from yolo_eval import bucket  # noqa: E402

DATA = REPO / "results" / "yolo" / "data_wings"
KEYS = ["10-20 px", "20-40 px", ">=40 px"]


def wrap(a):
    return (a + 180) % 360 - 180


def roll_of(left, right):
    return math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))


def yolo_wings(model, img, conf, imgsz):
    """(left centre, right centre) from the most confident box of each class, or None."""
    r = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
    best = {}
    for (x, y, _, _), c, s in zip(r.boxes.xywh.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        if s > best.get(int(c), (None, -1))[1]:
            best[int(c)] = ((x, y), s)
    if 0 in best and 1 in best:
        return best[0][0], best[1][0]
    return None


def colour_wings(det, img):
    pairs = det.detect(img, find_target=False, learn=False).wing_pairs
    return ((pairs[0].left.cx, pairs[0].left.cy), (pairs[0].right.cx, pairs[0].right.cy)) if pairs else None


def rotate(img, pts, angle):
    """Rotate img about its centre by angle (deg, OpenCV sign); pts move with it."""
    s = img.shape[0]
    M = cv2.getRotationMatrix2D(((s - 1) / 2, (s - 1) / 2), angle, 1.0)
    out = cv2.warpAffine(img, M, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    moved = [(M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]) for x, y in pts]
    return out, moved


def main():
    p = argparse.ArgumentParser(description="Roll from a wing YOLO vs colour, on held-out crops.")
    p.add_argument("weights")
    p.add_argument("--flight", default="flight08")
    p.add_argument("--angles", type=float, nargs="*", default=[-30, -15, 15, 30])
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--device", default=None)
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    a = p.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.weights)
    if a.device is not None:
        model.to(a.device if a.device == "cpu" else f"cuda:{a.device}")
    cfg = copy.deepcopy(load_config(a.config))
    cfg["motion"]["enabled"] = False
    colour = Detector(cfg)
    labels = list(csv.DictReader(open(REPO / "labels" / f"{a.flight}.csv")))
    L, R = truth_from_label_csv(labels, "wing_left"), truth_from_label_csv(labels, "wing_right")

    methods = {"yolo": lambda im: yolo_wings(model, im, a.conf, a.imgsz),
               "colour": lambda im: colour_wings(colour, im)}
    # (method, size) -> {"n", "has", "err": [...], "chg": [...]} ; err as cut, chg on rotated crops
    tally = {(m, k): {"n": 0, "has": 0, "err": [], "n_rot": 0, "has_rot": 0, "chg": []}
             for m in methods for k in KEYS}
    rows = [r for r in csv.DictReader(open(DATA / "crops.csv")) if r["source"] == a.flight and r["kind"] == "pos"]
    for r in rows:
        f, x0, y0 = int(r["frame"]), int(r["x0"]), int(r["y0"])
        w = float(r["plane_w"])
        if w < 10:
            continue
        key = bucket(w)
        img = cv2.imread(str(DATA / "images" / a.flight / f"{r['file']}.jpg"))
        s = img.shape[0]
        lt = (L[f]["cx"] - x0, L[f]["cy"] - y0)
        rt = (R[f]["cx"] - x0, R[f]["cy"] - y0)
        g = gate({"w": w, "h": max(L[f].get("h", 0), R[f].get("h", 0))})
        true0 = roll_of(lt, rt)
        for m, fn in methods.items():
            t = tally[(m, key)]

            def measure(im, l_true, r_true):
                got = fn(im)
                if not got:
                    return None
                mid = ((got[0][0] + got[1][0]) / 2, (got[0][1] + got[1][1]) / 2)
                true_mid = ((l_true[0] + r_true[0]) / 2, (l_true[1] + r_true[1]) / 2)
                return roll_of(*got) if math.dist(mid, true_mid) <= g else None

            r0 = measure(img, lt, rt)
            t["n"] += 1
            if r0 is not None:
                t["has"] += 1
                t["err"].append(abs(wrap(r0 - true0)))
            for ang in a.angles:
                im2, (l2, r2) = rotate(img, [lt, rt], ang)
                if not all(0 <= c < s for c in (*l2, *r2)):
                    continue
                t["n_rot"] += 1
                r2_meas = measure(im2, l2, r2)
                if r2_meas is None:
                    continue
                t["has_rot"] += 1
                if r0 is not None:
                    t["chg"].append(abs(wrap((r2_meas - r0) - (roll_of(l2, r2) - true0))))

    def stats(xs):
        if not xs:
            return "-"
        return f"{statistics.mean(xs):4.1f} / {statistics.median(xs):4.1f} / {max(xs):5.1f}"

    print(f"{a.weights} on {a.flight} plane crops (conf {a.conf}, rotations {a.angles})")
    print(f"{'size':<9} {'method':<7} {'has roll (as cut)':>18} {'err vs labels mean/med/max':>28}"
          f" {'has roll (rotated)':>19} {'change err mean/med/max':>25}")
    for k in KEYS:
        for m in methods:
            t = tally[(m, k)]
            print(f"{k:<9} {m:<7} {t['has']:>8}/{t['n']:<9} {stats(t['err']):>28}"
                  f" {t['has_rot']:>9}/{t['n_rot']:<9} {stats(t['chg']):>25}")


if __name__ == "__main__":
    main()
