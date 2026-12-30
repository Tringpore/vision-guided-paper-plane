"""Score the YOLO plane detector honestly: each flight with the model that never saw it.

    python tools/yolo_eval.py                    # both parts, every fold
    python tools/yolo_eval.py --part crops       # detector alone, on the exported crops
    python tools/yolo_eval.py --part tracker     # tracker with / without it, every labelled flight
    python tools/yolo_eval.py --part tracker --extra   # + stress tests: no motion; old wing saturation

Part 1 (crops): on the held-out flight's crops (tools/yolo_dataset.py), how
often the plane is found (by plane size) and how often something else is
boxed, at a few confidence thresholds; the colour detector on the same crops
for comparison. Motion can't be scored this way (it needs the video before
each frame) - see the tracker part.

Part 2 (tracker): tools/run_tracker.py's tracker with and without the
learned candidate source (tracker setting learned_weights), scored with
tools/scoring.py against the labels, on every labelled flight.

Results: printed, and saved to results/yolo/eval_<part>.json.
"""

import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from run_tracker import run  # noqa: E402
from scoring import SIZE_BUCKETS, score, wing_truth_from_label_csv  # noqa: E402
from vision.detector import Detector, load_config  # noqa: E402
from vision.tracker import SEARCHING  # noqa: E402

YOLO_DIR = REPO / "results" / "yolo"
FLIGHTS = ["flight01", "flight02", "flight06", "flight07", "flight08"]
THRESHOLDS = [0.1, 0.25, 0.5]


def weights(fold):
    return YOLO_DIR / "runs" / f"fold_{fold}" / "weights" / "last.pt"


def bucket(w):
    return next(n for lo, hi, n in SIZE_BUCKETS if lo <= w < hi)


def read_box(path, s):
    line = Path(path).read_text().strip()
    if not line:
        return None
    _, cx, cy, w, h = map(float, line.split())
    return cx * s, cy * s, w * s, h * s


def eval_crops(folds, cfg):
    from vision.learned import LearnedDetector
    det_cfg = copy.deepcopy(cfg)
    det_cfg["motion"]["enabled"] = False
    colour = Detector(det_cfg)
    rows = list(csv.DictReader(open(YOLO_DIR / "data" / "crops.csv")))
    out = {}
    for fold in folds:
        model = LearnedDetector(weights(fold), conf=min(THRESHOLDS))
        tallies = {}         # (method, size bucket or "neg") -> [hit, false, n]
        for r in (r for r in rows if r["source"] == fold):
            img = cv2.imread(str(YOLO_DIR / "data" / "images" / fold / f"{r['file']}.jpg"))
            truth = read_box(YOLO_DIR / "data" / "labels" / fold / f"{r['file']}.txt", img.shape[0])
            key = bucket(float(r["plane_w"])) if r["kind"] == "pos" else "neg"
            if r["kind"] == "pos" and truth is None:
                continue
            boxes = model.detect_crop(img)
            cands = {f"yolo@{th}": [(b[0], b[1]) for b in boxes if b[4] >= th] for th in THRESHOLDS}
            cands["colour"] = [(d.cx, d.cy) for d in colour.detect(img, find_target=False).plane_colour]
            for m, pts in cands.items():
                t = tallies.setdefault(m, {}).setdefault(key, [0, 0, 0])
                t[2] += 1
                if truth is None:
                    t[1] += bool(pts)
                    continue
                g = max(10.0, max(truth[2], truth[3]) / 2)
                near = [math.dist(p, truth[:2]) <= g for p in pts]
                t[0] += any(near)
                t[1] += not all(near)          # something boxed away from the plane
        out[fold] = tallies
        print(f"\n== {fold} (held out): crops, found / something else boxed")
        keys = [n for *_, n in SIZE_BUCKETS] + ["neg"]
        print(f"{'method':<11}" + "".join(f"{k:>22}" for k in keys))
        for m, t in tallies.items():
            cells = []
            for k in keys:
                if k not in t:
                    cells.append(f"{'-':>22}")
                elif k == "neg":
                    cells.append(f"{'false ' + str(t[k][1]) + '/' + str(t[k][2]):>22}")
                else:
                    cells.append(f"{f'{t[k][0]}/{t[k][2]} (else {t[k][1]})':>22}")
            print(f"{m:<11}" + "".join(cells))
    return out


def track_score(states, truth):
    pos = {f: (s.x, s.y) if s.status != SEARCHING else None for f, s in states.items()}
    sc = score(pos, truth)
    cues = {}
    for s in states.values():
        if s.status != SEARCHING:
            cues[s.cue] = cues.get(s.cue, 0) + 1
    sc["cues"] = cues
    return sc


def variants(cfg, extra):
    """name -> (detector/tracker config, use yolo?). Config copies only; the file is untouched."""
    v = {"baseline": (cfg, False), "with yolo": (cfg, True)}
    if extra:
        no_motion = copy.deepcopy(cfg)
        no_motion["motion"]["enabled"] = False
        v["no motion"] = (no_motion, False)
        v["no motion + yolo"] = (no_motion, True)
        # Wing saturation before TUNING_LOG 3.6 (the settings flight08's shadow beat).
        old = copy.deepcopy(cfg)
        old["wing_left"]["colour"]["s_lo"], old["wing_right"]["colour"]["s_lo"] = 96, 130
        v["old saturation"] = (old, False)
        v["old saturation + yolo"] = (old, True)
    return v


def eval_tracker(flights, cfg, conf, extra=False):
    out = {}
    for fl in flights:
        rows = list(csv.DictReader(open(REPO / "labels" / f"{fl}.csv")))
        truth = wing_truth_from_label_csv(rows)
        video = REPO / "data" / f"{fl}.mp4"
        res = {}
        for name, (base, yolo) in variants(cfg, extra).items():
            c = copy.deepcopy(base)
            if yolo:
                c.setdefault("tracker", {}).update(learned_weights=str(weights(fl)), learned_conf=conf)
            t0 = time.perf_counter()
            states = run(video, c, quiet=True)
            res[name] = track_score(states, truth)
            res[name]["secs"] = time.perf_counter() - t0
        out[fl] = res
        for name, s in res.items():
            print(f"{fl:<9} {name:<22} on plane {100 * s['hit_rate']:5.1f}% of {s['frames']}  "
                  f"wrong {s['wrong_place']:>2}  on hidden {s['on_hidden']:>2}  "
                  f"err {s['mean_err']:.1f} px  cues {s['cues']}  ({s['secs']:.0f} s)")
    return out


def main():
    p = argparse.ArgumentParser(description="Score the YOLO detector, each flight held out.")
    p.add_argument("--part", choices=["crops", "tracker", "both"], default="both")
    p.add_argument("--folds", nargs="+", default=FLIGHTS)
    p.add_argument("--conf", type=float, default=0.25, help="tracker part: confidence threshold")
    p.add_argument("--extra", action="store_true",
                   help="tracker part: also without motion, and with the old wing saturation")
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    a = p.parse_args()
    cfg = load_config(a.config)
    if a.part in ("crops", "both"):
        res = eval_crops(a.folds, cfg)
        (YOLO_DIR / "eval_crops.json").write_text(json.dumps(res, indent=1))
    if a.part in ("tracker", "both"):
        res = eval_tracker(a.folds, cfg, a.conf, a.extra)
        (YOLO_DIR / f"eval_tracker_conf{a.conf}{'_extra' if a.extra else ''}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
