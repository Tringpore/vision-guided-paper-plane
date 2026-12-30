"""Time and score the YOLO plane detector where it would really run (the Pi).

    python3 tools/pi_yolo_bench.py --weights results/yolo/last.onnx --flight flight08

Needs only OpenCV + numpy (the .onnx model runs through cv2.dnn, see
vision/learned.py). Export the model on the laptop first:

    python -c "from ultralytics import YOLO; YOLO('results/yolo/runs/fold_flight08/weights/last.pt').export(format='onnx', imgsz=320, opset=12)"

1. Detector speed alone, on search windows of a few sizes cut from the video.
2. The tracker on the whole flight, without YOLO and with YOLO every N
   frames (--every), with the current and the old, weaker wing saturation
   (where YOLO made the difference on the laptop): time per tracker step
   (mean / 95% / frames over the 33 ms budget; decoding not included) and the
   usual score against the labels. --lags / --thread: YOLO in the background
   instead (tracker setting learned_async, docs/TUNING_LOG.md 3.10d).

Use the model whose fold held this flight out (fold_flight08 for flight08).
"""

import argparse
import copy
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from run_tracker import load_timestamps  # noqa: E402
from scoring import score, wing_truth_from_label_csv  # noqa: E402
from vision.detector import Detector, load_config  # noqa: E402
from vision.learned import LearnedDetector  # noqa: E402
from vision.tracker import SEARCHING, Tracker  # noqa: E402


def bench_detector(weights, video, sizes=(80, 160, 320, 640), n=40, imgsz=320):
    det = LearnedDetector(weights, imgsz=imgsz)
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    H, W = frame.shape[:2]
    print(f"frame {W}x{H}; cv2 {cv2.__version__}, threads {cv2.getNumThreads()}")
    try:
        for s in sizes:
            crop = frame[(H - s) // 2:(H + s) // 2, (W - s) // 2:(W + s) // 2].copy()
            det.detect_crop(crop)                       # warm-up
            t = time.perf_counter()
            for _ in range(n):
                det.detect_crop(crop)
            print(f"  window {s:>3} px: {1000 * (time.perf_counter() - t) / n:6.1f} ms per call")
    finally:
        det.close()     # a Hailo board left open crashes Python at exit


def track(video, cfg, pace=False):
    """Like run_tracker.run, but times each tracker.step (video decoding not included).
    pace: feed frames at their real times (30 fps), as a live camera would, so a
    background detector gets the same time per frame as it would in flight."""
    tracker = Tracker(Detector(cfg), cfg)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pts = video.with_name(f"{video.stem}_pts.txt")
    times = load_timestamps(pts) if pts.exists() else None
    states, ms, f, late = {}, [], 0, 0
    t_start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_ms = times[f] if times and f < len(times) else f * 1000 / fps
        if pace:
            wait = t_start + f / fps - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                late += 1                 # couldn't keep up (decoding + last step)
        t = time.perf_counter()
        states[f] = tracker.step(frame, t_ms / 1000)
        ms.append(1000 * (time.perf_counter() - t))
        f += 1
    if tracker.async_learned is not None:
        tracker.async_learned.close()
    return states, np.array(ms), tracker, late


def bench_tracker(weights, flight, everies=(1,), lags=(), thread=False, imgsz=320):
    cfg = load_config(REPO / "config" / "detector.json")
    truth = wing_truth_from_label_csv(list(csv.DictReader(open(REPO / "labels" / f"{flight}.csv"))))
    old = copy.deepcopy(cfg)
    old["wing_left"]["colour"]["s_lo"], old["wing_right"]["colour"]["s_lo"] = 96, 130
    runs = [("current", cfg, {}), ("old saturation", old, {})]
    for n, c in (("current", cfg), ("old sat", old)):
        runs += [(f"{n} + yolo every {e}", c, {"learned_every": e}) for e in everies]
        runs += [(f"{n} + yolo bg, lag {g}", c, {"learned_async": True, "learned_sim_lag": g}) for g in lags]
        if thread:
            runs.append((f"{n} + yolo bg thread", c, {"learned_async": True}))
    for name, base, extra in runs:
        c = copy.deepcopy(base)
        if extra:
            c.setdefault("tracker", {}).update(learned_weights=str(weights), learned_imgsz=imgsz, **extra)
        pace = extra.get("learned_async") and not extra.get("learned_sim_lag")
        states, ms, tr, late = track(REPO / "data" / f"{flight}.mp4", c, pace=pace)
        pos = {f: (s.x, s.y) if s.status != SEARCHING else None for f, s in states.items()}
        sc = score(pos, truth)
        trk = np.array([s.status != SEARCHING for s in states.values()])
        tms = ms[trk] if trk.any() else ms
        ages = np.array(tr.learned_ages) * 30
        extra_txt = (f" | answers {len(ages)}, late by {ages.mean():.1f} frames (max {ages.max():.1f}; "
                     f"1/2/3+ frames: {int((ages < 1.5).sum())}/{int(((ages >= 1.5) & (ages < 2.5)).sum())}/{int((ages >= 2.5).sum())})"
                     if len(ages) else "")
        if pace:
            extra_txt += f" | frames behind the 30 fps clock {late}"
        print(f"{flight} {name:<26} on plane {100 * sc['hit_rate']:5.1f}%  wrong {sc['wrong_place']:>2}  "
              f"err {sc['mean_err']:4.1f} px | step: mean {tms.mean():5.1f} ms, "
              f"95% {np.percentile(tms, 95):5.1f}, max {tms.max():5.1f}, over 33 ms {int((tms > 33).sum()):>3}"
              f"/{len(tms)} | yolo calls {tr.learned_calls}{extra_txt}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Time and score YOLO on this machine.")
    p.add_argument("--weights", required=True)
    p.add_argument("--flight", default="flight08")
    p.add_argument("--part", choices=["detector", "tracker", "both"], default="both")
    p.add_argument("--every", type=int, nargs="*", default=[1, 2, 3, 4],
                   help="tracker part: run YOLO every N tracking frames (tracker setting learned_every)")
    p.add_argument("--lags", type=int, nargs="*", default=[],
                   help="tracker part: background YOLO, stand-in with a fixed lag of N frames")
    p.add_argument("--imgsz", type=int, default=320,
                   help="YOLO input size; must match the size the .onnx was exported at")
    p.add_argument("--thread", action="store_true",
                   help="tracker part: background YOLO in a real thread, frames fed at 30 fps")
    a = p.parse_args()
    if a.part in ("detector", "both"):
        bench_detector(a.weights, REPO / "data" / f"{a.flight}.mp4", imgsz=a.imgsz)
    if a.part in ("tracker", "both"):
        bench_tracker(a.weights, a.flight, a.every, a.lags, a.thread, a.imgsz)


if __name__ == "__main__":
    main()
