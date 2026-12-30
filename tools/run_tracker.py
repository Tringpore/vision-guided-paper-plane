"""Run the tracker over a video and score it against your labels.

Usage:
    python tools/run_tracker.py data/flight02.mp4 [--config config/detector.json]

Writes results/<video>_track.csv (one row per frame: status, position,
speed, width, roll, uncertainty, which cue updated it). If labels exist it
prints how often the tracker was on the plane, compared with the
frame-by-frame detector (from results/<video>_detections.csv, written by
run_detector.py - run that first for the comparison).
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from labels import load_timestamps  # noqa: E402
from scoring import (format_report, format_roll_report, score, score_roll,  # noqa: E402
                     truth_from_label_csv, wing_truth_from_label_csv)
from vision.detector import Detector, load_config  # noqa: E402
from vision.tracker import SEARCHING, Tracker  # noqa: E402

COLS = ["frame", "t_ms", "status", "cue", "x", "y", "vx", "vy", "width", "roll", "roll_rate",
        "pos_std", "misses"]


def run(video, cfg, out_dir=None, quiet=False):
    """Track through the video. Returns {frame: TrackState}."""
    video = Path(video)
    tracker = Tracker(Detector(cfg), cfg)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pts = video.with_name(f"{video.stem}_pts.txt")
    times = load_timestamps(pts) if pts.exists() else None

    states, f, t0 = {}, 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_ms = times[f] if times and f < len(times) else f * 1000 / fps
        states[f] = (t_ms, tracker.step(frame, t_ms / 1000))
        f += 1
    secs = time.perf_counter() - t0

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{video.stem}_track.csv"
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(COLS)
            for i, (t_ms, s) in states.items():
                vals = [s.x, s.y, s.vx, s.vy, s.width, s.roll, s.roll_rate, s.pos_std]
                w.writerow([i, round(t_ms, 3), s.status, s.cue or ""]
                           + ["" if v is None else round(v, 2) for v in vals] + [s.misses])
        if not quiet:
            print(f"{f} frames in {secs:.1f} s ({f / max(secs, 1e-9):.0f} fps). Track: {path}")
    return {i: s for i, (_, s) in states.items()}


def summarise(states, truth, quiet=False):
    """Score tracker positions against truth; returns the score dict."""
    pos = {f: (s.x, s.y) if s.status != SEARCHING else None for f, s in states.items()}
    sc = score(pos, truth)
    if quiet:
        return sc
    tracked = [f for f, s in states.items() if s.status != SEARCHING]
    by_cue = {}
    for s in states.values():
        if s.status != SEARCHING:
            by_cue[s.cue] = by_cue.get(s.cue, 0) + 1
    visible = sorted(f for f, t in truth.items() if t != "hidden")
    hits = sorted(f for f in visible if pos.get(f) and
                  ((pos[f][0] - truth[f]["cx"]) ** 2 + (pos[f][1] - truth[f]["cy"]) ** 2) ** 0.5
                  <= max(10, max(truth[f].get("w", 0), truth[f].get("h", 0)) / 2))
    print(f"tracking from frame {tracked[0] if tracked else '-'} to {tracked[-1] if tracked else '-'}; "
          f"updated by colour {by_cue.get('colour', 0)}, motion {by_cue.get('motion', 0)}, "
          + (f"learned {by_cue['learned']}, " if "learned" in by_cue else "") +
          f"coasting {by_cue.get('none', 0)} frames")
    if visible:
        print(f"labelled plane visible frames {visible[0]}-{visible[-1]}; "
              f"tracker last on the plane at frame {hits[-1] if hits else '-'}")
    print(format_report("tracker", sc))
    return sc


def main():
    p = argparse.ArgumentParser(description="Run the tracker on a video and score it.")
    p.add_argument("video")
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    p.add_argument("--labels", help="label CSV (default: labels/<video>.csv)")
    p.add_argument("--out", default=REPO / "results")
    p.add_argument("--learned", help="experimental: YOLO weights to add as a candidate source "
                   "(tracker setting learned_weights; needs ultralytics)")
    a = p.parse_args()

    cfg = load_config(a.config)
    if a.learned:
        cfg.setdefault("tracker", {})["learned_weights"] = a.learned
    states = run(a.video, cfg, Path(a.out))

    stem = Path(a.video).stem
    label_csv = Path(a.labels) if a.labels else REPO / "labels" / f"{stem}.csv"
    if not label_csv.exists():
        print(f"No labels at {label_csv}; skipping scoring.")
        return
    rows = list(csv.DictReader(open(label_csv)))
    wings = cfg["plane_mode"] == "wings"
    truth = wing_truth_from_label_csv(rows) if wings else truth_from_label_csv(rows)
    print(f"\nScored against {label_csv}  (hit = within max(10 px, half the box size))")
    summarise(states, truth)

    det_csv = Path(a.out) / f"{stem}_detections.csv"
    if det_csv.exists():
        base = {}
        for r in csv.DictReader(open(det_csv)):
            base[int(r["frame"])] = (float(r["colour_cx"]), float(r["colour_cy"])) if r["colour_cx"] else None
        print(format_report("detector", score(base, truth)) + "   <- frame by frame, no memory")
    if wings:
        poses = {f: (s.x, s.y, s.roll) for f, s in states.items()
                 if s.status != SEARCHING and s.roll is not None}
        print(format_roll_report("roll", score_roll(poses, truth)))


if __name__ == "__main__":
    main()
