"""Run the detector over a whole video, frame by frame, and score it.

Usage:
    python tools/run_detector.py data/flight01.mp4 [--config config/detector.json]

Writes results/<video>_detections.csv (one row per frame). If you've labelled
the video (labels/<video>.csv exists), it also prints how often each cue
found the plane, split by how big the plane looked (i.e. how far away).
In wings mode it also scores each wing on its own, and the roll angle.

This is the no-memory baseline: each frame is judged on its own, and the
best candidate wins (biggest blob, or best-scoring wing pair). The tracker
will be compared against it.

The "... (any)" lines ask a different question: was the plane anywhere among
the candidates? That's the best a tracker could do by picking the right one.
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

PLANE_CUES = ("colour", "motion", "either", "colour (any)", "motion (any)")
WING_CUES = ("left wing", "right wing", "left (any)", "right (any)")


def _xy(d):
    return (d.cx, d.cy) if d else None


def run(video, config_path, out_dir):
    video = Path(video)
    det = Detector(load_config(config_path))
    mode = det.cfg["plane_mode"]
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pts = video.with_name(f"{video.stem}_pts.txt")
    times = load_timestamps(pts) if pts.exists() else None

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video.stem}_detections.csv"
    picks = {c: {} for c in PLANE_CUES + WING_CUES + ("target", "roll", "blob roll")}

    cols = ["frame", "t_ms"]
    for c in ("colour", "motion", "target"):
        cols += [f"{c}_{k}" for k in ("cx", "cy", "w", "h")]
    cols += ["colour_n", "motion_n", "roll", "blob_roll", "wing_sep"]

    t_start = time.perf_counter()
    f = 0
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = det.detect(frame)
            best_c = res.plane_colour[0] if res.plane_colour else None
            best_m = res.plane_motion[0] if res.plane_motion else None
            pair = res.wing_pairs[0] if res.wing_pairs else None
            t = times[f] if times and f < len(times) else round(f * 1000 / fps, 3)
            row = [f, t]
            for d in (best_c, best_m, res.target):
                row += [round(v, 1) for v in (d.cx, d.cy, d.w, d.h)] if d else [""] * 4
            row += [len(res.plane_colour), len(res.plane_motion)]
            row += [round(v, 2) for v in (pair.roll, pair.blob_roll, pair.sep)] if pair else [""] * 3
            w.writerow(row)

            picks["colour"][f] = _xy(best_c)
            picks["motion"][f] = _xy(best_m)
            picks["either"][f] = _xy(best_c or best_m)
            picks["colour (any)"][f] = [_xy(d) for d in res.plane_colour]
            picks["motion (any)"][f] = [_xy(d) for d in res.plane_motion]
            picks["left wing"][f] = _xy(res.wing_left[0] if res.wing_left else None)
            picks["right wing"][f] = _xy(res.wing_right[0] if res.wing_right else None)
            picks["left (any)"][f] = [_xy(d) for d in res.wing_left]
            picks["right (any)"][f] = [_xy(d) for d in res.wing_right]
            picks["target"][f] = _xy(res.target)
            picks["roll"][f] = (pair.cx, pair.cy, pair.roll) if pair else None
            picks["blob roll"][f] = (pair.cx, pair.cy, pair.blob_roll) if pair else None
            f += 1

    secs = time.perf_counter() - t_start
    print(f"{f} frames in {secs:.1f} s ({f / max(secs, 1e-9):.0f} fps on this machine), "
          f"plane marking: {mode}")
    print(f"Detections: {out_path}")
    return mode, picks


def main():
    p = argparse.ArgumentParser(description="Run the detector on a video and score it.")
    p.add_argument("video")
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    p.add_argument("--labels", help="label CSV (default: labels/<video>.csv)")
    p.add_argument("--out", default=REPO / "results")
    a = p.parse_args()

    mode, picks = run(a.video, a.config, Path(a.out))

    label_csv = Path(a.labels) if a.labels else REPO / "labels" / f"{Path(a.video).stem}.csv"
    if not label_csv.exists():
        print(f"No labels at {label_csv}; skipping scoring.")
        return
    rows = list(csv.DictReader(open(label_csv)))
    print(f"\nScored against {label_csv}  (hit = within max(10 px, half the box size))")

    plane_truth = wing_truth_from_label_csv(rows) if mode == "wings" else truth_from_label_csv(rows)
    print("Plane centre:")
    for cue in PLANE_CUES:
        print(format_report(cue, score(picks[cue], plane_truth)))
    if mode == "wings":
        print("Each wing on its own:")
        for cue, cls in zip(WING_CUES, ("wing_left", "wing_right") * 2):
            print(format_report(cue, score(picks[cue], truth_from_label_csv(rows, cls))))
        print("Roll (on frames where the pair was in the right place):")
        print(format_roll_report("pair line", score_roll(picks["roll"], plane_truth)))
        print(format_roll_report("blob tilt", score_roll(picks["blob roll"], plane_truth)))
    print("Target:")
    print(format_report("target", score(picks["target"], truth_from_label_csv(rows, "target"))))


if __name__ == "__main__":
    main()
