"""How fast the tracker finds the plane again after losing it (tracker setting reacquire_s).

    python tools/reacquire_test.py data/flight08.mp4 --learned results/yolo/runs/fold_flight08/weights/last.pt

The plane is made to vanish on purpose for --hide frames (default 20, more
than max_coast), using a background plate (per-pixel median of the clip; the
camera is still):
  --hide-mode frame  (default) the whole picture is replaced by the plate, like
                     a camera dropout: plane, shadow and motion all vanish, so
                     the track is dropped.
  --hide-mode plane  only the labelled plane is covered; its shadow stays (the
                     tracker then tends to follow the shadow instead of dropping).
Then it reappears, and we count the
frames until the tracker is on the plane again (within the scorer's hit gate)
and any frames it is confidently somewhere else. This is done starting at
every --every-th labelled frame, each as its own replay from the start, for:
  colour only        today's tracker (only colour can restart a track)
  + YOLO             YOLO as a candidate while tracking (3.10), no re-finding
  + YOLO re-find     + reacquire_s (TUNING_LOG 3.10j)
  + veto N           (--veto N ...) + learned_veto_frames N (3.10k)
Each variant is also run once with nothing hidden ("normal flight"), so
changes that hurt ordinary tracking show up.
--weak: also with the old wing saturation (96 / 130, before 3.6), where colour
fails far away, as in the 3.10 stress tests.
Results so far: docs/TUNING_LOG.md 3.10j.
"""

import argparse
import copy
import csv
import math
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from labels import load_timestamps  # noqa: E402
from scoring import gate, score, wing_truth_from_label_csv  # noqa: E402
from vision.detector import Detector, load_config  # noqa: E402
from vision.tracker import SEARCHING, Tracker  # noqa: E402


def read_frames(video):
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def plate(frames, n=60):
    """Per-pixel median over n frames spread through the clip: the scene without the plane."""
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    H = frames[0].shape[0]
    out = np.empty_like(frames[0])
    for y in range(0, H, 128):                       # in strips, so it fits in a Pi's memory
        out[y:y + 128] = np.median(np.stack([frames[i][y:y + 128] for i in idx]), axis=0)
    return out


def hidden(frame, bg, t, pad=1.5):
    """frame with the labelled plane (truth t) covered by the background."""
    w, h = t.get("w", 20), t.get("h", 20)
    half_w, half_h = pad * w / 2 + 10, max(pad * h / 2, 0.45 * w) + 10   # tall enough for the legs
    H, W = frame.shape[:2]
    x0, x1 = max(0, int(t["cx"] - half_w)), min(W, int(t["cx"] + half_w) + 1)
    y0, y1 = max(0, int(t["cy"] - half_h)), min(H, int(t["cy"] + half_h) + 1)
    out = frame.copy()
    out[y0:y1, x0:x1] = bg[y0:y1, x0:x1]
    return out


def replay(frames, times, cfg, truth, bg, start, hide, mode="frame", score_all=False, pace=False):
    """Run the tracker over the clip with the plane hidden in [start, start + hide).
    Returns (frames until back on the plane after it reappears or None, wrong frames
    after it reappears, was the track dropped while hidden).
    score_all: nothing hidden; returns (on plane %, wrong frames) over the whole clip.
    pace: feed frames at their real times, as a live camera would (for --thread)."""
    tr = Tracker(Detector(cfg), cfg)
    back, wrong, dropped = None, 0, False
    pos = {}
    t0 = time.perf_counter()
    try:
        for f, frame in enumerate(frames):
            if pace:
                wait = t0 + times[f] - times[0] - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            t = truth.get(f)
            if start <= f < start + hide:
                if mode == "frame":
                    frame = bg.copy()
                elif t not in (None, "hidden"):
                    frame = hidden(frame, bg, t)
            s = tr.step(frame, times[f])
            pos[f] = (s.x, s.y) if s.status != SEARCHING else None
            if start <= f < start + hide and s.status == SEARCHING:
                dropped = True
            if f < start + hide or t in (None, "hidden"):
                continue
            on = s.status != SEARCHING and math.dist((s.x, s.y), (t["cx"], t["cy"])) <= gate(t)
            if on and back is None:
                back = f - (start + hide)
            elif s.status != SEARCHING and not on:
                wrong += 1
    finally:
        if tr.async_learned is not None:
            tr.async_learned.close()
    if score_all:
        sc = score(pos, {k: v for k, v in truth.items() if k in pos})
        return 100 * sc["hit_rate"], sc["wrong_place"]
    return back, wrong, dropped


def main():
    p = argparse.ArgumentParser(description="Re-finding a lost plane, with and without YOLO.")
    p.add_argument("video")
    p.add_argument("--learned", required=True, help="YOLO weights (never trained on this flight)")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--hide", type=int, default=20, help="frames the plane is hidden")
    p.add_argument("--every", type=int, default=15, help="start a trial every N frames")
    p.add_argument("--hide-mode", choices=["frame", "plane"], default="frame")
    p.add_argument("--reacquire-s", type=float, default=1.0)
    p.add_argument("--weak", action="store_true", help="also with the old (weak) wing saturation")
    p.add_argument("--veto", type=int, nargs="*", default=[],
                   help="also re-find + learned_veto_frames N, for each N")
    p.add_argument("--thread", action="store_true",
                   help="YOLO in a background thread, frames fed at their real times (the Pi setting)")
    p.add_argument("--no-yolo-only", action="store_true", help="skip the '+ YOLO' variant")
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    a = p.parse_args()

    video = Path(a.video)
    frames = read_frames(video)
    pts = video.with_name(f"{video.stem}_pts.txt")
    times = [ms / 1000 for ms in load_timestamps(pts)] if pts.exists() else [i / 30 for i in range(len(frames))]
    truth = wing_truth_from_label_csv(list(csv.DictReader(open(REPO / "labels" / f"{video.stem}.csv"))))
    bg = plate(frames)

    base = load_config(a.config)
    yolo = {"learned_weights": a.learned, "learned_imgsz": a.imgsz, "learned_async": a.thread}
    variants = {"colour only": {}, "+ YOLO": yolo, "+ YOLO re-find": {**yolo, "reacquire_s": a.reacquire_s}}
    for n in a.veto:
        variants[f"+ re-find + veto {n}"] = {**variants["+ YOLO re-find"], "learned_veto_frames": n}
    if a.no_yolo_only:
        del variants["+ YOLO"]
    colours = {"current colours": None}
    if a.weak:
        colours["old saturation"] = (96, 130)
    visible = sorted(f for f, t in truth.items() if t != "hidden" and "w" in t)
    starts = [f for f in visible[::a.every] if f + a.hide < len(frames)]
    print(f"{video.name}: {'YOLO in background thread, real time; ' if a.thread else ''}hide {a.hide_mode} for {a.hide} frames, {len(starts)} starts, "
          f"frames {starts[0]}-{starts[-1]}")
    for cname, sat in colours.items():
        for vname, extra in variants.items():
            cfg = copy.deepcopy(base)
            if sat:
                cfg["wing_left"]["colour"]["s_lo"], cfg["wing_right"]["colour"]["s_lo"] = sat
            cfg.setdefault("tracker", {}).update(extra)
            pace = a.thread and "learned_weights" in extra
            normal = replay(frames, times, cfg, truth, bg, len(frames), 0, a.hide_mode, True, pace)
            rows = []
            for s0 in starts:
                back, wrong, dropped = replay(frames, times, cfg, truth, bg, s0, a.hide, a.hide_mode, pace=pace)
                w = truth[s0]["w"]
                rows.append((s0, w, back, wrong, dropped))
            found = [r for r in rows if r[2] is not None]
            delays = [r[2] for r in found]
            print(f"\n{cname}, {vname}: normal flight on plane {normal[0]:.1f}% / wrong {normal[1]}")
            print(f"{cname}, {vname}: back on the plane in {len(found)}/{len(rows)} trials"
                  + (f", after {statistics.median(delays)} frames (median), max {max(delays)}" if delays else "")
                  + f"; wrong frames after reappearing {sum(r[3] for r in rows)}")
            print("  start  plane px  dropped  back after (frames)  wrong")
            for s0, w, back, wrong, dropped in rows:
                print(f"  {s0:5d}  {w:8.1f}  {'yes' if dropped else 'no':>7}  "
                      f"{'never' if back is None else back:>19}  {wrong:5d}")


if __name__ == "__main__":
    main()
