"""Run the colour-cycle ball finder (vision/ball_finder.py) over videos.

Usage:
    python tools/ball_find.py IMG_2167.MOV                  # summary + a contact sheet
    python tools/ball_find.py clip.mp4 --video              # also an annotated video
    python tools/ball_find.py data/venue_19nov/*.mp4 --quiet   # false-lock check on clips with no ball

For each video it prints when the ball was first confirmed (and with which
colours), how many frames after that it was found, and every lock: a new
confirmed ball id. A lock in a clip with no ball in it is a false lock. It
writes to --out (default results/ball/):
    <video>_ball.csv      one row per frame: found, x, y, w, h, aim_x, colour, id
    <video>_sheet.jpg     --sheet N sampled frames with the boxes drawn
    <video>_lock<id>.jpg  the frame at each lock (to check what it locked on)
    <video>_ball.mp4      with --video
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from vision.ball_finder import BallFinder, load_ball_config  # noqa: E402

COLS = ["frame", "t", "found", "coasting", "x", "y", "w", "h", "aim_x", "aim_y", "colour", "colours", "id",
        "n_tracks"]
BGR = {"red": (40, 40, 230), "yellow": (0, 210, 230), "green": (60, 200, 60), "cyan": (230, 220, 0),
       "blue": (230, 90, 30), "pink": (200, 80, 230), "white": (255, 255, 255)}


def draw(frame, finder, r, t):
    out = frame.copy()
    for (x, y, w, h), name, n_held, conf in finder.candidates():
        if not conf:
            cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), (150, 150, 150), 1)
    if r["x"] is not None:
        x0, y0 = int(r["x"] - r["w"] / 2), int(r["y"] - r["h"] / 2)
        col = (0, 255, 0) if r["found"] else (0, 200, 255)
        cv2.rectangle(out, (x0, y0), (int(x0 + r["w"]), int(y0 + r["h"])), col, 3)
        cv2.drawMarker(out, (int(r["x"]), int(r["y"])), col, cv2.MARKER_CROSS, 20, 2)
        label = f"BALL {r['colour']} ({'/'.join(r['colours'])})" + ("" if r["found"] else " coasting")
        cv2.putText(out, label, (max(x0, 4), max(y0 - 8, 18)), 0, 0.6, col, 2)
    H, W = out.shape[:2]
    cv2.line(out, (W // 2, 0), (W // 2, H), (200, 200, 200), 1)
    cv2.putText(out, f"{t:6.2f}s", (6, H - 8), 0, 0.6, (0, 255, 255), 2)
    return out


def run(video, cfg, out_dir, sheet_n=12, write_video=False, quiet=False):
    video = Path(video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pick = set(np.linspace(0, max(n_frames - 1, 0), sheet_n).astype(int)) if sheet_n else set()
    finder = BallFinder(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    writer, tiles, locks, rows = None, [], [], []
    seen_ids, first, proc_s = set(), None, 0.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        t0 = time.perf_counter()
        r = finder.update(frame, t)
        proc_s += time.perf_counter() - t0
        rows.append([i, f"{t:.3f}", int(r["found"]), int(r["coasting"])]
                    + [("" if r[k] is None else f"{r[k]:.1f}" if k in "xywh" else f"{r[k]:.3f}")
                       for k in ("x", "y", "w", "h", "aim_x", "aim_y")]
                    + [r["colour"] or "", "/".join(r["colours"]), r["id"] or "", r["n_tracks"]])
        if r["id"] is not None and r["id"] not in seen_ids:
            seen_ids.add(r["id"])
            if first is None:
                first = (t, list(r["colours"]))
            tr = finder.ball()
            locks.append((t, r["id"], r["x"], r["y"], r["w"], r["h"], "/".join(r["colours"]),
                          bool(tr and tr.reacquired)))
            cv2.imwrite(str(out_dir / f"{stem}_lock{r['id']}.jpg"), draw(frame, finder, r, t))
        if i in pick or write_video:
            img = draw(frame, finder, r, t)
            if i in pick:
                tiles.append(img)
            if write_video:
                if writer is None:
                    writer = cv2.VideoWriter(str(out_dir / f"{stem}_ball.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (img.shape[1], img.shape[0]))
                writer.write(img)
        i += 1
    cap.release()
    if writer:
        writer.release()
    with open(out_dir / f"{stem}_ball.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    if tiles:
        th = 240
        tiles = [cv2.resize(im, (int(im.shape[1] * th / im.shape[0]), th)) for im in tiles]
        per = 4 if tiles[0].shape[1] > tiles[0].shape[0] else 6
        tw = max(im.shape[1] for im in tiles)
        tiles = [cv2.copyMakeBorder(im, 0, 0, 0, tw - im.shape[1], cv2.BORDER_CONSTANT) for im in tiles]
        while len(tiles) % per:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out_dir / f"{stem}_sheet.jpg"),
                    np.vstack([np.hstack(tiles[k:k + per]) for k in range(0, len(tiles), per)]))

    n = len(rows)
    found = np.array([r[2] for r in rows]) if rows else np.zeros(0)
    after = found[int(first[0] * fps):] if first else np.zeros(0)
    summ = {"video": stem, "frames": n, "seconds": n / fps, "first_lock_s": first[0] if first else None,
            "first_colours": first[1] if first else None, "locks": locks,
            "found_after_first": float(after.mean()) if after.size else 0.0,
            "ms_per_frame": 1000 * proc_s / max(n, 1)}
    if not quiet or locks:
        print(f"{stem}: {n} frames ({n / fps:.1f} s), {summ['ms_per_frame']:.1f} ms/frame at "
              f"{cfg['proc_width']} px wide")
        if first:
            print(f"  first lock at {first[0]:.2f} s after seeing {'/'.join(first[1])}; found in "
                  f"{100 * summ['found_after_first']:.0f}% of frames after that")
        else:
            print("  no lock")
        for t, bid, x, y, w, h, cols, re in locks:
            print(f"  lock id {bid} at {t:7.2f} s  centre ({x:.0f},{y:.0f}) size {w:.0f}x{h:.0f}  "
                  f"colours {cols or '-'}{'  (re-acquired)' if re else ''}")
    return summ


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("videos", nargs="+")
    p.add_argument("--out", type=Path, default=REPO / "results" / "ball")
    p.add_argument("--config", help="JSON with finder settings (defaults: vision/ball_finder.py DEFAULTS)")
    p.add_argument("--sheet", type=int, default=12, help="frames in the contact sheet (0 = none)")
    p.add_argument("--video", action="store_true", help="write an annotated video")
    p.add_argument("--quiet", action="store_true", help="print only videos with a lock")
    for k, typ in (("proc_width", int), ("n_colours", int), ("window_s", float), ("s_min", int),
                   ("v_min", int), ("hue_sep", float), ("min_hold_frames", int), ("keep_s", float)):
        p.add_argument("--" + k.replace("_", "-"), dest=k, type=typ)
    a = p.parse_args()
    cfg = load_ball_config(a.config, {k: getattr(a, k) for k in
                                      ("proc_width", "n_colours", "window_s", "s_min", "v_min", "hue_sep",
                                       "min_hold_frames", "keep_s")})
    res = [run(v, cfg, a.out, 0 if a.quiet else a.sheet, a.video, a.quiet) for v in a.videos]
    if len(res) > 1:
        n_lock = sum(1 for r in res if r["locks"])
        print(f"\n{len(res)} videos, {sum(r['seconds'] for r in res) / 60:.1f} min; "
              f"{n_lock} with a lock, {sum(len(r['locks']) for r in res)} locks in total")


if __name__ == "__main__":
    main()
