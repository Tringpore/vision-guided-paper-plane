"""Which marker colours does the empty scene already contain?

Point it at a few seconds of the venue with NO plane in view, from where the
camera will be. For each colour range it reports what the detector would
wrongly pick up. A colour whose mask stays empty is safe to use as a marker.

Usage:
    python tools/colour_check.py data/empty01.mp4 [--frames 30] [--save check.png]

Works on a video or a single photo, on the laptop or the Pi (no windows).
Checks a set of common fluorescent tape colours plus your current settings
in config/detector.json. --save writes a picture of where each colour was
found, so you can see what the problem objects are.
"""

import argparse
import copy
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from vision.detector import clean_mask, colour_mask, find_blobs, load_config  # noqa: E402

# Typical ranges for bright/fluorescent tape (OpenCV hue 0-179). Starting
# points only: real tape under real light will differ a bit.
PRESETS = {
    "red":        {"h_lo": 170, "h_hi": 8,   "s_lo": 120, "s_hi": 255, "v_lo": 100, "v_hi": 255},
    "orange":     {"h_lo": 5,   "h_hi": 22,  "s_lo": 120, "s_hi": 255, "v_lo": 120, "v_hi": 255},
    "yellow":     {"h_lo": 22,  "h_hi": 35,  "s_lo": 120, "s_hi": 255, "v_lo": 120, "v_hi": 255},
    "lime/green": {"h_lo": 35,  "h_hi": 80,  "s_lo": 100, "s_hi": 255, "v_lo": 100, "v_hi": 255},
    "cyan":       {"h_lo": 80,  "h_hi": 95,  "s_lo": 100, "s_hi": 255, "v_lo": 100, "v_hi": 255},
    "blue":       {"h_lo": 95,  "h_hi": 130, "s_lo": 100, "s_hi": 255, "v_lo": 80,  "v_hi": 255},
    "purple":     {"h_lo": 130, "h_hi": 150, "s_lo": 80,  "s_hi": 255, "v_lo": 80,  "v_hi": 255},
    "pink":       {"h_lo": 150, "h_hi": 175, "s_lo": 100, "s_hi": 255, "v_lo": 100, "v_hi": 255},
    "very bright (retroreflective)":
                  {"h_lo": 0,   "h_hi": 179, "s_lo": 0,   "s_hi": 255, "v_lo": 235, "v_hi": 255},
}
# Blobs smaller than this (full-size pixels) are ignored as noise.
MIN_BLOB = 4
# Below this average brightness (V, 0-255) the check can't tell much.
DARK = 50


def read_frames(path, n):
    """Up to n frames spread evenly through a video, or the image itself."""
    img = cv2.imread(str(path))
    if img is not None:
        return [img]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n
    want = set(np.linspace(0, max(0, total - 1), min(n, total)).astype(int).tolist())
    frames, i = [], 0
    while len(frames) < len(want):
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            frames.append(f)
        i += 1
    if not frames:
        raise SystemExit(f"No frames in: {path}")
    return frames


def check(frames, ranges, scale, close_px=2):
    """For each named range: how much of the empty scene it picks up."""
    blob_filter = {"min_area": MIN_BLOB, "max_area": float("inf"), "max_aspect": 1e9, "min_fill": 0.0}
    hsvs = []
    for f in frames:
        small = f if scale >= 1 else cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        hsvs.append(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))

    results = []
    for name, rng in ranges.items():
        pct, worst, max_blobs, hit_frames, worst_frame = [], None, 0, 0, 0
        for i, hsv in enumerate(hsvs):
            m = clean_mask(colour_mask(hsv, rng), 0, close_px)
            pct.append(100.0 * np.count_nonzero(m) / m.size)
            blobs = find_blobs(m, blob_filter, scale, (0, 0), name)
            if blobs:
                hit_frames += 1
                max_blobs = max(max_blobs, len(blobs))
                if worst is None or blobs[0].area > worst.area:
                    worst, worst_frame = blobs[0], i
        results.append({
            "name": name, "range": rng, "pct": float(np.mean(pct)),
            "hit_frames": hit_frames, "max_blobs": max_blobs,
            "biggest": worst, "biggest_frame": worst_frame,
        })
    # Safest first: fewest frames with anything, then smallest worst blob.
    results.sort(key=lambda r: (r["hit_frames"], r["biggest"].area if r["biggest"] else 0))
    return results


def verdict(r, n_frames):
    if "target" in r["name"]:   # this one is supposed to find something: the ball
        return "found (ball?)" if r["biggest"] else "NOT FOUND"
    if r["biggest"] is None:
        return "SAFE"
    if r["biggest"].area < 50 and r["hit_frames"] < n_frames / 2:
        return "ok (small specks)"
    return "RISKY"


def save_picture(frames, results, scale, path, cols=3, tile_w=480):
    """Grid of the worst frame per colour, with what it picked up painted red."""
    tiles = []
    for r in results:
        f = frames[r["biggest_frame"]]
        small = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else f.copy()
        m = clean_mask(colour_mask(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), r["range"]), 0, 2)
        tile = (small * 0.45).astype(np.uint8)
        tile[m > 0] = (0, 0, 255)
        h = int(tile.shape[0] * tile_w / tile.shape[1])
        tile = cv2.resize(tile, (tile_w, h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (tile_w, 26), (0, 0, 0), -1)
        cv2.putText(tile, f"{r['name']}: {verdict(r, len(frames))}", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    p = argparse.ArgumentParser(description="Check which marker colours the empty scene already contains.")
    p.add_argument("source", help="video or photo of the empty scene")
    p.add_argument("--frames", type=int, default=30, help="frames to sample from a video")
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    p.add_argument("--save", help="write a picture of what each colour picked up (e.g. check.png)")
    a = p.parse_args()

    cfg = load_config(a.config)
    ranges = copy.deepcopy(PRESETS)
    sections = ["plane"] if cfg["plane_mode"] == "single" else ["wing_left", "wing_right"]
    for sec in sections + ["target"]:
        ranges[f"your '{sec}' setting"] = cfg[sec]["colour"]

    frames = read_frames(a.source, a.frames)
    scale = cfg["process_scale"]
    results = check(frames, ranges, scale)

    n = len(frames)
    print(f"{n} frame(s) of the empty scene. Anything found here would be a false plane.")
    bright = float(np.median([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 2].mean() for f in frames]))
    print(f"Average brightness: {bright:.0f} / 255")
    if bright < DARK:
        print(f"WARNING: the scene is very dark, so few colours can pass at all and 'SAFE' "
              f"means little. Brighten the picture (longer shutter / more gain / more light) "
              f"and check again.")
    print()
    print(f"{'colour':<32} {'verdict':<18} {'frames hit':>10} {'% of image':>10}  biggest false blob")
    for r in results:
        b = r["biggest"]
        where = f"{b.area:.0f} px at ({b.cx:.0f}, {b.cy:.0f})" if b else "-"
        print(f"{r['name']:<32} {verdict(r, n):<18} {r['hit_frames']:>4}/{n:<5} {r['pct']:>9.3f}%  {where}")
    print("\nYour 'target' setting SHOULD find something: check its position is the ball. "
          "If the ball is the only thing a colour finds, that colour is still unsafe for the plane.")
    if a.save:
        save_picture(frames, results, scale, a.save)
        print(f"Picture: {a.save}")


if __name__ == "__main__":
    main()
