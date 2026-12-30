"""Measure the camera's focal length (and lens distortion) from a checkerboard clip.

    python tools/calibrate_camera.py data/calib01.mp4 --corners 9x6 --square-mm 30

Why: the controller turns pixels into angles and distances with
camera.focal_px (config/control.json, 933 px = the Wide Camera Module 3's
~102 deg). pi5's camera reports as the standard imx708 (~66 deg, ~1770 px),
TUNING_LOG 3.10f. A wrong focal length scales every range and error in metres.

Recording the clip (on the Pi, same mode as the flights: 2304x1296, the
session's camera.json, so the same focus):
    python3 pi/record.py rec -t 30 --prefix calib --note "checkerboard"
Print a checkerboard (e.g. 10 x 7 squares = 9 x 6 inner corners) as large as
you can, glue it flat to card, measure one square. Hold it 2-5 m from the
camera (it must look sharp with the flight focus) and move it slowly: all
over the picture, especially the corners and edges, tilted up to ~45 deg
different ways. 20-30 s is plenty.

Prints the focal length (fx, fy), image centre, distortion, the fields of
view, how well the model fits (reprojection error, px) and what to put in
config/control.json. Saves results/<clip>_calib.json. Changes no settings.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent


def find_corners(video, pattern, step, max_views):
    """Checkerboard corners from every step-th frame; spread-out views, at most max_views."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")
    views, size, f = [], None, 0
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if f % step == 0:
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            size = grey.shape[::-1]
            found, c = cv2.findChessboardCorners(grey, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH
                                                 + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK)
            if found:
                views.append((f, cv2.cornerSubPix(grey, c, (11, 11), (-1, -1), crit)))
        f += 1
    cap.release()
    if len(views) > max_views:                       # keep an even spread through the clip
        idx = np.linspace(0, len(views) - 1, max_views).astype(int)
        views = [views[i] for i in idx]
    return views, size, f


def coverage(views, size, grid=4):
    """Which cells of a grid x grid split of the picture any corner fell in."""
    W, H = size
    hit = np.zeros((grid, grid), bool)
    for _, c in views:
        for x, y in c.reshape(-1, 2):
            hit[min(grid - 1, int(y / H * grid)), min(grid - 1, int(x / W * grid))] = True
    return hit


def main():
    p = argparse.ArgumentParser(description="Camera focal length from a checkerboard clip.")
    p.add_argument("video")
    p.add_argument("--corners", default="9x6", help="inner corners per row x per column")
    p.add_argument("--square-mm", type=float, default=30.0, help="size of one square (only scales distances)")
    p.add_argument("--step", type=int, default=5, help="look at every N-th frame")
    p.add_argument("--max-views", type=int, default=40)
    p.add_argument("--out", default=REPO / "results")
    a = p.parse_args()

    pattern = tuple(int(n) for n in a.corners.lower().split("x"))
    views, size, n_frames = find_corners(a.video, pattern, a.step, a.max_views)
    print(f"{a.video}: {n_frames} frames, {size[0]}x{size[1]}, checkerboard found in {len(views)} used views")
    if len(views) < 8:
        raise SystemExit("Too few views with the whole checkerboard (need >= 8; 20+ is better). "
                         "Check --corners, sharpness and lighting.")
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * a.square_mm
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera([obj] * len(views), [c for _, c in views],
                                                     size, None, None)
    per_view = []
    for (f, c), rv, tv in zip(views, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        per_view.append((float(np.sqrt(np.mean(np.sum((proj - c) ** 2, axis=2)))), f, float(tv[2][0]) / 1000))

    W, H = size
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    hfov = 2 * math.degrees(math.atan(W / 2 / fx))
    vfov = 2 * math.degrees(math.atan(H / 2 / fy))
    cov = coverage(views, size)
    print(f"\nfocal length   fx {fx:.1f} px, fy {fy:.1f} px   (config camera.focal_px: 933 = Wide lens)")
    print(f"image centre   ({cx:.1f}, {cy:.1f})   (picture centre: ({W / 2:.0f}, {H / 2:.0f}))")
    print(f"field of view  {hfov:.1f} deg across, {vfov:.1f} deg up-down")
    print(f"distortion     k1 {dist[0][0]:+.4f}, k2 {dist[0][1]:+.4f}, p1 {dist[0][2]:+.5f}, "
          f"p2 {dist[0][3]:+.5f}, k3 {dist[0][4]:+.4f}")
    print(f"fit            reprojection error {rms:.2f} px overall (under ~1 px is good); "
          f"worst view {max(per_view)[0]:.2f} px at frame {max(per_view)[1]}")
    print(f"board distance {min(v[2] for v in per_view):.1f}-{max(v[2] for v in per_view):.1f} m "
          f"(if --square-mm is right)")
    print(f"coverage       corners reached {cov.sum()} of 16 picture areas"
          + ("" if cov.all() else " - also move the board into the empty areas (edges, corners):"))
    if not cov.all():
        for row in cov:
            print("               " + " ".join("#" if c else "." for c in row))
    lens = "Wide (~102 deg)" if hfov > 90 else "standard (~66 deg)" if 55 < hfov < 80 else "unexpected"
    print(f"\nLooks like the {lens} Camera Module 3. "
          f"To use it: set \"camera\": {{\"focal_px\": {(fx + fy) / 2:.0f}}} in config/control.json.")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{Path(a.video).stem}_calib.json"
    path.write_text(json.dumps({
        "video": str(a.video), "size": [W, H], "views": len(views), "rms_px": rms,
        "fx": fx, "fy": fy, "cx": cx, "cy": cy, "dist": dist.ravel().tolist(),
        "hfov_deg": hfov, "vfov_deg": vfov, "corners": list(pattern), "square_mm": a.square_mm,
    }, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
