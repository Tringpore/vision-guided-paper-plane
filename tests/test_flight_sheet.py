"""tools/flight_sheet.py: the labelled frame sheet of a flight (24 Nov 2026)."""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import flight_sheet as fs  # noqa: E402

COLS = ["frame", "t_s", "phase", "note", "throttle", "steering", "v_throttle", "v_steering", "status", "cue",
        "x", "y", "ye_m", "ze_m", "range_m", "target_x", "target_y", "track_ms", "cam_ms", "width", "roll"]


def fake_run(tmp_path, frames=True, target=(1152.0, 682.0)):
    """A 4 s throw-in run like fly.py writes: log in full camera px (2304x1296), video note at
    half size (scale_from_camera 0.5), frames saved every 3 log rows at full size."""
    stem = tmp_path / "fly_120000"
    rows = []
    for i in range(120):
        t = i / 30
        phase = "arm" if t < 1 else "wait" if t < 1.5 else "settle" if t < 1.8 else "guide"
        seen = t >= 1.5 and t < 3.5
        x, y = 600 + (t - 1.5) * 250, 500 + (t - 1.5) * 80
        rows.append({"frame": i, "t_s": f"{t:.3f}", "phase": phase, "note": "plane lost: grace" if t >= 3.5 else "",
                     "throttle": 0.6, "steering": 0.2 if phase == "guide" else 0.0, "v_throttle": "", "v_steering": "",
                     "status": "tracking" if seen else ("coasting" if 3.5 <= t < 3.7 else "searching"),
                     "cue": ("colour" if i % 2 else "motion") if seen else "",
                     "x": f"{x:.1f}" if t >= 1.5 and t < 3.7 else "", "y": f"{y:.1f}" if t >= 1.5 and t < 3.7 else "",
                     "ye_m": "", "ze_m": "", "range_m": "6.0" if seen else "", "target_x": target[0],
                     "target_y": target[1], "track_ms": 1, "cam_ms": 33, "width": "80" if seen else "", "roll": "5"})
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    stem.with_suffix(".json").write_text(json.dumps({
        "width": 1152, "height": 648, "scale_from_camera": 0.5, "shutter_us": 4000, "gain": 9.0,
        "flight": {"launch": "throw_in", "config": "c.json", "target_px": list(target),
                   "guidance": {"kp_y": 0.07, "kd_y": 0.2, "min_throttle": 0.6, "max_throttle": 0.6}}}))
    if frames:
        d = Path(f"{stem}_frames")
        d.mkdir()
        for i in range(0, 120, 3):
            img = np.full((1296, 2304, 3), 120, np.uint8)
            cv2.imwrite(str(d / f"{i:06d}.jpg"), img)
    return stem


def test_sheet_is_made_next_to_the_run(tmp_path):
    stem = fake_run(tmp_path)
    out = fs.main([str(stem)])
    assert out == Path(f"{stem}_sheet.jpg") and out.exists()
    img = cv2.imread(str(out))
    assert img.shape[1] == 4 * (640 + 6) and img.shape[0] > 1000


def test_frames_start_near_the_first_fix_and_end_after_the_last(tmp_path):
    stem = fake_run(tmp_path)
    rows, meta = fs.load(stem)

    class A:
        all, t_from, t_to, tiles = False, None, None, 100
    chosen = fs.pick(rows, fs.Frames(stem), A, release_i=45)        # settle starts at 1.5 s = row 45
    assert chosen[0] >= 36 and chosen[0] <= 45                       # 0.3 s before
    assert chosen[-1] >= 105 and chosen[-1] <= 120                   # last fix 3.47 s + 0.5 s


def test_zoom_crops_round_the_path_and_ignores_a_zero_target(tmp_path):
    stem = fake_run(tmp_path, target=(0.0, 0.0))
    rows, _ = fs.load(stem)
    box = fs.zoom_box(rows, [45, 110], [0.0, 0.0], 2304, 1296)
    x0, y0, w, h = box
    assert x0 > 100 and w < 2304                                     # not stretched to the 0,0 corner
    assert x0 <= 600 <= x0 + w and y0 <= 500 <= y0 + h
    out = fs.main([str(stem), "--zoom", "-o", str(tmp_path / "z.jpg")])
    assert out.exists()


def test_falls_back_to_the_video(tmp_path):
    stem = fake_run(tmp_path, frames=False)
    vw = cv2.VideoWriter(str(stem.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1152, 648))
    for _ in range(120):
        vw.write(np.full((648, 1152, 3), 100, np.uint8))
    vw.release()
    out = fs.main([str(stem), "--tiles", "6", "--cols", "3", "--tile-width", "400", "-o", str(tmp_path / "v.jpg")])
    assert cv2.imread(str(out)).shape[1] == 3 * (400 + 6)
