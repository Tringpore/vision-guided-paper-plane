"""tools/flight_replay.py (a flight's log drawn on its video) and tools/view_tracker.py's new flags."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import flight_replay  # noqa: E402

COLS = ["frame", "t_s", "phase", "note", "throttle", "steering", "v_throttle", "v_steering", "status", "cue",
        "x", "y", "ye_m", "ze_m", "range_m", "target_x", "target_y", "track_ms", "cam_ms", "width", "roll"]


def fake_flight(tmp_path, n=30, size=(320, 180)):
    """A half-size 'fly' video with a dot moving right, its log and its .json."""
    video = tmp_path / "fly_000001.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    rows = []
    for i in range(n):
        img = np.full((size[1], size[0], 3), 90, np.uint8)
        cv2.circle(img, (40 + 6 * i, 90), 6, (255, 0, 255), -1)
        w.write(img)
        phase = "wait" if i < 10 else "guide"
        status = "searching" if i < 10 else ("coasting" if i % 5 == 0 else "tracking")
        seen = i >= 10
        rows.append({"frame": i, "t_s": round(i / 30, 3), "phase": phase, "note": "", "throttle": 0.3 if seen else 0,
                     "steering": 0.1 if seen else 0, "v_throttle": "", "v_steering": "", "status": status,
                     "cue": "colour" if status == "tracking" else ("none" if seen else ""),
                     "x": 2 * (40 + 6 * i) if seen else "", "y": 180 if seen else "",
                     "ye_m": 0.2 if seen else "", "ze_m": -0.1 if seen else "", "range_m": 8.0 if seen else "",
                     "target_x": 320, "target_y": 170, "track_ms": 5, "cam_ms": i * 33.3, "width": 20 if seen else "",
                     "roll": ""})
    w.release()
    with open(video.with_suffix(".csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, COLS)
        wr.writeheader()
        wr.writerows(rows)
    video.with_suffix(".json").write_text(json.dumps(
        {"scale_from_camera": 0.5, "flight": {"target_px": [320, 170], "horizon_y": 300}}))
    return video


def test_replay_draws_every_frame_with_the_panel(tmp_path):
    video = fake_flight(tmp_path)
    out = tmp_path / "out.mp4"
    saved = flight_replay.render(video, out, frames_out={16})
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 180 + flight_replay.PANEL_H
    frame = saved[16]
    # frame 16: the seen plane at x = 40 + 6 * 16 = 136 (video px), y 90 gets a green ring
    ring = frame[90 - 14:90 + 14, 136 - 14:136 + 14]
    assert ((ring[..., 1] > 180) & (ring[..., 0] < 60) & (ring[..., 2] < 60)).any()


def test_replay_cuts_and_slows_and_writes_a_gif(tmp_path):
    video = fake_flight(tmp_path)
    out, gif = tmp_path / "slow.mp4", tmp_path / "slow.gif"
    flight_replay.render(video, out, start=0.5, end=0.8, slow=4, gif=gif, gif_width=160, gif_step=1)
    cap = cv2.VideoCapture(str(out))
    assert 9 <= int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) <= 11          # 0.5-0.8 s of 30 fps
    assert abs(cap.get(cv2.CAP_PROP_FPS) - 7.5) < 0.1                   # 4x slower
    from PIL import Image
    im = Image.open(gif)
    assert im.size[0] == 160 and im.n_frames == int(cap.get(cv2.CAP_PROP_FRAME_COUNT))


def test_view_tracker_has_flight_and_slow_flags():
    out = subprocess.run([sys.executable, str(REPO / "tools" / "view_tracker.py"), "--help"],
                         capture_output=True, text=True)
    assert out.returncode == 0
    for flag in ("--flight", "--slow", "--start", "--end"):
        assert flag in out.stdout
