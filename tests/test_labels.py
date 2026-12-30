import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from labels import LabelSet, load_timestamps  # noqa: E402
from frames import FrameReader  # noqa: E402


def make_labels():
    return LabelSet("v.mp4", frame_count=21, width=640, height=480, fps=30.0)


def test_interpolates_between_keyframes():
    ls = make_labels()
    ls.set_box("plane", 0, 90, 90, 110, 110)       # centre 100,100 size 20
    ls.set_box("plane", 10, 190, 140, 230, 160)    # centre 210,150 size 40x20
    lab, src = ls.resolve("plane", 5)
    assert src == "interp"
    assert lab == {"cx": 155.0, "cy": 125.0, "w": 30.0, "h": 20.0}


def test_point_and_box_interpolate_position_only():
    ls = make_labels()
    ls.set_point("plane", 0, 0, 0)
    ls.set_box("plane", 4, 0, 0, 40, 40)
    lab, _ = ls.resolve("plane", 2)
    assert lab == {"cx": 10.0, "cy": 10.0}


def test_hidden_keyframe_breaks_interpolation():
    ls = make_labels()
    ls.set_point("plane", 0, 0, 0)
    ls.set_hidden("plane", 5)
    ls.set_point("plane", 10, 100, 100)
    assert ls.resolve("plane", 3) == (None, None)
    assert ls.resolve("plane", 5) == (None, "hidden")
    assert ls.resolve("plane", 7) == (None, None)


def test_plane_not_extrapolated_but_target_held():
    ls = make_labels()
    ls.set_point("plane", 5, 50, 50)
    ls.set_point("target", 5, 300, 200)
    assert ls.resolve("plane", 2) == (None, None)
    assert ls.resolve("plane", 8) == (None, None)
    assert ls.resolve("target", 0) == ({"cx": 300.0, "cy": 200.0}, "hold")
    assert ls.resolve("target", 20) == ({"cx": 300.0, "cy": 200.0}, "hold")


def test_copy_previous_skips_hidden():
    ls = make_labels()
    ls.set_point("plane", 2, 10, 20)
    ls.set_hidden("plane", 4)
    assert ls.copy_previous("plane", 6)
    assert ls.labels["plane"][6] == {"cx": 10.0, "cy": 20.0}
    assert not ls.copy_previous("plane", 1)


def test_save_load_roundtrip(tmp_path):
    ls = make_labels()
    ls.set_box("plane", 3, 0, 0, 10, 10)
    ls.set_hidden("plane", 7)
    ls.set_point("target", 0, 5, 5)
    ls.save(tmp_path / "v.json")
    back = LabelSet.load(tmp_path / "v.json")
    assert back.labels == ls.labels
    assert back.meta == ls.meta


def test_export_csv_uses_timestamps(tmp_path):
    ls = make_labels()
    ls.set_point("plane", 0, 0, 0)
    ls.set_point("plane", 2, 20, 0)
    pts = tmp_path / "v_pts.txt"
    pts.write_text("# timecode format v2\n1000.0\n1033.5\n1066.9\n")
    ls.export_csv(tmp_path / "v.csv", load_timestamps(pts))
    rows = list(csv.DictReader(open(tmp_path / "v.csv")))
    assert len(rows) == 21
    assert rows[1]["t_ms"] == "33.5"
    assert rows[1]["plane_cx"] == "10.0" and rows[1]["plane_src"] == "interp"
    assert rows[3]["t_ms"] == "100.0"          # past the pts file: falls back to fps
    assert rows[3]["plane_cx"] == "" and rows[3]["plane_src"] == ""


def test_frame_reader_random_access(tmp_path):
    # Each frame's brightness encodes its index, so we can check which frame came back.
    path = tmp_path / "synthetic.avi"
    n = 60
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), i * 4, np.uint8))
    w.release()

    r = FrameReader(path, cache_size=5)
    assert r.count == n
    for idx in [0, 1, 2, 10, 59, 3, 30, 31, 45, 44, 0, 20]:
        frame = r.get(idx)
        assert abs(int(frame.mean()) - idx * 4) <= 2, idx
