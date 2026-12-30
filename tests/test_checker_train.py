"""Per-frame plane positions in tools/checker_train.py (crops for the plane checker)."""
import json
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import checker_train as ct  # noqa: E402


def test_fixed_position_format_still_works():
    assert ct.plane_at([1148, 688], 0) == (1148.0, 688.0, None)
    assert ct.plane_at([1148, 688], 999) == (1148.0, 688.0, None)


def test_per_frame_positions():
    entry = {"3": [100, 200, 40], "6": [110, 205], "9": None}
    assert ct.plane_at(entry, 3) == (100.0, 200.0, 40.0)
    assert ct.plane_at(entry, 6) == (110.0, 205.0, None)     # width optional
    assert ct.plane_at(entry, 9) is None                     # plane not in view
    assert ct.plane_at(entry, 4) is ct.SKIP                  # not listed: frame not used


def test_load_positions_skips_notes(tmp_path):
    p = tmp_path / "pos.json"
    p.write_text(json.dumps({"_about": "notes", "spot01": [1, 2], "fly": {"0": [3, 4, 5]}}))
    assert ct.load_positions(p) == {"spot01": [1, 2], "fly": {"0": [3, 4, 5]}}


def _scene(seed):
    rng = np.random.default_rng(seed)
    return cv2.resize(rng.integers(40, 200, (36, 64, 3), dtype=np.uint8), (640, 360))


def test_clip_frames_prefers_full_size_frames_folder(tmp_path):
    (tmp_path / "fly_x_frames").mkdir()
    for f in (0, 3, 6):
        cv2.imwrite(str(tmp_path / "fly_x_frames" / f"{f:06d}.jpg"), _scene(f))
    got = [(f, img.shape) for f, img in ct.clip_frames([tmp_path / "missing", tmp_path], "fly_x", {3, 6})]
    assert got == [(3, (360, 640, 3)), (6, (360, 640, 3))]


def test_clip_frames_reads_only_wanted_video_frames(tmp_path):
    vw = cv2.VideoWriter(str(tmp_path / "m.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    for f in range(8):
        vw.write(_scene(f))
    vw.release()
    assert [f for f, _ in ct.clip_frames([tmp_path], "m", {2, 5})] == [2, 5]
    assert [f for f, _ in ct.clip_frames([tmp_path], "m")] == list(range(8))


def test_crops_per_frame_force_and_random(tmp_path):
    (tmp_path / "fly_x_frames").mkdir()
    for f in (0, 3, 6):
        cv2.imwrite(str(tmp_path / "fly_x_frames" / f"{f:06d}.jpg"), _scene(f))
    pos = tmp_path / "pos.json"
    pos.write_text(json.dumps({"_about": "x", "fly_x": {"0": [320, 180, 40], "3": None, "9": [1, 1, 1]}}))
    out = tmp_path / "crops"
    ct.cmd_crops(Namespace(positions=str(pos), videos=[str(tmp_path)], out=str(out), every=1, per_frame=3,
                           max_plane=100, max_not=100, random_not=3, random_y=[0.15, 0.85], tol_x=90, tol_y=50, imgsz=96, dark=True,
                           force_plane=True))
    plane = sorted(p.name for p in (out / "fly_x" / "plane").glob("*.jpg"))
    assert "fly_x_00000_f.jpg" in plane                 # forced, centred crop
    assert all(n.startswith("fly_x_00000_") for n in plane)     # frame 3: not in view; frame 6: not listed
    crop = cv2.imread(str(out / "fly_x" / "plane" / "fly_x_00000_f.jpg"))
    assert crop.shape == (96, 96, 3)
    nots = sorted(p.name for p in (out / "fly_x" / "not_plane").glob("*.jpg"))
    assert any(n.startswith("fly_x_00003_r") for n in nots)     # plane not in view: random crops anywhere
    assert not any("_00006_" in n for n in nots)


def test_crops_stops_on_a_missing_configs_file(tmp_path):
    import pytest
    with pytest.raises(SystemExit, match="no such file"):
        ct.cmd_crops(Namespace(positions=str(tmp_path / "p.json"), videos=None, out=str(tmp_path),
                               configs=["config/detector_pinkblu.json"], dark=False))
