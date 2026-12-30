"""vision/scenery.py: the pre-flight scenery file, and the tracker loading it."""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from vision import scenery  # noqa: E402
from vision.detector import Detector, load_config  # noqa: E402
from vision.tracker import Tracker  # noqa: E402

CAM = {"awb_gains": [1.857, 2.026], "shutter_us": 4000, "lens_position": 0.067, "gain": 6.58}
CFG = "config/detector_pinkblue_evening.json"


def test_save_and_load_match(tmp_path):
    scenery.save(tmp_path, [[20, 14], [21, 14]], [], CAM, CFG, False, 6)
    cells, msg = scenery.load(tmp_path, dict(CAM, gain=11.0), CFG, False)     # gain may change (auto gain)
    assert cells == [(20, 14), (21, 14)] and "2 scenery spot" in msg


def test_not_used_after_a_new_white_balance_or_other_file(tmp_path):
    scenery.save(tmp_path, [[20, 14]], [], CAM, CFG, False, 6)
    cells, msg = scenery.load(tmp_path, dict(CAM, awb_gains=[1.628, 2.307]), CFG, False)
    assert cells is None and "awb_gains" in msg
    cells, msg = scenery.load(tmp_path, CAM, "config/detector_pinkblue_lamps.json", False)
    assert cells is None and "made for" in msg
    cells, msg = scenery.load(tmp_path, CAM, CFG, True)
    assert cells is None and "relax-tracking" in msg


def test_missing_file(tmp_path):
    cells, msg = scenery.load(tmp_path, CAM, CFG, False)
    assert cells is None and "no " in msg


def test_preloaded_cells_count_as_scenery_from_the_first_frame():
    cfg = load_config(REPO / CFG)
    cfg.setdefault("tracker", {})["static_mask_s"] = 1.0
    tr = Tracker(Detector(cfg), cfg)
    assert not tr._scenery_cell((20, 14))
    tr.preload_scenery([(20, 14)])
    assert tr._scenery_cell((20, 14)) and not tr._scenery_cell((5, 5))


def test_scan_finds_a_still_pair_and_ignores_an_empty_scene():
    cfg = load_config(REPO / CFG)
    empty = np.full((1296, 2304, 3), 120, np.uint8)
    cells, pairs = scenery.scan([empty, empty], cfg)
    assert cells == [] and pairs == []
    img = empty.copy()
    # a pink (left) and a cyan (right) bar side by side, as a wing pair, in every frame
    img[700:712, 900:960] = (180, 60, 230)      # BGR pink
    img[700:712, 975:1035] = (220, 200, 40)     # BGR cyan
    cells, pairs = scenery.scan([img, img, img], cfg)
    assert cells and all(q["frames"] == 3 for q in pairs)
    assert scenery.report(cells, pairs)[0].startswith("SCENE CHECK")


# ---- pi/fly.py: the startup scene check ----

def _fly():
    sys.path.insert(0, str(REPO / "pi"))
    import fly
    return fly


def _clip_with_a_still_pair(path, n=36, size=(2304, 1296)):
    """A clip whose every frame has the same pink (left) + cyan (right) bars: scenery."""
    import cv2
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    img = np.full((size[1], size[0], 3), 120, np.uint8)
    img[700:712, 900:960] = (180, 60, 230)
    img[700:712, 975:1035] = (220, 200, 40)
    for _ in range(n):
        w.write(img)
    w.release()


def _live(fly, static_mask=1.0):
    cfg = load_config(REPO / CFG)
    cfg.setdefault("tracker", {})["static_mask_s"] = static_mask
    return fly.LiveTracker(cfg)


def _args(tmp_path, video, **kw):
    import argparse
    a = dict(no_scene_check=False, video=str(video), release_at=1.0, recordings=str(tmp_path),
             config=str(REPO / CFG), target_px="1016,616")
    a.update(kw)
    return argparse.Namespace(**a)


def test_fly_scene_check_preloads_still_pairs_before_the_flight(tmp_path, capsys):
    fly = _fly()
    clip = tmp_path / "clip.mp4"
    _clip_with_a_still_pair(clip)
    live = _live(fly)
    note = fly.scene_check(_args(tmp_path, clip), live, None, (2304, 1296))
    out = capsys.readouterr().out
    assert "SCENE CHECK" in out and note.startswith("scene check at start")
    cells = [c for c in live.tracker.scenery if live.tracker._scenery_cell(c)]
    assert cells and all(18 <= cx <= 22 and 13 <= cy <= 15 for cx, cy in cells)
    assert not (tmp_path / scenery.FILE).exists()          # a replay doesn't write the live file


def test_fly_no_scene_check_falls_back_to_the_file(tmp_path, capsys):
    fly = _fly()
    clip = tmp_path / "clip.mp4"
    _clip_with_a_still_pair(clip)
    live = _live(fly)
    note = fly.scene_check(_args(tmp_path, clip, no_scene_check=True), live, None, (2304, 1296))
    assert "SCENE CHECK" not in capsys.readouterr().out and "no " in note
    assert not any(live.tracker._scenery_cell(c) for c in list(live.tracker.scenery))


def test_fly_scene_check_off_without_the_scenery_mask(tmp_path):
    fly = _fly()
    clip = tmp_path / "clip.mp4"
    _clip_with_a_still_pair(clip)
    assert fly.scene_check(_args(tmp_path, clip), _live(fly, static_mask=0.0), None, (2304, 1296)) is None


def test_fly_has_a_no_scene_check_flag():
    import subprocess
    out = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--no-scene-check" in out.stdout


# ---- the guard fills short gaps along a row of scenery (a rope) ----

def _tracker_on(cells, gap=None):
    from vision.tracker import KalmanCV
    cfg = load_config(REPO / CFG)
    cfg.setdefault("tracker", {})["static_mask_s"] = 1.0
    if gap is not None:
        cfg["tracker"]["static_gap_cells"] = gap
    tr = Tracker(Detector(cfg), cfg)
    tr.preload_scenery(cells)
    return tr, KalmanCV


def _running_track(tr, KalmanCV, x, y, w):
    tr.kf = KalmanCV(4)
    tr.kf.x[[0, 2, 4]] = [x, y, w]
    tr.locked_once = True
    tr.sure_w = w


def _det(x, y, w=55):
    from vision.detector import Detection
    return Detection(cx=x, cy=y, w=w, h=w / 4, area=w, fill=0.5, source="colour")


# fly_184535's startup scan (22 Nov 2026): the left rope at cells 10-14 and 18 of
# row 15, the door rope at 20-21; the track jumped from the plane at (1013, 596)
# onto the rope at (785, 717) = cell (16, 14), next to the gap cell (16, 15).
CELLS_184535 = [(1, 11), (1, 12), (1, 14), (2, 11), (8, 15), (10, 15), (11, 14), (11, 15), (11, 16), (12, 14),
                (12, 15), (13, 15), (14, 15), (18, 15), (20, 15), (20, 16), (21, 15), (38, 14)]


def test_guard_blocks_the_fly_184535_jump_onto_the_rope_gap():
    tr, K = _tracker_on(CELLS_184535)
    _running_track(tr, K, 1013, 596, 54.5)
    assert tr._scenery_jump(_det(785, 717))
    assert tr._scenery_or_gap((16, 15)) and not tr._scenery_cell((16, 15))


def test_gap_fill_off_reproduces_the_miss():
    tr, K = _tracker_on(CELLS_184535, gap=0)
    _running_track(tr, K, 1013, 596, 54.5)
    assert not tr._scenery_jump(_det(785, 717))


def test_gap_fill_needs_scenery_on_both_sides_and_a_short_gap():
    tr, _ = _tracker_on([(10, 15), (16, 15), (30, 15)])
    assert not tr._scenery_or_gap((13, 15))          # 5 cells between 10 and 16 > 4: no
    tr2, _ = _tracker_on([(10, 15), (15, 15), (30, 15)])
    assert tr2._scenery_or_gap((12, 15))             # 4 cells between: filled
    assert not tr2._scenery_or_gap((20, 15))         # 14 cells to the next one: open
    assert not tr2._scenery_or_gap((12, 14))         # other row: open
    assert not tr2._scenery_or_gap((9, 15)) or tr2._scenery_cell((9, 15))


def test_the_plane_followed_along_the_rope_is_kept():
    tr, K = _tracker_on(CELLS_184535)
    _running_track(tr, K, 790, 715, 55)              # the prediction itself is over the rope
    assert not tr._scenery_jump(_det(800, 718))
