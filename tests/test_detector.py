import copy
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from vision.detector import (DEFAULT_CONFIG, Detector, colour_mask, load_config,  # noqa: E402
                             save_config)
from scoring import score, truth_from_label_csv  # noqa: E402

ORANGE = (0, 140, 255)   # BGR, hue ~16
BLUE = (255, 120, 0)     # BGR, hue ~112


def scene(plane_xy=None, plane_size=(40, 16), ball=True):
    img = np.full((480, 640, 3), 90, np.uint8)
    if ball:
        cv2.circle(img, (500, 200), 30, BLUE, -1)
    if plane_xy:
        x, y = plane_xy
        w, h = plane_size
        cv2.rectangle(img, (x - w // 2, y - h // 2), (x + w // 2 - 1, y + h // 2 - 1), ORANGE, -1)
    return img


def config(**overrides):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.update(overrides)
    return cfg


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_colour_finds_plane_and_target(scale):
    det = Detector(config(process_scale=scale))
    res = det.detect(scene((200, 300)))
    assert len(res.plane_colour) == 1
    p = res.plane_colour[0]
    assert abs(p.cx - 200) < 1.5 and abs(p.cy - 300) < 1.5
    assert abs(p.w - 40) <= 2 and abs(p.h - 16) <= 2
    t = res.target
    assert t is not None and abs(t.cx - 500) < 1.5 and abs(t.cy - 200) < 1.5


def test_roi_limits_search_and_keeps_full_frame_coordinates():
    det = Detector(config(process_scale=0.5))
    img = scene((200, 300))
    cv2.rectangle(img, (40, 40), (70, 60), ORANGE, -1)     # a second orange thing
    assert len(det.detect(img).plane_colour) == 2
    res = det.detect(img, roi=(150, 250, 260, 350))
    assert len(res.plane_colour) == 1
    assert abs(res.plane_colour[0].cx - 200) < 1.5 and abs(res.plane_colour[0].cy - 300) < 1.5


def test_size_filter_rejects_small_and_long_blobs():
    cfg = config(process_scale=1.0)
    cfg["plane"]["blob"].update(min_area=100, max_aspect=4.0)
    det = Detector(cfg)
    img = scene(ball=False)
    cv2.rectangle(img, (10, 10), (14, 14), ORANGE, -1)       # 25 px: too small
    cv2.rectangle(img, (100, 100), (299, 109), ORANGE, -1)   # 20:1, too long
    cv2.rectangle(img, (400, 400), (419, 419), ORANGE, -1)   # ok
    res = det.detect(img)
    assert [(round(d.cx), round(d.cy)) for d in res.plane_colour] == [(410, 410)]


def test_hue_range_wraps_for_red():
    hsv = np.array([[[2, 200, 200], [175, 200, 200], [90, 200, 200]]], np.uint8)
    c = {"h_lo": 170, "h_hi": 10, "s_lo": 100, "s_hi": 255, "v_lo": 100, "v_hi": 255}
    assert colour_mask(hsv, c).tolist() == [[255, 255, 0]]


def test_motion_finds_moving_plane_after_learning_background():
    cfg = config(process_scale=0.5)
    cfg["plane"]["colour"].update(h_lo=60, h_hi=61)   # colour cue off, so only motion can find it
    det = Detector(cfg)
    for _ in range(30):
        det.learn_background(scene())
    res = det.detect(scene((300, 240)))
    assert res.plane_colour == []
    assert len(res.plane_motion) >= 1
    m = res.plane_motion[0]
    assert abs(m.cx - 300) < 3 and abs(m.cy - 240) < 3


@pytest.mark.parametrize("roi", [None, (220, 160, 380, 320)])
def test_motion_can_use_its_own_smaller_scale(roi):
    cfg = config(process_scale=0.5)
    cfg["motion"]["scale"] = 0.25
    cfg["plane"]["colour"].update(h_lo=60, h_hi=61)   # colour off: motion only
    det = Detector(cfg)
    assert det.motion_scale() == 0.25
    for _ in range(30):
        det.learn_background(scene())
    m = det.detect(scene((300, 240)), roi=roi).plane_motion
    assert len(m) >= 1
    assert abs(m[0].cx - 300) < 4 and abs(m[0].cy - 240) < 4


def test_paused_frame_does_not_become_background():
    det = Detector(config(process_scale=0.5))
    for _ in range(30):
        det.learn_background(scene())
    img = scene((300, 240))
    for _ in range(50):
        res = det.detect(img, learn=False)
    assert len(res.plane_motion) >= 1


def test_config_roundtrip_keeps_new_defaults(tmp_path):
    path = tmp_path / "det.json"
    save_config({"plane": {"colour": {"h_lo": 1}}}, path)   # an old, partial file
    cfg = load_config(path)
    assert cfg["plane"]["colour"]["h_lo"] == 1
    assert cfg["plane"]["colour"]["h_hi"] == DEFAULT_CONFIG["plane"]["colour"]["h_hi"]
    assert "motion" in cfg


def test_score_hits_misses_and_buckets():
    truth = {
        0: {"cx": 100, "cy": 100, "w": 60, "h": 20},   # gate 30
        1: {"cx": 100, "cy": 100, "w": 15, "h": 6},    # gate 10
        2: {"cx": 100, "cy": 100},                     # gate 10
        3: "hidden",
    }
    dets = {0: (125, 100), 1: (120, 100), 2: None, 3: (5, 5), 4: (1, 1)}
    s = score(dets, truth)
    assert s["frames"] == 3
    assert s["hit_rate"] == pytest.approx(1 / 3)
    assert s["wrong_place"] == 1
    assert s["on_hidden"] == 1
    assert s["mean_err"] == pytest.approx(25)
    assert s["by_size"] == {">=40 px": [1, 1], "10-20 px": [0, 1], "no size": [0, 1]}


def test_score_candidate_lists_use_nearest():
    truth = {0: {"cx": 100, "cy": 100}, 1: {"cx": 100, "cy": 100}, 2: "hidden"}
    dets = {0: [(500, 500), (103, 104)], 1: [], 2: []}
    s = score(dets, truth)
    assert s["hit_rate"] == 0.5
    assert s["mean_err"] == pytest.approx(5)
    assert s["on_hidden"] == 0


def test_truth_from_label_csv():
    rows = [
        {"frame": "0", "plane_cx": "1", "plane_cy": "2", "plane_w": "3", "plane_h": "4", "plane_src": "key"},
        {"frame": "1", "plane_cx": "5", "plane_cy": "6", "plane_w": "", "plane_h": "", "plane_src": "interp"},
        {"frame": "2", "plane_cx": "", "plane_cy": "", "plane_w": "", "plane_h": "", "plane_src": "hidden"},
        {"frame": "3", "plane_cx": "", "plane_cy": "", "plane_w": "", "plane_h": "", "plane_src": ""},
    ]
    assert truth_from_label_csv(rows) == {
        0: {"cx": 1.0, "cy": 2.0, "w": 3.0, "h": 4.0},
        1: {"cx": 5.0, "cy": 6.0},
        2: "hidden",
    }
