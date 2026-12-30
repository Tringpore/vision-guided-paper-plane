import copy
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from vision.detector import DEFAULT_CONFIG, Detector, _angle_mean  # noqa: E402
from scoring import score_roll, wing_truth_from_label_csv  # noqa: E402
from labels import CLASSES_FOR_MODE  # noqa: E402
from label_tool import LabelApp  # noqa: E402

PINK = (180, 60, 255)    # BGR, hue ~163 (inside wing_left default range)
LIME = (60, 255, 120)    # BGR, hue ~53  (inside wing_right default range)


def bar(img, centre, length, thick, angle_deg, colour):
    pts = cv2.boxPoints((centre, (length, thick), angle_deg))
    cv2.fillPoly(img, [np.round(pts).astype(np.int32)], colour)


def plane_from_behind(cx, cy, roll, span=300, thick=12, dihedral=0.0,
                      left=PINK, right=LIME):
    """Two half-wings either side of (cx, cy), tilted by roll (+ = right wing down)."""
    img = np.full((600, 800, 3), 90, np.uint8)
    half = span / 2
    r = math.radians(roll)
    ux, uy = math.cos(r), math.sin(r)               # direction from left tip to right tip
    lc = (cx - ux * half / 2, cy - uy * half / 2)   # middle of each half-wing
    rc = (cx + ux * half / 2, cy + uy * half / 2)
    # Dihedral lifts each wing tip: the left wing tilts one way, the right the other.
    bar(img, lc, half - 4, thick, roll + dihedral, left)
    bar(img, rc, half - 4, thick, roll - dihedral, right)
    return img


def wings_config(scale=1.0):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["plane_mode"] = "wings"
    cfg["process_scale"] = scale
    cfg["motion"]["enabled"] = False
    return cfg


@pytest.mark.parametrize("scale", [1.0, 0.5])
@pytest.mark.parametrize("roll", [0.0, 20.0, -15.0])
def test_pair_gives_centre_roll_and_separation(scale, roll):
    det = Detector(wings_config(scale))
    res = det.detect(plane_from_behind(400, 300, roll), find_target=False)
    assert len(res.wing_pairs) == 1
    p = res.wing_pairs[0]
    assert abs(p.cx - 400) < 1.5 and abs(p.cy - 300) < 1.5
    assert abs(p.roll - roll) < 1.0
    assert abs(p.blob_roll - roll) < 2.0
    assert abs(p.sep - 150) < 3              # half-wing centres are half a span apart
    # The pair also shows up as an ordinary plane candidate at its midpoint.
    assert res.plane_colour[0].source == "wings"
    assert (res.plane_colour[0].cx, res.plane_colour[0].cy) == (p.cx, p.cy)


def test_blob_tilt_cancels_dihedral():
    det = Detector(wings_config())
    p = det.detect(plane_from_behind(400, 300, 10, dihedral=8), find_target=False).wing_pairs[0]
    assert abs(p.blob_roll - 10) < 2.0


def test_upside_down_plane_is_not_paired():
    det = Detector(wings_config())
    res = det.detect(plane_from_behind(400, 300, 0, left=LIME, right=PINK), find_target=False)
    assert len(res.wing_left) == 1 and len(res.wing_right) == 1
    assert res.wing_pairs == []


def test_pairs_past_vertical_only_when_max_roll_is_over_90():
    from vision.detector import Detection, pair_wings
    L = Detection(400, 330, 20, 20, 300, 0.8, "colour", 0, 25)    # left wing below and a bit right
    R = Detection(396, 300, 20, 20, 300, 0.8, "colour", 0, 25)    # of the right one: roll ~ -98
    rules = dict(DEFAULT_CONFIG["wings"])
    assert pair_wings([L], [R], rules) == []                     # the colour files' rules: no
    rules["max_roll_deg"] = 120                                  # the tracker's banked look: yes
    (p,) = pair_wings([L], [R], rules)
    assert abs(p.roll - math.degrees(math.atan2(-30, -4))) < 1e-6 and p.roll < -90


def test_pairing_rules_reject_mismatched_blobs():
    det = Detector(wings_config())
    img = np.full((600, 800, 3), 90, np.uint8)
    bar(img, (200, 300), 140, 12, 0, PINK)
    bar(img, (300, 300), 10, 10, 0, LIME)       # far too small to be the other wing
    bar(img, (780, 300), 30, 12, 0, LIME)       # similar-ish size but far too far away
    assert det.detect(img, find_target=False).wing_pairs == []


def test_single_mode_ignores_wing_colours():
    cfg = wings_config()
    cfg["plane_mode"] = "single"
    res = Detector(cfg).detect(plane_from_behind(400, 300, 0), find_target=False)
    assert res.plane_colour == [] and res.wing_pairs == []


def test_angle_mean_wraps_at_90():
    assert abs(abs(_angle_mean(89, -89)) - 90) < 1e-9
    assert _angle_mean(10, 20) == pytest.approx(15)


def test_wing_truth_and_roll_scoring():
    def row(f, l, r):
        out = {"frame": str(f)}
        for cls, v in (("wing_left", l), ("wing_right", r)):
            if v == "hidden":
                out.update({f"{cls}_{k}": "" for k in ("cx", "cy", "w", "h")}, **{f"{cls}_src": "hidden"})
            else:
                out.update({f"{cls}_cx": str(v[0]), f"{cls}_cy": str(v[1]),
                            f"{cls}_w": "40", f"{cls}_h": "10", f"{cls}_src": "key"})
        return out

    rows = [row(0, (100, 100), (200, 100)), row(1, (100, 100), (200, 200)), row(2, "hidden", (5, 5))]
    truth = wing_truth_from_label_csv(rows)
    assert truth[0]["cx"] == 150 and truth[0]["roll"] == 0
    assert truth[1]["roll"] == pytest.approx(45)
    assert truth[0]["w"] == pytest.approx(140)    # box around both wings
    assert truth[2] == "hidden"

    poses = {0: (150, 100, 2.0), 1: (150, 150, 40.0), 2: (1, 1, 0.0)}
    s = score_roll(poses, truth)
    assert s["frames"] == 2
    assert s["mean_err"] == pytest.approx(3.5) and s["max_err"] == pytest.approx(5)


def test_label_tool_wings_flow(tmp_path):
    path = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for _ in range(30):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()

    app = LabelApp(path, tmp_path / "labels", step=5, max_w=1600, max_h=900, mode="wings")
    assert app.classes == CLASSES_FOR_MODE["wings"] and app.cls == "wing_left"
    app.auto_advance = True
    app.labels.set_point(app.cls, app.frame, 10, 20); app.edited("")
    assert (app.cls, app.frame) == ("wing_right", 0)       # same frame, other wing
    app.labels.set_point(app.cls, app.frame, 50, 40); app.edited("")
    assert (app.cls, app.frame) == ("wing_left", 5)        # then the next frame
    app.go(0)
    _, _, roll = app.roll_here()
    assert roll == pytest.approx(math.degrees(math.atan2(20, 40)))
    app.labels.delete("wing_left", 0); app.edited("", advance=False)
    assert app.frame == 0
