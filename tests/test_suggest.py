import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

from suggest import track_box  # noqa: E402
from label_tool import LabelApp  # noqa: E402


def flying_away(n=40, start=(320, 300), size=80, shrink=0.96, dx=2, dy=-1.5):
    """A two-colour 'plane' moving and shrinking each frame, on a textured background."""
    rng = np.random.default_rng(0)
    bg = rng.integers(60, 120, (480, 640, 3), dtype=np.uint8)
    frames, truth = [], []
    x, y, s = *start, float(size)
    for _ in range(n):
        img = bg.copy()
        w, h = s, s * 0.4
        cv2.rectangle(img, (int(x - w), int(y - h / 2)), (int(x), int(y + h / 2)), (80, 60, 230), -1)
        cv2.rectangle(img, (int(x), int(y - h / 2)), (int(x + w), int(y + h / 2)), (200, 210, 60), -1)
        frames.append(img)
        truth.append((x - w / 2, y, w, h))      # left half = "left wing"
        x, y, s = x + dx, y + dy, s * shrink
    return frames, truth


def test_follows_a_shrinking_moving_box():
    frames, truth = flying_away()
    hit = track_box(frames.__getitem__, 0, truth[0], 20)
    assert hit is not None
    cx, cy, w, h, score = hit
    tx, ty, tw, th = truth[20]
    assert abs(cx - tx) < 3 and abs(cy - ty) < 3
    assert abs(w - tw) / tw < 0.2
    assert score > 0.8


def test_reports_lost_when_object_disappears():
    frames, truth = flying_away(n=10)
    empty = frames[0].copy()
    empty[:] = frames[0][0, 0]                   # plain frame: nothing to match
    frames += [empty] * 3
    assert track_box(frames.__getitem__, 0, truth[0], 12) is None


def test_label_tool_suggests_and_enter_accepts(tmp_path):
    frames, truth = flying_away(n=30)
    path = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    for f in frames:
        w.write(f)
    w.release()

    app = LabelApp(path, tmp_path / "labels", step=10, max_w=1600, max_h=900, mode="wings")
    cx, cy, bw, bh = truth[0]
    app.labels.set_box("wing_left", 0, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
    app.go(10)
    sugg = app.suggestions()
    assert set(sugg) == {"wing_left"}            # right wing never labelled: nothing to follow
    lab, score = sugg["wing_left"]
    assert abs(lab["cx"] - truth[10][0]) < 4 and abs(lab["cy"] - truth[10][1]) < 4

    app.cls = "wing_right"
    app.handle_key("\r")                         # Enter: accept and move on a step
    assert app.labels.labels["wing_left"][10] == lab
    assert (app.frame, app.cls) == (20, "wing_left")
    assert "wing_left" in app.suggestions()      # follows on from the accepted box

    app.handle_key("g")                          # suggestions off
    assert app.suggestions() == {}


def test_wings_if_one_wing_is_lost_neither_is_suggested(tmp_path):
    frames, truth = flying_away(n=11)
    cv2.rectangle(frames[0], (20, 20), (60, 36), (255, 0, 255), -1)   # "right wing": only in frame 0
    path = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    for f in frames:
        w.write(f)
    w.release()

    app = LabelApp(path, tmp_path / "labels", step=10, max_w=1600, max_h=900, mode="wings")
    cx, cy, bw, bh = truth[0]
    app.labels.set_box("wing_left", 0, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
    app.labels.set_box("wing_right", 0, 20, 20, 60, 36)
    app.go(10)
    assert app.suggestions() == {}       # left wing alone could be followed, but isn't offered
    app.mode = "single"                  # (outside wings mode each box stands on its own)
    app._suggest_cache = (None, {})
    app.classes = ("wing_left", "wing_right")
    assert set(app.suggestions()) == {"wing_left"}


def test_no_suggestion_when_a_moving_box_suddenly_freezes(tmp_path):
    frames, truth = flying_away(n=11)
    frames += [frames[-1]] * 10                  # 'plane' stops dead for 10 frames
    path = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    for f in frames:
        w.write(f)
    w.release()

    app = LabelApp(path, tmp_path / "labels", step=10, max_w=1600, max_h=900, mode="wings")
    for k in (0, 10):
        cx, cy, bw, bh = truth[k]
        app.labels.set_box("wing_left", k, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
    app.go(20)
    assert app.suggestions() == {}
