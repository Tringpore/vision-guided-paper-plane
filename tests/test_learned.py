"""The optional learned-detector hook in the tracker (off by default).

Uses a fake detector, so ultralytics isn't needed. The YOLO model itself is
scored by tools/yolo_eval.py, not here.
"""

import math
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from test_tracker import DT, background, config, draw_plane  # noqa: E402
from vision.detector import Detection, Detector  # noqa: E402
from vision.tracker import TRACKER_DEFAULTS, Tracker  # noqa: E402


class FakeLearned:
    """Returns given boxes (full-frame px) that fall inside the search window."""

    def __init__(self, frames, boxes_per_frame):
        self.boxes = {id(f): b for f, b in zip(frames, boxes_per_frame)}
        self.rois = []

    def detect(self, frame, roi=None):
        self.rois.append(roi)
        out = []
        for cx, cy in self.boxes[id(frame)]:
            if roi is None or (roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]):
                out.append(Detection(cx, cy, 20, 8, 160, 1.0, "learned"))
        return out


def scene(n=45):
    """Plane flies right; colour fades at frame 15; a 'shadow' blob moves below it."""
    frames, truth = [], []
    for i in range(n):
        img = background()
        x, y = 200 + 5 * i, 240
        draw_plane(img, x, y, coloured=i < 15, span=40, thick=8)
        sy = 252 + 2 * max(0, i - 15)            # shadow: starts merged, then slides down
        cv2.rectangle(img, (x - 16, sy), (x + 16, sy + 8), (55, 55, 55), -1)
        frames.append(img)
        truth.append((x, y))
    return frames, truth


def run(frames, learned=None):
    tr = Tracker(Detector(config()), learned=learned)
    return [tr.step(f, i * DT) for i, f in enumerate(frames)]


def test_off_by_default_and_identical_without_it():
    assert TRACKER_DEFAULTS["learned_weights"] is None
    frames, _ = scene(30)
    assert Tracker(Detector(config())).learned is None
    a = run(frames)
    b = run(frames, learned=FakeLearned(frames, [[]] * len(frames)))     # on, but never finds anything
    assert [(s.status, s.cue, s.x, s.y) for s in a] == [(s.status, s.cue, s.x, s.y) for s in b]


def test_learned_boxes_beat_motion_but_not_colour():
    frames, truth = scene()
    fake = FakeLearned(frames, [[t] for t in truth])
    states = run(frames, learned=fake)
    assert all(r is not None for r in fake.rois)                 # only asked about the search window
    early = [s.cue for s in states[5:15]]
    assert set(early) == {"colour"}                              # colour still wins while it's there
    late = list(zip(states, truth))[20:]
    assert all(s.cue == "learned" for s, _ in late)
    assert all(math.dist((s.x, s.y), t) < 3 for s, t in late)


def test_learned_box_outside_the_gate_is_ignored():
    frames, truth = scene(30)
    far = [[(x + 150, y + 150)] for x, y in truth]               # a confident false box, far away
    a = run(frames)
    b = run(frames, learned=FakeLearned(frames, far))
    assert [(s.cue, s.x) for s in a] == [(s.cue, s.x) for s in b]


def run_cfg(frames, learned, **tracker):
    cfg = config()
    cfg.setdefault("tracker", {}).update(tracker)
    tr = Tracker(Detector(cfg), learned=learned)
    return tr, [tr.step(f, i * DT) for i, f in enumerate(frames)]


def test_learned_only_runs_when_colour_does_not_fit():
    frames, truth = scene()
    fake = FakeLearned(frames, [[t] for t in truth])
    tr, states = run_cfg(frames, fake)
    colour_frames = sum(s.cue == "colour" for s in states if s.status != "searching")
    assert tr.learned_calls == len(fake.rois) > 0
    assert tr.learned_calls <= tr.track_frames - colour_frames + 1   # skipped while colour fits
    assert all(s.cue == "colour" for s in states[5:15])               # and colour still wins there


def test_learned_every_n_frames_runs_less_and_keeps_the_track():
    frames, truth = scene()
    every1 = FakeLearned(frames, [[t] for t in truth])
    every3 = FakeLearned(frames, [[t] for t in truth])
    tr1, s1 = run_cfg(frames, every1)
    tr3, s3 = run_cfg(frames, every3, learned_every=3)
    assert 0 < tr3.learned_calls <= tr1.learned_calls / 3 + 1
    late = list(zip(s3, truth))[20:]
    assert all(s.status != "searching" for s, _ in late)
    assert sum(s.cue == "learned" for s, _ in late) >= len(late) // 3 - 1
    err = [math.dist((s.x, s.y), t) for s, t in late]
    assert max(err) < 12                 # motion drifts toward the shadow between YOLO frames...
    assert max(err[-5:]) < 3             # ...and YOLO keeps pulling it back


def test_background_answers_one_or_two_frames_late_still_hold_the_plane():
    frames, truth = scene()
    for lag in (1, 2):
        fake = FakeLearned(frames, [[t] for t in truth])
        tr, states = run_cfg(frames, fake, learned_async=True, learned_sim_lag=lag)
        assert tr.learned_calls > 0
        assert all(abs(a * 30 - lag) < 1e-6 for a in tr.learned_ages)   # answers come lag frames late
        late = list(zip(states, truth))[20:]
        assert any(s.cue == "learned" for s, _ in late)
        err = [math.dist((s.x, s.y), t) for s, t in late]
        assert max(err) < 12 and max(err[-5:]) < 3


def test_background_mode_is_off_by_default_and_the_thread_runs():
    import time
    assert TRACKER_DEFAULTS["learned_async"] is False
    frames, truth = scene(40)

    class SlowCentre:                          # answers with the centre of whatever it's given
        def detect(self, img, roi=None):
            time.sleep(0.005)
            h, w = img.shape[:2]
            return [Detection(w / 2, h / 2, 20, 8, 160, 1.0, "learned")]

    cfg = config()
    cfg.setdefault("tracker", {}).update(learned_async=True)
    tr = Tracker(Detector(cfg), learned=SlowCentre())
    for i, f in enumerate(frames):
        tr.step(f, i * DT)
        time.sleep(0.02)                       # give the worker time, like a 30 fps camera
    tr.async_learned.close()
    assert tr.learned_calls > 0 and len(tr.learned_ages) > 0
    assert all(a > 0 for a in tr.learned_ages)


def vanish_scene(n=50, gone=(15, 35)):
    """Coloured plane flies right, vanishes for 20 frames (longer than max_coast,
    so the track is dropped), then comes back without colour."""
    frames, truth = [], []
    for i in range(n):
        img = background()
        x, y = 200 + 5 * i, 240
        visible = not gone[0] <= i < gone[1]
        if visible:
            draw_plane(img, x, y, coloured=i < gone[0], span=40, thick=8)
        frames.append(img)
        truth.append((x, y) if visible else None)
    return frames, truth


def test_reacquire_is_off_by_default():
    assert TRACKER_DEFAULTS["reacquire_s"] == 0
    frames, truth = vanish_scene()
    fake = FakeLearned(frames, [[t] if t else [] for t in truth])
    _, states = run_cfg(frames, fake)
    assert any(s.status == "searching" for s in states[15:35])   # the track was dropped
    assert all(s.status == "searching" for s in states[35:])     # and colour alone can't restart it


def test_reacquire_finds_the_lost_plane_again():
    frames, truth = vanish_scene()
    for extra in ({}, {"learned_async": True, "learned_sim_lag": 1}):
        fake = FakeLearned(frames, [[t] if t else [] for t in truth])
        _, states = run_cfg(frames, fake, reacquire_s=1.0, **extra)
        back = next(i for i, s in enumerate(states) if i >= 35 and s.status != "searching")
        assert back <= 35 + 3                                    # two boxes in a row (+1 if late)
        assert states[back].cue == "learned"
        late = list(zip(states, truth))[back:]
        assert all(s.status != "searching" for s, _ in late)
        assert all(math.dist((s.x, s.y), t) < 4 for s, t in late)


def test_reacquire_ignores_boxes_far_from_where_the_plane_should_be():
    frames, truth = vanish_scene()
    far = [[(60, 60)] if i >= 35 else [] for i in range(len(frames))]    # a false box elsewhere
    fake = FakeLearned(frames, far)
    _, states = run_cfg(frames, fake, reacquire_s=1.0)
    assert all(s.status == "searching" for s in states[35:])


def test_reacquire_gives_up_after_reacquire_s():
    frames, truth = vanish_scene()
    fake = FakeLearned(frames, [[t] if t else [] for t in truth])
    _, states = run_cfg(frames, fake, reacquire_s=0.3)          # plane is back only 0.7 s after the last fix
    assert all(s.status == "searching" for s in states[35:])


def shadow_scene(n=60, gone=15):
    """Coloured plane flies right; at frame `gone` it vanishes and only a
    plane-sized dark 'shadow' blob carries on below where it was (motion follows it)."""
    frames, truth = [], []
    for i in range(n):
        img = background()
        x, y = 200 + 5 * i, 240
        if i < gone:
            draw_plane(img, x, y, coloured=True, span=40, thick=8)
        sy = 252 + 2 * max(0, i - gone)
        cv2.rectangle(img, (x - 16, sy), (x + 16, sy + 8), (55, 55, 55), -1)
        frames.append(img)
        truth.append((x, y) if i < gone else None)
    return frames, truth


def test_veto_is_off_by_default_and_motion_keeps_following_the_shadow():
    assert TRACKER_DEFAULTS["learned_veto_frames"] == 0
    frames, _ = shadow_scene()
    fake = FakeLearned(frames, [[]] * len(frames))          # YOLO sees no plane
    _, states = run_cfg(frames, fake)
    assert sum(s.cue == "motion" for s in states[20:]) > 20    # tracking the shadow


def test_veto_drops_a_track_yolo_keeps_disagreeing_with():
    frames, _ = shadow_scene()
    for extra in ({}, {"learned_async": True, "learned_sim_lag": 1}):
        fake = FakeLearned(frames, [[]] * len(frames))
        _, states = run_cfg(frames, fake, learned_veto_frames=5, **extra)
        first_motion = next(i for i, s in enumerate(states) if s.cue == "motion")
        dropped = next(i for i, s in enumerate(states) if i > first_motion and s.status == "searching")
        assert dropped <= first_motion + 5 + 2
        assert all(s.cue != "motion" for s in states[dropped:])


def test_veto_leaves_a_track_yolo_agrees_with():
    frames, truth = scene()                                    # YOLO sees the plane all along
    fake = FakeLearned(frames, [[t] for t in truth])
    a = run_cfg(frames, FakeLearned(frames, [[t] for t in truth]))[1]
    b = run_cfg(frames, fake, learned_veto_frames=3)[1]
    assert [(s.status, s.x) for s in a] == [(s.status, s.x) for s in b]


def test_veto_leaves_planes_narrower_than_learned_veto_min_width_alone():
    frames, _ = shadow_scene()                                 # plane ~40 px wide
    fake = FakeLearned(frames, [[]] * len(frames))
    _, states = run_cfg(frames, fake, learned_veto_frames=5, learned_veto_min_width=100)
    assert sum(s.cue == "motion" for s in states[20:]) > 20    # too small to judge: not dropped



def test_veto_min_width_uses_the_newest_measured_width():
    # Colour sees the plane ~40 px wide until frame 15, then the learned boxes
    # (20 px) hold it until frame 25, then only motion. The filter's width stays
    # at colour's 40 px; the veto must judge by the newer 20 px.
    frames, truth = scene()
    boxes = [[t] if 15 <= i < 25 else [] for i, t in enumerate(truth)]
    _, small = run_cfg(frames, FakeLearned(frames, boxes), learned_veto_frames=5, learned_veto_min_width=30)
    _, big = run_cfg(frames, FakeLearned(frames, boxes), learned_veto_frames=5, learned_veto_min_width=10)
    assert all(s.status != "searching" for s in small[3:])     # 20 px < 30: not dropped
    assert any(s.status == "searching" for s in big[3:])       # 20 px >= 10: dropped
