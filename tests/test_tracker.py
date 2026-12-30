import copy
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from vision.detector import DEFAULT_CONFIG, Detector  # noqa: E402
from vision.tracker import COASTING, SEARCHING, TRACKING, KalmanCV, Tracker  # noqa: E402

PINK, LIME, GREY = (180, 60, 255), (60, 255, 120), (40, 40, 40)
DT = 1 / 30


def background():
    rng = np.random.default_rng(1)
    return rng.integers(80, 110, (480, 800, 3), dtype=np.uint8)


def draw_plane(img, cx, cy, coloured=True, span=120, thick=14):
    half = span // 2
    cv2.rectangle(img, (int(cx - half), int(cy - thick / 2)), (int(cx) - 2, int(cy + thick / 2)),
                  PINK if coloured else GREY, -1)
    cv2.rectangle(img, (int(cx) + 2, int(cy - thick / 2)), (int(cx + half), int(cy + thick / 2)),
                  LIME if coloured else GREY, -1)


def config():
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.update(plane_mode="wings", process_scale=1.0)
    return cfg


def run(frames):
    tr = Tracker(Detector(config()))
    return [tr.step(f, i * DT) for i, f in enumerate(frames)]


def test_kalman_estimates_constant_velocity():
    kf = KalmanCV(1)
    rng = np.random.default_rng(0)
    for i in range(60):
        kf.predict(DT, [50.0])
        kf.update([0], [100 + 120 * i * DT + rng.normal(0, 1)], [1.0])
    assert kf.x[1] == pytest.approx(120, abs=10)       # px/s
    assert kf.x[0] == pytest.approx(100 + 120 * 59 * DT, abs=2)


def test_tracks_a_moving_plane_and_ignores_a_decoy_far_away():
    frames, truth = [], []
    for i in range(40):
        img = background()
        x, y = 200 + 4 * i, 240 - 1 * i
        draw_plane(img, x, y)
        if i >= 10:
            draw_plane(img, 650, 400, span=160)          # a bigger "plane" elsewhere appears
        frames.append(img)
        truth.append((x, y))
    states = run(frames)
    assert states[0].status == SEARCHING                  # needs a few steady frames first
    for s, (x, y) in list(zip(states, truth))[5:]:
        assert s.status == TRACKING
        assert math.dist((s.x, s.y), (x, y)) < 4
    assert states[-1].vx == pytest.approx(4 / DT, rel=0.15)
    assert abs(states[-1].roll) < 3


def test_follows_by_motion_when_colour_fades_and_ignores_a_tall_mover():
    frames, truth = [], []
    for i in range(45):
        img = background()
        x, y = 200 + 5 * i, 240
        draw_plane(img, x, y, coloured=i < 15, span=40, thick=8)   # colour gone after frame 15
        # A tall moving "person" walking the other way, passing just below the plane.
        px = 420 - 3 * i
        cv2.rectangle(img, (px - 7, 256), (px + 7, 326), (150, 150, 150), -1)
        frames.append(img)
        truth.append((x, y))
    states = run(frames)
    late = list(zip(states, truth))[20:]
    assert all(s.status != SEARCHING for s, _ in late)
    assert sum(s.cue == "motion" for s, _ in late) > len(late) / 2
    for i, (s, (x, y)) in enumerate(late):
        assert abs(s.y - y) < 4                  # never pulled down towards the person (y ~291)
        # The instant grey-out at frame 15 leaves a brief motion "ghost" (a
        # synthetic artefact), so position is checked once that has cleared.
        if i >= 8:
            assert math.dist((s.x, s.y), (x, y)) < 8, (s, x, y)
    assert math.dist((late[-1][0].x, late[-1][0].y), late[-1][1]) < 2


def test_viewer_writes_an_annotated_video(tmp_path):
    import subprocess
    src = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 30, (800, 480))
    for i in range(20):
        img = background()
        draw_plane(img, 200 + 4 * i, 240)
        w.write(img)
    w.release()
    cfg = tmp_path / "det.json"
    cfg.write_text('{"plane_mode": "wings", "process_scale": 1.0}')
    run = subprocess.run([sys.executable, str(REPO / "tools" / "view_tracker.py"), str(src),
                          "--no-show", "--config", str(cfg), "--out", str(tmp_path)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    cap = cv2.VideoCapture(str(tmp_path / "clip_tracked.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (400, 240)


def test_live_loop_calls_back_every_frame_and_logs(tmp_path):
    sys.path.insert(0, str(REPO / "pi"))
    from live_track import LiveTracker, VideoSource
    src = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 30, (800, 480))
    for i in range(25):
        img = background()
        draw_plane(img, 200 + 4 * i, 240)
        w.write(img)
    w.release()

    seen = []
    summary = LiveTracker(config()).run(VideoSource(src), on_state=lambda s, info: seen.append((s, info)),
                                        log_path=tmp_path / "log.csv", quiet=True)
    assert summary["frames"] == len(seen) == 25
    assert seen[-1][0].status == TRACKING
    assert abs(seen[-1][0].x - (200 + 4 * 24)) < 3
    assert [i["frame"] for _, i in seen] == list(range(25))
    assert summary["latency_ms_mean"] is None              # no camera clock for a video
    rows = list(__import__("csv").DictReader(open(tmp_path / "log.csv")))
    assert len(rows) == 25 and rows[-1]["status"] == "tracking"


def test_coasts_then_gives_up_when_the_plane_disappears():
    frames = []
    for i in range(50):
        img = background()
        if i < 20:
            draw_plane(img, 200 + 3 * i, 240)
        frames.append(img)
    states = run(frames)
    assert states[19].status == TRACKING
    assert states[21].status == COASTING
    assert states[21].misses >= 1
    assert states[-1].status == SEARCHING


def test_video_source_scales_frames_only_when_asked(tmp_path):
    sys.path.insert(0, str(REPO / "pi"))
    from live_track import VideoSource
    src = tmp_path / "half.avi"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 30, (400, 240))
    for _ in range(3):
        w.write(background()[:240, :400])
    w.release()
    assert [f.shape[:2] for f, _, _ in VideoSource(src)] == [(240, 400)] * 3
    assert [f.shape[:2] for f, _, _ in VideoSource(src, size=(800, 480))] == [(480, 800)] * 3


def test_plane_flying_out_of_the_picture_does_not_crash():
    # Fast plane leaving on the right: the predicted search window ends up
    # entirely off the picture. The tracker must coast and drop, not crash.
    frames = []
    for i in range(60):
        img = background()
        x = 400 + 15 * i
        if x < 790:
            draw_plane(img, x, 240)
        frames.append(img)
    tr = Tracker(Detector(config()))
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert any(s.status == TRACKING for s in states[:5])
    assert states[-1].status == SEARCHING
    det = Detector(config())
    res = det.detect(frames[0], roi=(900, 100, 1000, 200))     # fully off an 800 px frame
    assert res.plane_colour == [] and res.plane_motion == []


# ---- plane checker, scenery mask and shrunk search (all off by default) ----

def _with(**tracker):
    cfg = config()
    cfg["tracker"] = dict(cfg.get("tracker", {}), **tracker)
    return cfg


class _FakeChecker:
    def __init__(self, score):
        self.score, self.calls = score, 0

    def prob(self, frame, cx, cy, w):
        self.calls += 1
        return self.score


def _moving_plane(n=30):
    frames = []
    for i in range(n):
        img = background()
        draw_plane(img, 200 + 4 * i, 240)
        frames.append(img)
    return frames


@pytest.mark.parametrize("score, tracked", [(0.9, True), (0.1, False)])
def test_plane_checker_keeps_or_rejects_colour_pairs(score, tracked, monkeypatch):
    import vision.verifier
    monkeypatch.setattr(vision.verifier, "PlaneVerifier", lambda weights, imgsz: _FakeChecker(score))
    cfg = _with(verify_weights="fake.hef", verify_threshold=0.5)
    tr = Tracker(Detector(cfg), cfg)
    assert isinstance(tr.verifier, _FakeChecker)          # loaded at start, not mid-flight
    states = [tr.step(f, i * DT) for i, f in enumerate(_moving_plane())]
    assert (states[-1].status == TRACKING) is tracked
    assert tr.verifier.calls > 0


def test_scenery_mask_ignores_a_colour_pair_that_never_moves():
    frames = []
    for i in range(120):
        img = background()
        draw_plane(img, 650, 400)                         # a poster in the plane's colours
        if i >= 70:
            draw_plane(img, 150 + 4 * (i - 70), 150)      # the real plane is thrown in
        frames.append(img)
    cfg = _with(static_mask_s=1.0)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert not [s for s in states if s.status == TRACKING and math.dist((s.x, s.y), (650, 400)) < 30]
    assert states[-1].status == TRACKING
    assert math.dist((states[-1].x, states[-1].y), (150 + 4 * 49, 150)) < 6
    # without the mask (and without the hover rule, which drops it after 0.6 s) the poster is followed
    cfg = _with(hover=False)
    tr = Tracker(Detector(cfg), cfg)
    plain = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert any(s.status == TRACKING and math.dist((s.x, s.y), (650, 400)) < 30 for s in plain[60:])


def test_scenery_mask_never_drops_a_plane_it_is_tracking():
    # a plane flying straight away from the camera hardly moves in the picture
    frames = []
    for i in range(150):
        img = background()
        if i >= 40:
            draw_plane(img, 400 + (2 if i < 45 else 0), 240)
        frames.append(img)
    cfg = _with(static_mask_s=1.0, hover=False)     # (same size all along: the hover rule's case, below)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert all(s.status == TRACKING for s in states[50:])


def test_hover_rule_drops_a_still_look_alike_and_keeps_skipping_it():
    """Planes never hover: a pair that stays put in the picture at the same size is
    dropped after hover_s and not picked up again (the rope by the glass door)."""
    frames = [background() for _ in range(90)]
    for img in frames:
        draw_plane(img, 400, 240)
    cfg = _with(static_mask_s=0.0)          # the scenery mask off: only the hover rule
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert len(tr.hover_events) == 1
    t, x, y, secs = tr.hover_events[0]
    assert abs(x - 400) < 5 and abs(y - 240) < 5 and 0.5 <= secs <= 0.8
    k = int(t / DT)
    assert states[k].status == SEARCHING and "hovering" in states[k].note
    assert all(s.status == SEARCHING for s in states[k:])        # the spot is skipped from then on


def test_hover_rule_keeps_a_plane_flying_away():
    """A plane flying straight away hardly moves in the picture, but it shrinks: kept."""
    frames = []
    for i in range(90):
        img = background()
        draw_plane(img, 400 + (i % 3), 240, span=int(220 * 0.975 ** i))    # halves in ~0.9 s (fly_164459: 55 -> 28 px in 0.5 s)
        frames.append(img)
    cfg = _with(static_mask_s=0.0)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert tr.hover_events == [] and all(s.status == TRACKING for s in states[10:80])


def test_hover_rule_keeps_a_slow_plane():
    """A far plane crossing slowly (4 px a frame, 120 px a second) is kept."""
    frames = []
    for i in range(90):
        img = background()
        draw_plane(img, 200 + 4 * i, 240, span=60, thick=8)
        frames.append(img)
    cfg = _with(static_mask_s=0.0)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert tr.hover_events == [] and all(s.status == TRACKING for s in states[10:])


def test_no_hover_flag_turns_the_rule_off():
    frames = [background() for _ in range(60)]
    for img in frames:
        draw_plane(img, 400, 240)
    cfg = _with(static_mask_s=0.0, hover=False)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert tr.hover_events == [] and states[-1].status == TRACKING


def _rope_flight(plane_ends=None, path_y=300, decoy=(650, 400), n=110, start=50):
    """A small decoy pair in the plane's colours stays put all along (the rope behind
    the glass door, fly_170303); a small plane is thrown in at frame `start`,
    flies right along path_y at 10 px a frame and vanishes at x = plane_ends."""
    frames, truth = [], []
    for i in range(n):
        img = background()
        draw_plane(img, *decoy, span=40, thick=8)
        x = 150 + 10 * (i - start)
        if i >= start and (plane_ends is None or x < plane_ends):
            draw_plane(img, x, path_y, span=40, thick=8)
            truth.append((i, x))
        frames.append(img)
    return frames, truth


def test_scenery_guard_stops_a_jump_onto_scenery_after_the_plane_is_lost():
    frames, _ = _rope_flight(plane_ends=560)

    def follows_decoy(**extra):
        cfg = _with(static_mask_s=1.0, **extra)
        tr = Tracker(Detector(cfg), cfg)
        states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
        assert any(s.status == TRACKING for s in states[55:85])            # the plane was followed
        return any(s.status == TRACKING and math.dist((s.x, s.y), (650, 400)) < 25 for s in states[85:])

    assert follows_decoy(static_guard=False)         # without the guard: jumps to the decoy
    assert not follows_decoy()                       # with it: never


def test_scenery_guard_keeps_a_plane_passing_in_front_of_scenery():
    frames, truth = _rope_flight(path_y=400, decoy=(650, 400))     # the plane flies right over the decoy
    cfg = _with(static_mask_s=1.0)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    i, x = truth[-1]
    assert states[i].status == TRACKING
    assert math.dist((states[i].x, states[i].y), (x, 400)) < 8          # past the decoy, still on the plane
    assert tr.locked_once and any(len(v) >= 2 for v in tr.scenery.values())   # the decoy was learned as scenery


def test_shrunk_search_still_finds_the_plane():
    cfg = _with(search_scale=0.5)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(_moving_plane())]
    assert states[-1].status == TRACKING
    assert math.dist((states[-1].x, states[-1].y), (200 + 4 * 29, 240)) < 5


def test_flags_turn_the_options_on_only_when_given():
    import argparse
    sys.path.insert(0, str(REPO / "pi"))
    from live_track import add_learned_args, apply_learned_args
    p = argparse.ArgumentParser()
    add_learned_args(p)
    off = apply_learned_args({}, p.parse_args([]))
    assert not set(off.get("tracker", {})) & {"verify_weights", "verify_threshold", "static_mask_s", "search_scale", "full_size_below",
                                                        "motion_leash", "colour_rescue", "bank_pairs",
                                                        "bank_rescue", "width_hold", "relax_tracking", "verify_motion",
                                                        "motion_colour_px"}
    on = apply_learned_args({}, p.parse_args(["--verify", "m.hef", "--verify-threshold", "0.4",
                                              "--static-mask", "1", "--search-scale", "0.25",
                                              "--full-size-below", "60", "--motion-leash", "8",
                                              "--colour-rescue", "--bank-pairs", "--bank-rescue",
                                              "--width-hold", "--relax-tracking", "--verify-motion",
                                              "--motion-colour", "10"]))
    assert on["tracker"] == {"verify_weights": "m.hef", "verify_threshold": 0.4,
                             "static_mask_s": 1.0, "search_scale": 0.25, "full_size_below": 60.0,
                             "motion_leash": 8, "colour_rescue": True, "bank_pairs": True,
                             "bank_rescue": True, "width_hold": True, "relax_tracking": True,
                             "verify_motion": True, "motion_colour_px": 10}


def _plane_flying_away(n=40):
    """Big at first, then far: small, 1-2 px thick wings in duller colours (as the
    camera sees them far away). Halving the picture mixes those wings with the
    background, so their colour falls below the colour limits."""
    frames = []
    for i in range(n):
        img = background()
        cx, cy = 300 + 2 * i, 240
        if i < 20:
            draw_plane(img, cx, cy)
        else:
            cv2.rectangle(img, (cx - 10, cy - 1), (cx - 2, cy), (140, 100, 210), -1)
            cv2.rectangle(img, (cx + 2, cy - 1), (cx + 10, cy), (100, 200, 120), -1)
        frames.append(img)
    return frames


@pytest.mark.parametrize("below, kept", [(0, False), (60, True)])
def test_full_size_window_keeps_a_far_plane(below, kept):
    cfg = _with(full_size_below=below)
    cfg["process_scale"] = 0.5
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(_plane_flying_away())]
    assert states[10].status == TRACKING
    last = states[-1]
    assert (last.status == TRACKING and last.cue == "colour"
            and math.dist((last.x, last.y), (300 + 2 * 39, 240)) < 5) == kept


def test_patch_saver_saves_full_size_patches_around_the_plane(tmp_path):
    from types import SimpleNamespace
    sys.path.insert(0, str(REPO / "pi"))
    from live_track import PatchSaver
    frame = np.zeros((1296, 2304, 3), np.uint8)
    frame[640:660, 1000:1040] = 255             # the "plane" near (1020, 650)
    ps = PatchSaver(tmp_path / "p")
    ps.add(0, frame, SimpleNamespace(status=SEARCHING, x=None, y=None, width=None))   # nothing known: skipped
    ps.add(1, frame, SimpleNamespace(status=TRACKING, x=1020, y=650, width=40))
    ps.add(2, frame, SimpleNamespace(status=TRACKING, x=5, y=1290, width=300))      # at the corner: kept inside
    assert ps.close() == (2, 0)
    a, b = sorted((tmp_path / "p").iterdir())
    assert a.name == "000001_892_522.jpg"       # 256 px square centred on the plane
    img = cv2.imread(str(a))
    assert img.shape == (256, 256, 3) and img[128, 128].min() > 200
    assert b.name == "000002_0_784.jpg" and cv2.imread(str(b)).shape == (512, 512, 3)   # 3 x 300, capped


def test_frame_saver_saves_every_nth_whole_full_size_frame(tmp_path):
    sys.path.insert(0, str(REPO / "pi"))
    from live_track import FrameSaver
    frame = np.zeros((1296, 2304, 3), np.uint8)
    frame[640:660, 1000:1040] = 255
    fs = FrameSaver(tmp_path / "f", every=3)
    for n in range(7):                          # 0, 3 and 6 are saved, whatever the tracker is doing
        fs.add(n, frame)
    assert fs.close() == (3, 0)                 # the queue holds 4, so nothing is dropped here
    assert sorted(p.name for p in (tmp_path / "f").iterdir()) == ["000000.jpg", "000003.jpg", "000006.jpg"]
    img = cv2.imread(str(tmp_path / "f" / "000003.jpg"))
    assert img.shape == (1296, 2304, 3) and img[650, 1020].min() > 200


@pytest.mark.parametrize("leash", [0, 8])
def test_motion_leash_stops_motion_holding_the_track_for_long(leash):
    """Colour for 15 frames, then a grey mover only motion sees: without a leash
    motion holds the track to the end; with motion_leash 8 it lets go."""
    frames = []
    for i in range(45):
        img = background()
        draw_plane(img, 200 + 5 * i, 240, coloured=i < 15, span=40, thick=8)
        frames.append(img)
    cfg = _with(motion_leash=leash)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert states[12].cue == "colour"
    motion_frames = sum(s.cue == "motion" for s in states[15:])
    if leash:
        assert motion_frames <= leash and states[-1].status != TRACKING
    else:
        assert motion_frames > 20 and states[-1].status == TRACKING


@pytest.mark.parametrize("rescue", [False, True])
def test_colour_rescue_follows_a_sharp_turn(rescue, monkeypatch):
    """Straight for 15 frames, then the plane turns hard (jumps 80 px down and
    heads down): outside the gate of the straight-line prediction. Rescue
    finds its colours nearby and keeps the track."""
    import vision.verifier
    monkeypatch.setattr(vision.verifier, "PlaneVerifier", lambda weights, imgsz: _FakeChecker(0.9))
    frames, truth = [], []
    for i in range(30):
        img = background()
        x, y = (200 + 6 * i, 150) if i < 15 else (290, 230 + 8 * (i - 15))
        draw_plane(img, x, y)
        frames.append(img)
        truth.append((x, y))
    cfg = _with(verify_weights="fake.hef", colour_rescue=rescue)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert states[14].status == TRACKING
    after = list(zip(states, truth))[16:22]
    on = [s.status == TRACKING and math.dist((s.x, s.y), xy) < 6 for s, xy in after]
    assert all(on) if rescue else not any(on)


# ---- banked wing pairs and width hold (16 Nov 2026; both off by default) ----

def _tips(img, cx, cy, roll, sep=90, size=8):
    """A banked plane: only the two wingtips show, small and far apart (sep / size
    ~11, far over the pairing rule), the line between them tilted by roll."""
    r = math.radians(roll)
    for colour, k in ((PINK, -0.5), (LIME, 0.5)):
        x, y = cx + k * sep * math.cos(r), cy + k * sep * math.sin(r)
        cv2.rectangle(img, (int(x - size / 2), int(y - size / 2)), (int(x + size / 2), int(y + size / 2)),
                      colour, -1)


def _banking_plane(n_level=15, rolls=tuple(range(-10, -106, -5)), decoy=None):
    """Level and fully coloured for n_level frames, then banking: wingtips only,
    the roll going from -10 to -105 deg (past vertical). Returns frames and the
    true roll per frame (None while level). decoy(i, img): draws extra things."""
    frames, roll = [], []
    for i in range(n_level + len(rolls)):
        img = background()
        cx, cy = 200 + 4 * i, 240
        if i < n_level:
            draw_plane(img, cx, cy)
            roll.append(None)
        else:
            _tips(img, cx, cy, rolls[i - n_level])
            roll.append(rolls[i - n_level])
        if decoy:
            decoy(i, img)
        frames.append(img)
    return frames, roll


def _bank_cfg(**kw):
    cfg = _with(**kw)
    cfg["motion"]["enabled"] = False     # colour only: what the pairing does
    return cfg


@pytest.mark.parametrize("bank", [False, True])
def test_bank_pairs_keep_the_pair_and_roll_in_a_bank(bank):
    frames, roll = _banking_plane()
    cfg = _bank_cfg(bank_pairs=bank)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    banked = [(s, r) for s, r in zip(states, roll) if r is not None]
    assert states[14].cue == "colour" and abs(states[14].roll) < 3
    if not bank:
        assert not any(s.cue == "colour" for s, _ in banked)      # the pair is lost at once
        return
    assert all(s.cue == "colour" and s.status == TRACKING for s, _ in banked)
    # Roll follows the bank (up to the tracker's max_roll, 90).
    assert all(abs(s.roll - max(r, -90)) < 8 for s, r in banked)
    assert banked[-1][0].roll <= -85
    # A banked pair doesn't measure width: it stays at the level plane's ~120 px.
    assert all(100 < s.width < 140 for s, _ in banked)


def test_bank_pairs_ignore_pairs_off_the_prediction_or_the_wrong_size():
    """The plane vanishes; then small far-apart pink/green pairs appear: one well
    away from where the plane should be (the gate grows while coasting, so it
    is the distance limit that stops it), one where it should be but far too small.
    Neither may hold the track."""
    def decoy(i, img):
        if i >= 15:
            _tips(img, 200 + 4 * i, 240 + 200, -20)              # 200 px (1.7 widths) off the prediction
            _tips(img, 200 + 4 * i, 240, -20, sep=20, size=4)    # in place, span 24 vs ~120
    frames = []
    for i in range(30):
        img = background()
        if i < 15:
            draw_plane(img, 200 + 4 * i, 240)
        decoy(i, img)
        frames.append(img)
    cfg = _bank_cfg(bank_pairs=True)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert states[14].cue == "colour"
    assert not any(s.cue == "colour" for s in states[15:])


@pytest.mark.parametrize("score, kept", [(0.9, True), (0.1, False)])
def test_bank_pairs_need_the_plane_checker_when_it_is_on(score, kept, monkeypatch):
    import vision.verifier
    frames, roll = _banking_plane()
    checker = _FakeChecker(0.9)
    monkeypatch.setattr(vision.verifier, "PlaneVerifier", lambda weights, imgsz: checker)
    cfg = _bank_cfg(bank_pairs=True, verify_weights="fake.hef")
    tr = Tracker(Detector(cfg), cfg)
    states = []
    for i, f in enumerate(frames):
        if i == 15:
            checker.score = score        # level plane accepted; the banked one per case
        states.append(tr.step(f, i * DT))
    assert any(s.cue == "colour" for s in states[15:]) is kept


def test_bank_pairs_steeper_than_the_rules_need_a_known_roll():
    """A tip pair appears where a level plane was lost long ago (roll unknown by
    then): steeper than bank_unknown_roll (45 deg) is not believed without
    having followed the roll there; 30 deg is."""
    for roll, kept in ((-30, True), (-60, False)):
        frames = []
        for i in range(30):
            img = background()
            if i < 10:
                draw_plane(img, 200, 240)
            elif i >= 22:
                _tips(img, 200, 240, roll)
            frames.append(img)
        cfg = _bank_cfg(bank_pairs=True, max_coast=30, max_pos_std=1000)
        tr = Tracker(Detector(cfg), cfg)
        states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
        assert states[21].roll is None                    # roll no longer known
        assert any(s.cue == "colour" for s in states[22:]) is kept


def _shrinking_then_gone():
    """Colour sees the plane shrink from 160 to 104 px over 15 frames, then nothing."""
    frames = []
    for i in range(30):
        img = background()
        if i < 15:
            draw_plane(img, 300 + 3 * i, 240, span=160 - 4 * i)
        frames.append(img)
    return frames


@pytest.mark.parametrize("hold", [False, True])
def test_width_hold_keeps_the_width_while_coasting(hold):
    cfg = _bank_cfg(width_hold=hold)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(_shrinking_then_gone())]
    last = states[14].width
    coast = [s for s in states[15:] if s.status == COASTING]
    assert len(coast) >= 5
    if hold:
        assert all(abs(s.width - last) < 1e-6 for s in coast)
    else:
        assert coast[-1].width < last - 15          # runs on at its last rate


def test_bank_pairs_do_not_roll_faster_than_a_plane():
    """Level plane, then a tip pair already at -45 deg the next frame: a 45 deg
    roll in 1/30 s is faster than bank_roll_rate allows, so it's not the plane
    (a chain of such wrong pairs "rolled" 15-30 deg a frame in fly_163211)."""
    frames, _ = _banking_plane(rolls=(-45,) * 3)
    cfg = _bank_cfg(bank_pairs=True)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    assert states[14].cue == "colour"
    assert not any(s.cue == "colour" for s in states[15:])


# ---- relaxed colours while following, checker on motion blobs (17 Nov 2026; off by default) ----

def _dim_right_wing(img, k=0.3):
    m = np.all(img == LIME, axis=2)
    img[m] = (np.array(LIME) * k).astype(np.uint8)
    return img


def _dimming_plane(dim_from, n=30):
    frames = []
    for i in range(n):
        img = background()
        draw_plane(img, 200 + 5 * i, 200)
        frames.append(_dim_right_wing(img) if i >= dim_from else img)
    return frames


@pytest.mark.parametrize("relax", [False, True])
def test_relax_tracking_keeps_a_wing_that_goes_dark(relax):
    """The right wing turns dark (shade) after frame 10: the strict colours lose it,
    the relaxed colours (darker allowed) used inside the window keep it."""
    cfg = _with(relax_tracking=relax, track_colours={"wing_right": {"v_lo": 40}})
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(_dimming_plane(10))]
    assert states[8].cue == "colour"
    late = [s.cue == "colour" for s in states[12:30]]
    assert all(late) if relax else not any(late)


def test_relax_tracking_does_not_relax_the_whole_picture_search():
    """A plane dark from the start is never locked onto: searching stays strict."""
    cfg = _with(relax_tracking=True, track_colours={"wing_right": {"v_lo": 40}})
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(_dimming_plane(0))]
    assert all(s.status == SEARCHING for s in states)


def test_detector_colour_override_only_when_given():
    img = _dim_right_wing(background())
    draw_plane(img, 300, 200)
    img = _dim_right_wing(img)
    det = Detector(config())
    assert det.detect(img, find_target=False, learn=False).wing_right == []
    assert det.detect(img, find_target=False, learn=False, colours={"wing_right": {"v_lo": 40}}).wing_right


@pytest.mark.parametrize("score", [0.1, 0.9])
def test_verify_motion_drops_motion_blobs_the_checker_rejects(score, monkeypatch):
    """Colour for 15 frames, then only a grey mover (motion): with verify_motion the
    checker decides whether motion may hold the track."""
    import vision.verifier
    monkeypatch.setattr(vision.verifier, "PlaneVerifier", lambda weights, imgsz: _FakeChecker(score))
    frames = []
    for i in range(30):
        img = background()
        draw_plane(img, 200 + 5 * i, 240, coloured=i < 15, span=40, thick=8)
        frames.append(img)
    cfg = _with(verify_weights="fake.hef", verify_motion=True)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    motion = sum(s.cue == "motion" for s in states[16:30])
    assert motion > 5 if score > 0.5 else motion == 0


@pytest.mark.parametrize("coloured", [False, True])
def test_motion_colour_needs_some_plane_colour_on_the_motion_blob(coloured):
    """Colour pair for 15 frames, then a mover whose wings are grey (a person, glare) or
    keep a few pink pixels: with motion_colour_px only the coloured one may hold the track."""
    frames = []
    for i in range(30):
        img = background()
        draw_plane(img, 200 + 5 * i, 240, coloured=i < 15, span=40, thick=8)
        if i >= 15 and coloured:
            cv2.rectangle(img, (200 + 5 * i - 18, 237), (200 + 5 * i - 14, 243), PINK, -1)
        frames.append(img)
    cfg = _with(motion_colour_px=10)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    motion = sum(s.cue == "motion" for s in states[16:30])
    assert motion > 5 if coloured else motion == 0


class _NearYChecker:
    """Says 'plane' only for candidates on the plane's row (y ~240)."""
    def prob(self, frame, cx, cy, w):
        return 0.9 if abs(cy - 240) < 12 else 0.1


def test_verify_motion_checks_the_nearest_blobs_not_the_biggest(monkeypatch):
    """Three bigger flickering blobs (legs, arms) near a grey mover: the checker
    must see the mover (nearest the prediction), not just the 3 biggest blobs."""
    import vision.verifier
    monkeypatch.setattr(vision.verifier, "PlaneVerifier", lambda weights, imgsz: _NearYChecker())
    frames = []
    for i in range(30):
        img = background()
        x = 200 + 5 * i
        draw_plane(img, x, 240, coloured=i < 15, span=40, thick=8)
        if i >= 14:                                     # jiggling: a motion blob every frame
            j = 4 if i % 2 else -4
            for dx, dy in ((-30, -40), (30, -40), (0, 45)):
                cv2.rectangle(img, (x + dx + j - 10, 240 + dy - 7), (x + dx + j + 10, 240 + dy + 7),
                              (30, 30, 30), -1)
        frames.append(img)
    cfg = _with(verify_weights="fake.hef", verify_motion=True)
    tr = Tracker(Detector(cfg), cfg)
    states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
    used = [abs(s.y - 240) < 12 for s in states[16:30] if s.cue == "motion"]
    assert len(used) > 5 and all(used)


def test_flags_that_would_do_nothing_warn(capsys):
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pi"))
    from live_track import add_learned_args, apply_learned_args
    p = argparse.ArgumentParser()
    add_learned_args(p)
    apply_learned_args({}, p.parse_args(["--relax-tracking", "--verify-motion"]))
    out = capsys.readouterr().out
    assert "--relax-tracking does nothing" in out and "--verify-motion does nothing" in out
    apply_learned_args({"tracker": {"track_colours": {"wing_right": {"v_lo": 80}}}},
                       p.parse_args(["--relax-tracking", "--verify", "m.hef", "--verify-motion"]))
    assert "WARNING" not in capsys.readouterr().out


def _plane_over_a_small_poster(ratio):
    """A small still look-alike (the balloon's stand, ~60 px) learned as scenery, then a big
    close plane (300 px) flying in front of it, as in fly_163304 (24 Nov 2026)."""
    frames = []
    for i in range(110):
        img = background()
        draw_plane(img, 400, 305, span=60, thick=8)          # the stand: small, never moves, just below the path
        if i >= 70:
            # the plane, right over it (4 px a frame: much slower would be "close but still")
            draw_plane(img, 330 + 4 * (i - 70), 262, span=300, thick=24)
        frames.append(img)
    cfg = _with(static_mask_s=1.0, hover=False, static_mask_width_ratio=ratio)
    tr = Tracker(Detector(cfg), cfg)
    return [tr.step(f, i * DT) for i, f in enumerate(frames)]


def test_scenery_mask_lets_a_much_bigger_plane_through_in_front_of_small_scenery():
    states = _plane_over_a_small_poster(2.0)
    assert not [s for s in states[:70] if s.status == TRACKING]           # the stand is never taken
    big = [s for s in states[70:] if s.status == TRACKING and s.width and s.width > 150]
    assert len(big) >= 20                                                  # the plane is tracked
    # the old mask (position only) drops the plane with the stand: never tracked
    old = _plane_over_a_small_poster(0.0)
    assert not [s for s in old[70:] if s.status == TRACKING and s.width and s.width > 150]


# ---- still on scenery, coasting damping, width jumps (24 Nov 2026) ----

def test_a_track_that_sits_still_on_scenery_is_dropped_even_with_gaps():
    """fly_162120 / fly_162253: the track follows the plane to the balloon's stand and stays
    on the stand, which gives a fix only every few frames (coasting between), so the hover
    rule (fixes on every frame) never fires. On a spot known as scenery gaps are allowed."""
    def run(still_s):
        frames = []
        for i in range(190):
            img = background()
            if i % 8 == 0 or i < 40:
                draw_plane(img, 500, 300, span=60, thick=8)   # the stand: small; later only every 8th frame
            if 40 <= i < 66:
                draw_plane(img, 180 + 12 * (i - 40), 230, span=120)   # the plane flies in to the stand
            frames.append(img)
        cfg = _with(static_mask_s=1.0, scenery_still_s=still_s)
        tr = Tracker(Detector(cfg), cfg)
        states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
        on_stand = [s for s in states[80:] if s.status in (TRACKING, COASTING)
                    and s.x is not None and math.dist((s.x, s.y), (500, 300)) < 30]
        return states, on_stand
    states, on_stand = run(0.8)
    assert any(s.note and "still on scenery" in s.note for s in states)
    assert len(on_stand) < 30                              # dropped after ~0.8 s (22 frames)
    _, before = run(0.0)                                   # the rule off: it sits on the stand
    assert len(before) > 80                                # held to the end (108 frames)


def test_coasting_guess_slows_down():
    """fly_164743: crossing fast close up, then the plane all but stops in the picture.
    With the damping the coasting guess stays near; without it it runs far off."""
    def run_with(damp):
        frames = []
        for i in range(40):
            img = background()
            if i < 15:
                draw_plane(img, 150 + 12 * i, 240)    # fast across
            frames.append(img)                        # then gone (hidden)
        cfg = _with(coast_damp_s=damp, max_coast=30, max_pos_std=1e9)
        tr = Tracker(Detector(cfg), cfg)
        states = [tr.step(f, i * DT) for i, f in enumerate(frames)]
        return states[24]
    damped, plain = run_with(0.25), run_with(0.0)
    assert damped.status == COASTING and plain.status == COASTING
    last_seen = 150 + 12 * 14
    assert damped.x - last_seen < 0.7 * (plain.x - last_seen)        # 10 frames: ~67 px against ~120


def test_a_sudden_width_jump_on_a_close_plane_is_refused():
    tr = Tracker(Detector(_with()), _with())
    from types import SimpleNamespace
    tr.kf = SimpleNamespace(x=[0, 0, 0, 0, 305.0, 0, 0, 0])
    tr.sure_w = 305.0
    big = SimpleNamespace(w=470.0, source="wings")
    ok = SimpleNamespace(w=330.0, source="wings")
    small_plane_jump = SimpleNamespace(w=60.0, source="wings")
    assert tr._width_jump(big) and not tr._width_jump(ok)
    tr.sure_w = 40.0
    assert not tr._width_jump(small_plane_jump)                 # small planes: widths are jumpy, allowed


# ---- look again where it was lost, guard cap (24 Nov 2026) ----

def _lost_then_back(relocal_s, back_at=48):
    """Tracked, hidden long enough to be dropped, then back near where it was lost, small
    and thin. (On these clean frames the quarter-size search sees it too; in the hall it
    didn't - fly_170837 / fly_171304 - which the replays check.)"""
    frames = []
    for i in range(110):
        img = background()
        if i < 30:
            draw_plane(img, 200 + 6 * i, 260)                            # tracked
        elif i >= back_at:
            draw_plane(img, 380 + (i - back_at), 262, span=40, thick=2)   # back, near the last fix
        frames.append(img)
    cfg = _with(search_scale=0.25, relocal_s=relocal_s)
    tr = Tracker(Detector(cfg), cfg)
    states, windows = [], []
    for i, f in enumerate(frames):
        states.append(tr.step(f, i * DT))
        windows.append(tr.last.get("relocal"))
    return states, windows


def test_after_a_loss_it_looks_again_at_full_size_where_the_plane_was():
    states, windows = _lost_then_back(0.6)
    drop = next(i for i, s in enumerate(states) if i >= 30 and s.status == SEARCHING)
    assert windows[drop + 1] is not None                                   # looking again right away
    x0, y0, x1, y1 = windows[drop + 1]
    assert x0 < 380 < x1 and y0 < 262 < y1                                 # around where it went
    again = next(i for i, s in enumerate(states) if i >= 48 and s.status == TRACKING)
    off, _ = _lost_then_back(0.0)
    again_off = next(i for i, s in enumerate(off) if i >= 48 and s.status == TRACKING)
    assert again < again_off                                               # 2 steady frames there, not 3
    assert math.dist((states[again].x, states[again].y), (380 + again - 48, 262)) < 15


def test_the_look_again_window_closes_after_relocal_s():
    states, windows = _lost_then_back(0.6, back_at=200)                    # never comes back
    drop = next(i for i, s in enumerate(states) if i >= 30 and s.status == SEARCHING)
    assert windows[drop + 1] is not None
    assert all(w is None for w in windows[drop + 20:])                     # 0.6 s = 18 frames after the drop


def test_scenery_guard_distance_is_capped_for_a_big_plane():
    cfg = _with(static_mask_s=1.0)
    tr = Tracker(Detector(cfg), cfg)
    from vision.tracker import KalmanCV
    from types import SimpleNamespace
    tr.kf = KalmanCV(4)
    tr.kf.x[[0, 2, 4]] = [100.0, 300.0, 181.0]
    tr.sure_w, tr.locked_once = 181.0, True
    k = cfg["tracker"]["static_cell_px"] if "static_cell_px" in cfg.get("tracker", {}) else 48
    tr.static_set.add((280 // k, 300 // k))
    stand = SimpleNamespace(cx=280.0, cy=300.0)                            # 180 px from the prediction
    assert tr._scenery_jump(stand)                                         # capped at 100 px: refused
    tr.p["static_guard_max_px"] = 1e9
    assert not tr._scenery_jump(stand)                                     # 1.5 x 181 = 272 px: let through


def test_perspective_fit_predicts_a_receding_plane():
    """A plane flying away at a steady speed and drifting sideways: width and picture speed
    both fall as 1/range. From 0.4 s of fixes the fit predicts where it is 0.4 s after the
    loss much better than 'where it was last seen'."""
    tr = Tracker(Detector(_with()), _with())
    tr.centre = (640.0, 360.0)
    f_span = 1770 * 0.4                       # focal (px) x span (m)
    def truth(t):                             # range 3 m + 5 m/s, sideways 1 m/s, 0.3 m below the axis
        r = 3.0 + 5.0 * t
        return 640 + 1770 * (1.0 * t) / r, 360 + 1770 * 0.3 / r, f_span / r
    tr.hover_hist = [(t, *truth(t)) for t in np.arange(0.0, 0.41, 1 / 30)]
    m = tr._perspective_fit()
    assert m is not None
    t_now = 0.8
    x, y, half = tr._perspective_box(m, t_now, tr.hover_hist[-1][3])
    tx, ty, tw = truth(t_now)
    lx, ly, lw = truth(0.4)                                   # the last fix
    assert abs(1 / (m["inv"][0] + m["inv"][1] * (t_now - m["t0"])) - tw) < 0.05 * tw
    assert math.dist((x, y), (tx, ty)) < 0.3 * math.dist((lx, ly), (tx, ty))
    assert half < 0.75 * lw * 1.5                             # smaller than a box from the last width
    assert abs(x - tx) < half and abs(y - ty) < half          # and it still contains the plane


def test_perspective_fit_needs_measured_widths():
    tr = Tracker(Detector(_with()), _with())
    tr.centre = (640.0, 360.0)
    tr.hover_hist = [(0.0, 600, 300, None), (0.03, 605, 300, None), (0.07, 610, 300, 80.0)]
    assert tr._perspective_fit() is None                      # only one width: plain box



# ---- close but still (25 Nov 2026) ----

def _wide_pair(dx=0, shrink=0.0, n=60, **extra):
    """A 400 px wide pair (the plane within ~2 m) seen from frame 0: still, moving dx px
    a frame, or shrinking (flying straight away from the camera)."""
    frames = []
    for i in range(n):
        img = background()
        draw_plane(img, 380 + dx * i, 240, span=max(60, int(400 * (1 - shrink * i))), thick=24)
        frames.append(img)
    cfg = _with(hover=False, **extra)
    tr = Tracker(Detector(cfg), cfg)
    return [tr.step(f, i * DT) for i, f in enumerate(frames)]


def test_a_wide_track_that_stays_put_is_dropped_quickly():
    """fly_151845: a 670 px false pair (a pink object at the bottom of the picture + the
    plane's cyan wing) sat still from the throw to +0.6 s. A plane that close never does."""
    states = _wide_pair()
    dropped = [i for i, s in enumerate(states) if s.note and "(close) but still" in s.note]
    assert dropped and dropped[0] < 20                      # within ~0.3 s of locking on
    off = _wide_pair(close_still_px=0.0)
    assert not [s for s in off if s.note and "(close) but still" in s.note]


@pytest.mark.parametrize("dx,shrink", [(8, 0.0), (0, 0.025)])
def test_a_wide_plane_moving_or_shrinking_is_kept(dx, shrink):
    states = _wide_pair(dx=dx, shrink=shrink, n=40)
    assert not [s for s in states if s.note and "(close) but still" in s.note]
    assert states[-1].status == TRACKING
