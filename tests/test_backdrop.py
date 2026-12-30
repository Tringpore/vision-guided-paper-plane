"""The silhouette cue: the target balloon as a backdrop (vision/backdrop.py) and the
tracker following a dark plane across it (Tracker silhouette settings)."""
import copy
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from vision.backdrop import Backdrop, find_balloon  # noqa: E402
from vision.detector import DEFAULT_CONFIG, Detector  # noqa: E402
from vision.tracker import SEARCHING, TRACKING, Tracker  # noqa: E402

CYAN_LIT, WHITE = (225, 215, 40), (228, 228, 228)       # BGR
PINK, LIME, DARK = (180, 60, 255), (60, 255, 120), (35, 35, 35)
BALLOON, R = (520, 250), 75
DT = 1 / 30


def wall(seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(80, 110, (480, 800, 3), dtype=np.uint8)


def scene(colour=CYAN_LIT, centre=BALLOON, r=R, seed=1):
    img = wall(seed)
    cv2.circle(img, centre, r, colour, -1)
    cv2.line(img, (centre[0], centre[1] + r), (centre[0] - 40, 470), (30, 30, 30), 3)   # the stand
    cv2.line(img, (centre[0], centre[1] + r), (centre[0] + 40, 470), (30, 30, 30), 3)
    return img


def bar(img, cx, cy, length=60, thick=6, colour=DARK):
    cv2.rectangle(img, (int(cx - length / 2), int(cy - thick / 2)), (int(cx + length / 2), int(cy + thick / 2)),
                  colour, -1)
    return img


# ---- finding the balloon ----

@pytest.mark.parametrize("colour,kind", [(CYAN_LIT, "lit"), (WHITE, "plain")])
def test_finds_a_lit_or_white_balloon_around_the_target(colour, kind):
    img = scene(colour)
    got = find_balloon(img, (BALLOON[0] + 10, BALLOON[1] - 40))     # clicked on its upper part
    assert got is not None
    cx, cy, r, k = got
    assert k == kind
    assert math.dist((cx, cy), BALLOON) < 5 and abs(r - R) < 6


def test_finds_no_balloon_where_there_is_none():
    img = wall()
    cv2.rectangle(img, (400, 150), (650, 350), (140, 140, 140), -1)     # a pale panel, not round
    assert find_balloon(img, (520, 250)) is None
    assert find_balloon(wall(), (520, 250)) is None


def test_a_balloon_far_from_the_target_is_not_taken():
    assert find_balloon(scene(), (100, 60)) is None


@pytest.mark.parametrize("r", [30, 180])
def test_a_round_thing_of_the_wrong_size_is_not_the_balloon(r):
    assert find_balloon(scene(WHITE, r=r), BALLOON) is None


# ---- silhouettes ----

def test_an_empty_balloon_has_no_silhouettes():
    bd = Backdrop.learn(scene(), BALLOON)
    assert bd is not None and bd.silhouettes(scene()) == []


@pytest.mark.parametrize("colour", [CYAN_LIT, WHITE])
def test_a_dark_plane_on_the_balloon_is_found_where_it_is(colour):
    bd = Backdrop.learn(scene(colour), BALLOON)
    sil = bd.silhouettes(bar(scene(colour), 500, 230))
    assert len(sil) == 1
    assert math.dist((sil[0].cx, sil[0].cy), (500, 230)) < 3
    assert sil[0].source == "silhouette" and sil[0].length >= 55


def test_marks_that_were_on_the_empty_balloon_are_not_silhouettes():
    seam = bar(scene(), 520, 290, length=40, thick=4)       # a seam or logo on the balloon itself
    bd = Backdrop.learn(seam, BALLOON)
    assert bd.silhouettes(seam.copy()) == []
    sil = bd.silhouettes(bar(seam.copy(), 490, 220))
    assert len(sil) == 1 and math.dist((sil[0].cx, sil[0].cy), (490, 220)) < 3


def test_a_camera_shake_does_not_make_edges_into_silhouettes():
    """fly_201700: the launch shook the camera; the railing and stand poles at the balloon's edge
    came out as new dark shapes until the frame was aligned to the empty balloon."""
    img = scene()
    cv2.line(img, (380, 175), (680, 165), (30, 30, 30), 4)      # a railing behind the balloon's top
    bd = Backdrop.learn(img, BALLOON)
    M = np.float32([[1, 0, 12], [0, 1, -8]])
    shaken = cv2.warpAffine(img, M, (800, 480), borderMode=cv2.BORDER_REPLICATE)
    assert bd.silhouettes(shaken) == []
    sil = bd.silhouettes(bar(shaken.copy(), 512 + 12, 240 - 8))
    assert len(sil) == 1 and math.dist((sil[0].cx, sil[0].cy), (524, 232)) < 3


def test_the_balloon_dimming_is_not_a_silhouette():
    bd = Backdrop.learn(scene(), BALLOON)
    dim = (scene().astype(np.float32) * 0.75).astype(np.uint8)
    assert bd.silhouettes(dim) == []


def test_something_big_in_front_of_the_balloon_is_not_the_plane():
    bd = Backdrop.learn(scene(), BALLOON)
    person = scene()
    cv2.rectangle(person, (480, 160), (560, 330), (40, 40, 40), -1)    # a person walking past
    assert bd.silhouettes(person) == []


def test_a_round_dark_spot_is_not_a_plane():
    bd = Backdrop.learn(scene(), BALLOON)
    spot = scene()
    cv2.circle(spot, (500, 240), 9, (30, 30, 30), -1)                   # e.g. a fly, a hand-held marker
    assert bd.silhouettes(spot) == []


def test_no_backdrop_from_a_dark_frame():
    img = scene((20, 20, 60))
    assert Backdrop.learn(img, BALLOON) is None


# ---- the tracker ----

def config(**extra):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.update(plane_mode="wings", process_scale=1.0)
    cfg.setdefault("tracker", {}).update(extra)
    return cfg


def draw_plane(img, cx, cy, span=60, thick=8, coloured=True):
    half = span // 2
    cv2.rectangle(img, (int(cx - half), int(cy - thick / 2)), (int(cx) - 2, int(cy + thick / 2)),
                  PINK if coloured else DARK, -1)
    cv2.rectangle(img, (int(cx) + 2, int(cy - thick / 2)), (int(cx + half), int(cy + thick / 2)),
                  LIME if coloured else DARK, -1)


def crossing(n=70, colour=CYAN_LIT):
    """The plane flies right and slightly down into the balloon; over it, it is a dark shape
    (colour gone, as against a lit balloon)."""
    frames, truth = [], []
    for i in range(n):
        img = scene(colour)
        x, y = 250 + 5 * i, 200 + 0.6 * i
        on = (x - BALLOON[0]) ** 2 + (y - BALLOON[1]) ** 2 < (0.85 * R) ** 2
        draw_plane(img, x, y, coloured=not on)
        frames.append(img)
        truth.append((x, y, on))
    return frames, truth


def track(frames, backdrop=True, empty=None, **extra):
    cfg = config(**extra)
    tr = Tracker(Detector(cfg), cfg)
    if backdrop:
        tr.set_backdrop(scene() if empty is None else empty, (BALLOON[0], BALLOON[1] - 30))
    return tr, [tr.step(f, i * DT) for i, f in enumerate(frames)]


def test_set_backdrop_only_with_the_silhouette_cue_on():
    tr, _ = track([], silhouette=False)
    assert tr.backdrop is None
    tr, _ = track([], silhouette=True)
    assert tr.backdrop is not None and abs(tr.backdrop.r - R) < 6


def test_follows_the_plane_across_the_balloon_as_a_silhouette():
    frames, truth = crossing()
    _, states = track(frames, silhouette=True)
    over = [(s, t) for s, t in zip(states, truth) if t[2]]
    assert len(over) >= 15
    used = [s for s, _ in over if s.cue == "silhouette"]
    assert len(used) >= 0.8 * len(over)
    for s, (x, y, _) in over:
        assert s.status == TRACKING
        # within 12 px (a fifth of the span): at the rim part of the plane is outside the disc
        # looked at, so the shape's centre sits a little inside
        assert math.dist((s.x, s.y), (x, y)) < 12


def test_without_the_cue_nothing_is_labelled_silhouette():
    frames, _ = crossing()
    _, states = track(frames, silhouette=False)
    assert not [s for s in states if s.cue == "silhouette"]


def test_with_the_cue_on_but_no_balloon_found_tracking_is_unchanged():
    frames, _ = crossing(colour=(20, 20, 60))           # no bright balloon: no backdrop
    tr, on = track(frames, silhouette=True, empty=scene((20, 20, 60)))
    assert tr.backdrop is None
    _, off = track(frames, backdrop=False, silhouette=False)
    assert [(s.status, s.cue, s.x, s.y) for s in on] == [(s.status, s.cue, s.x, s.y) for s in off]


def test_silhouettes_are_not_used_while_the_plane_is_far_from_the_balloon():
    """A dark shape on the balloon while the plane is elsewhere (someone's arm, a bird) must
    not pull the track over."""
    frames = []
    for i in range(50):
        img = scene()
        draw_plane(img, 150 + 3 * i, 90)                 # far up-left, coloured
        if i >= 20:
            bar(img, 520, 250)                            # a dark shape on the balloon
        frames.append(img)
    _, states = track(frames, silhouette=True)
    assert not [s for s in states if s.cue == "silhouette"]
    assert states[-1].status == TRACKING and math.dist((states[-1].x, states[-1].y), (150 + 3 * 49, 90)) < 8


def test_a_track_lost_just_before_the_balloon_is_picked_up_on_it():
    """fly_203555: the tracker gave up as the plane reached the balloon; the plane was plain to see
    on it for 0.4 s after that."""
    frames, truth = [], []
    for i in range(80):
        img = scene()
        x, y = 300 + 4 * i, 170 + 1.2 * i
        on = (x - BALLOON[0]) ** 2 + (y - BALLOON[1]) ** 2 < (0.85 * R) ** 2
        if i < 30 or on:                    # visible while far (colour), then a gap, then on the balloon
            draw_plane(img, x, y, coloured=not on)
        frames.append(img)
        truth.append((x, y, on))
    _, states = track(frames, silhouette=True, max_coast=4)
    lost = [i for i, s in enumerate(states) if i > 30 and s.status == SEARCHING]
    assert lost, "the track should drop in the gap"
    back = [i for i, (s, t) in enumerate(zip(states, truth)) if t[2] and s.status == TRACKING]
    assert back and states[back[0]].cue == "silhouette"
    i = back[-1]
    assert math.dist((states[i].x, states[i].y), truth[i][:2]) < 12


# ---- fly.py: the empty balloon at the release ----

def test_fly_learns_the_empty_balloon_from_the_median_of_frames_before_the_release():
    """Someone walking past the balloon in one of the frames doesn't end up in the backdrop."""
    sys.path.insert(0, str(REPO / "pi"))
    import fly
    frames = [scene() for _ in range(5)]
    cv2.rectangle(frames[2], (470, 150), (560, 340), (40, 40, 40), -1)
    cfg = config(silhouette=True)
    tr = Tracker(Detector(cfg), cfg)
    line = fly.learn_backdrop(tr, frames, (BALLOON[0], BALLOON[1] - 30))
    assert line.startswith("lit balloon at") and tr.backdrop is not None
    assert tr.backdrop.silhouettes(scene()) == []
    off = Tracker(Detector(config()), config())
    assert "off" in fly.learn_backdrop(off, frames, BALLOON)


def test_fly_has_a_silhouette_flag():
    import subprocess
    out = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--silhouette" in out.stdout


def test_a_balloon_must_also_be_found_in_the_confirming_frames():
    """fly_165436 / fly_151557: a circle fit on a wall came and went with the frame where there
    was no balloon; the real one is there in every frame."""
    assert Backdrop.learn(scene(), BALLOON, confirm=[scene(seed=2), scene(seed=3)]) is not None
    assert Backdrop.learn(scene(), BALLOON, confirm=[scene(seed=2), wall(3)]) is None
    moved = scene(centre=(BALLOON[0] + 40, BALLOON[1]))
    assert Backdrop.learn(scene(), BALLOON, confirm=[moved]) is None


def test_one_shaken_frame_of_several_does_not_stop_the_backdrop():
    """The frame at the release is often shaken (the launcher is on the camera's stand)."""
    shaken = cv2.GaussianBlur(scene(), (61, 61), 20)
    frames = [scene(seed=k) for k in range(2, 6)] + [shaken]
    assert Backdrop.learn(scene(), BALLOON, confirm=frames) is not None
    frames = [scene(seed=k) for k in range(2, 5)] + [wall(5), wall(6)]
    assert Backdrop.learn(scene(), BALLOON, confirm=frames) is None


def test_a_dark_shape_that_sits_still_is_dropped_after_a_moment():
    """fly_194622: where the stand's pole meets the balloon's rim a shape sat still for 0.6 s
    after the camera shook. The plane crossing the balloon always moves."""
    bd = Backdrop.learn(scene(), BALLOON)
    seen = [len(bd.silhouettes(bar(scene(), 540, 300), t=i * DT)) for i in range(15)]
    assert seen[0] == 1                 # nothing to compare with yet
    assert sum(seen[6:]) == 0           # still there 0.2 s later: not the plane


def test_a_moving_dark_shape_keeps_being_found():
    bd = Backdrop.learn(scene(), BALLOON)
    seen = [len(bd.silhouettes(bar(scene(), 470 + 5 * i, 220 + 2 * i), t=i * DT)) for i in range(15)]
    assert all(n == 1 for n in seen)


def test_on_a_lit_balloon_the_silhouette_beats_a_colour_pair_on_the_balloon():
    """fly_175437: a lit balloon passes the cyan wing range itself, and a "pair" at its base held
    the track while the plane crossed its middle as a dark shape."""
    frames = []
    for i in range(70):
        img = scene()
        x, y = 250 + 5 * i, 200 + 0.6 * i
        on = (x - BALLOON[0]) ** 2 + (y - BALLOON[1]) ** 2 < (0.85 * R) ** 2
        draw_plane(img, x, y, coloured=not on)
        if on:      # a pink+cyan scrap on the balloon's lower edge that pairs up (the stand's top)
            cv2.rectangle(img, (500, 312), (515, 318), PINK, -1)
            cv2.rectangle(img, (519, 312), (534, 318), LIME, -1)
        frames.append(img)
    _, states = track(frames, silhouette=True)
    over = [s for s in states[44:60]]
    assert sum(s.cue == "silhouette" for s in over) >= 12
    assert all(s.y < 290 for s in over)         # never pulled down to the scrap at y 315


def test_a_plane_near_the_camera_passing_in_front_of_the_balloon_is_not_a_silhouette():
    """fly_205850: just after the launch the plane, close and wide, crossed in front of the balloon
    in the picture; taking its dark body as the plane at the balloon pulled the track off."""
    frames = []
    for i in range(50):
        img = scene()
        draw_plane(img, 300 + 6 * i, 230, span=260, thick=20, coloured=True)
        if 30 <= i:     # its middle over the balloon goes dark (a big fuselage shadow)
            cv2.rectangle(img, (int(300 + 6 * i) - 40, 222), (int(300 + 6 * i) + 40, 238), DARK, -1)
        frames.append(img)
    _, states = track(frames, silhouette=True)
    assert not [s for s in states if s.cue == "silhouette"]


# ---- following the balloon when the launch knocks the camera (26 Nov) ----

def shifted(img, dx, dy):
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]),
                          borderMode=cv2.BORDER_REPLICATE)


@pytest.mark.parametrize("dx,dy", [(0, -59), (28, -32), (-45, 20), (10, -8)])
def test_the_balloon_is_followed_through_a_big_camera_knock(dx, dy):
    """fly_092830: the release tilted the camera and the balloon moved up 59 px in the picture,
    beyond the phase correlation's 30 px; fly_092058: 28 right, 32 up."""
    img = scene(WHITE)
    cv2.line(img, (380, 175), (680, 165), (30, 30, 30), 4)
    bd = Backdrop.learn(img, BALLOON)
    cx, cy = bd.follow(shifted(img, dx, dy))
    assert math.dist((cx, cy), (BALLOON[0] + dx, BALLOON[1] + dy)) < 2.5


def test_a_steady_camera_is_not_shifted():
    bd = Backdrop.learn(scene(), BALLOON)
    for _ in range(3):
        bd.follow(scene())
        assert bd.coarse == (0, 0) and math.hypot(*bd.shift) < 0.1


def test_silhouettes_are_still_found_after_a_big_knock():
    img = scene()
    cv2.line(img, (380, 175), (680, 165), (30, 30, 30), 4)
    bd = Backdrop.learn(img, BALLOON)
    knocked = shifted(img, 15, -55)
    assert bd.silhouettes(knocked) == []                     # the railing etc. don't become shapes
    sil = bd.silhouettes(bar(knocked.copy(), 512 + 15, 240 - 55))
    assert len(sil) == 1 and math.dist((sil[0].cx, sil[0].cy), (527, 185)) < 3


def test_a_frame_without_the_balloon_keeps_the_last_shift():
    """A blurred or blocked frame (match too weak) doesn't move the target."""
    img = scene(WHITE)
    bd = Backdrop.learn(img, BALLOON)
    bd.follow(shifted(img, 0, -50))
    before = bd.centre()
    bd.follow(np.full_like(img, 90))
    assert math.dist(bd.centre(), before) < 2.5


def test_aim_point_is_the_top_edge_and_ignores_the_shake():
    sys.path.insert(0, str(REPO / "pi"))
    import fly
    img = scene(WHITE)
    bd = Backdrop.learn(img, BALLOON)
    hist = []
    x, y = fly.aim_point(bd, 1.0, hist)
    assert math.dist((x, y), (bd.cx, bd.cy - bd.r)) < 1e-6
    assert math.dist((bd.cx, bd.cy), BALLOON) < 3 and abs(bd.r - R) < 6
    # the camera knocked up 50 px, shaking +-40 px from frame to frame: the target settles on the
    # lasting shift, not on each frame's shake
    for k, d in enumerate([-90, -10, -90, -10, -50, -50, -50]):
        bd.follow(shifted(img, 0, d))
        x, y = fly.aim_point(bd, 1.0, hist)
    assert abs(y - (bd.cy - 50 - bd.r)) < 3
    assert fly.aim_point(bd, 0.0)[1] == pytest.approx(bd.centre()[1])


def test_aim_learns_the_balloon_without_the_silhouette_cue_and_uses_no_silhouettes():
    sys.path.insert(0, str(REPO / "pi"))
    import fly
    cfg = config()
    tr = Tracker(Detector(cfg), cfg)
    frames = [scene() for _ in range(5)]
    assert "off" in fly.learn_backdrop(tr, frames, BALLOON)          # cue off, not needed: nothing
    assert fly.learn_backdrop(tr, frames, BALLOON, need=True).startswith("lit balloon at")
    assert tr.backdrop is not None
    frames, _ = crossing()
    tr2 = Tracker(Detector(cfg), cfg)
    tr2.set_backdrop(scene(), (BALLOON[0], BALLOON[1] - 30), need=True)
    assert all(s.cue != "silhouette" for s in (tr2.step(f, i * DT) for i, f in enumerate(frames)))


def test_fly_has_an_aim_balloon_flag():
    import subprocess
    out = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--aim-balloon" in out.stdout
