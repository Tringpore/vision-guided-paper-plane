"""Colour-cycle ball finder on synthetic frames."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision.ball_finder import BallFinder, distinct, hue_dist  # noqa: E402

FPS = 30.0
RED, GREEN, BLUE, PINK, CYAN, WHITE = (30, 30, 230), (40, 210, 40), (230, 60, 20), (200, 60, 230), (230, 220, 0), (
    250, 250, 250)


def frame(things, shift=(0, 0), size=(240, 320)):
    """things: [(kind, colour, (x, y), r)]; kind 'disc' or 'rect' (r = half side)."""
    im = np.full(size + (3,), 90, np.uint8)
    for kind, col, (x, y), r in things:
        x, y = x + shift[0], y + shift[1]
        if col is None:
            continue
        if kind == "disc":
            cv2.circle(im, (int(x), int(y)), r, col, -1)
        else:
            cv2.rectangle(im, (int(x - r), int(y - r)), (int(x + r), int(y + r)), col, -1)
    return im


def run(frames):
    f = BallFinder({"proc_width": 320})
    return f, [f.update(im, i / FPS) for i, im in enumerate(frames)]


def cycle(colours, per):
    return [c for c in colours for _ in range(per)]


def test_hue_helpers():
    assert hue_dist(175, 5) == 10 and hue_dist(60, 120) == 60
    assert len(distinct([175, 60, 120], 30)) == 3
    assert len(distinct([175, 150, 5], 30)) == 1           # pink-red and red are one colour


def test_finds_the_ball_after_three_colours_not_a_red_box():
    cols = cycle([RED, GREEN, BLUE, RED], 10)
    frames = [frame([("disc", c, (100, 120), 25), ("rect", RED, (250, 60), 20)]) for c in cols]
    _, rs = run(frames)
    assert not any(r["found"] for r in rs[:20])             # 2 colours: not yet
    first = next(i for i, r in enumerate(rs) if r["found"])
    assert 20 <= first < 25                                 # as soon as blue has held
    for r in rs[first:]:
        assert r["found"] and abs(r["x"] - 100) < 4 and abs(r["y"] - 120) < 4
    assert set(rs[25]["colours"]) == {"red", "green", "blue"}
    assert abs(rs[-1]["aim_x"] - (100 - 160) / 160) < 0.03


def test_fast_flash():
    cols = cycle([BLUE, RED, GREEN], 4) * 3                 # the remote's flash: ~0.13 s a colour
    _, rs = run([frame([("disc", c, (160, 120), 30)]) for c in cols])
    assert any(r["found"] for r in rs[:14])


def test_moving_camera():
    cols = cycle([RED, GREEN, BLUE], 12)
    frames = [frame([("disc", c, (80, 120), 22), ("rect", GREEN, (240, 160), 18)], shift=(2 * i, 0))
              for i, c in enumerate(cols)]
    _, rs = run(frames)
    assert rs[-1]["found"] and abs(rs[-1]["x"] - (80 + 2 * (len(cols) - 1))) < 4
    ids = {r["id"] for r in rs if r["id"]}
    assert len(ids) == 1


def test_white_followed_only_after_confirmed():
    cols = cycle([RED, GREEN, BLUE], 10) + [WHITE] * 30
    frames = [frame([("disc", c, (100, 120), 25), ("rect", WHITE, (250, 60), 20)]) for c in cols]
    f, rs = run(frames)
    assert all(r["found"] and r["colour"] == "white" and abs(r["x"] - 100) < 4 for r in rs[35:])
    assert len([t for t in f.tracks if t.confirmed]) == 1


def test_two_colour_object_and_adjacent_objects_never_lock():
    # a pink/cyan plane-like thing that flips colour, and a red shirt over blue jeans beside a green bag
    cols = cycle([PINK, CYAN], 8) * 6
    frames = [frame([("disc", c, (70, 80), 20), ("rect", RED, (220, 100), 22), ("rect", BLUE, (220, 146), 22),
                     ("rect", GREEN, (266, 120), 14)]) for c in cols]
    _, rs = run(frames)
    assert not any(r["found"] or r["coasting"] for r in rs)


def test_logo_on_a_shirt_does_not_count_as_a_colour_change():
    cols = cycle([None, BLUE, None, GREEN], 8) * 3          # a logo that comes and goes
    frames = [frame([("rect", RED, (160, 120), 40), ("rect", c, (160, 120), 10)]) for c in cols]
    _, rs = run(frames)
    assert not any(r["found"] for r in rs)


def test_switched_off_briefly_kept_then_reacquired():
    cols = cycle([RED, GREEN, BLUE], 10) + [None] * 30 + [RED] * 10 + [None] * 120 + [BLUE] * 10
    _, rs = run([frame([("disc", c, (150, 110), 25)]) for c in cols])
    assert rs[30 + 10]["coasting"] and not rs[30 + 10]["found"]
    assert rs[30 + 30 + 5]["found"]                          # 1 s off: the same ball
    assert rs[-1]["found"]                                   # 4 s off: taken as the ball again near the same spot


def test_only_one_ball_at_a_time():
    # a second thing that cycles in sync (a wall the ball lights) is not taken while the ball is followed
    cols = cycle([RED, GREEN, BLUE], 10) * 2
    dim = {RED: (60, 60, 200), GREEN: (70, 190, 70), BLUE: (200, 80, 50)}
    frames = [frame([("disc", c, (90, 120), 25), ("rect", dim[c], (250, 120), 25)]) for c in cols]
    f, rs = run(frames)
    assert len({r["id"] for r in rs if r["id"]}) == 1
    assert all(abs(r["x"] - 90) < 4 for r in rs if r["found"])
