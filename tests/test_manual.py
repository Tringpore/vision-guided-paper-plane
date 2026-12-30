import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pi"))

from control.controller import Outputs, load_control_config  # noqa: E402
from control.dac import DryRunDAC  # noqa: E402
from manual import ManualPilot, RemotePilot  # noqa: E402

sys.path.insert(0, str(REPO / "tools"))
from pilot import RELEASE_S, Keys, Sticks  # noqa: E402


def test_w_s_step_the_throttle_within_limits():
    p = ManualPilot(max_throttle=0.5)
    for _ in range(8):
        p.key("w", 0.0)
    assert p.throttle == pytest.approx(0.5)
    p.key("S", 0.1)
    assert p.throttle == pytest.approx(0.4)
    for _ in range(9):
        p.key("s", 0.2)
    assert p.throttle == 0.0


def test_a_turns_left_with_the_right_motor_faster_and_springs_back():
    p = ManualPilot()
    p.key("a", 0.0)
    assert p.steering == pytest.approx(0.3)                     # + = right motor faster = left turn
    p.key("a", 0.03)
    p.key("a", 0.06)
    assert p.steering == pytest.approx(0.7)                     # capped at max_steering
    p.key("d", 0.1)
    assert p.steering == pytest.approx(-0.3)                    # straight to the other side
    p.update(0.6, 0.5)
    assert p.steering == pytest.approx(-0.3)                    # held through the key-repeat delay
    p.update(0.8, 0.1)
    assert p.steering == pytest.approx(-0.15)                   # then springs back at centre_rate
    p.update(1.1, 0.3)
    assert p.steering == 0.0
    p.key("a", 1.2)
    p.key("x", 1.3)
    assert p.steering == 0.0


def test_space_and_q_cut_the_motors():
    p = ManualPilot()
    p.key("w", 0.0)
    p.key("a", 0.0)
    p.key(" ", 0.1)
    assert (p.throttle, p.steering) == (0.0, 0.0) and not p.quit
    p.key("w", 0.2)
    p.key("q", 0.3)
    assert (p.throttle, p.steering, p.quit) == (0.0, 0.0, True)


def test_run_timer_cuts_the_motors_and_w_cannot_restart_them():
    p = ManualPilot(max_run_s=5.0)
    p.update(10.0, 0.02)                                        # timer starts at the first W, not before
    assert not p.timed_out
    p.key("w", 10.0)
    p.update(14.9, 0.02)
    assert p.throttle > 0
    p.update(15.0, 0.02)
    assert p.timed_out and p.throttle == 0.0 and "run timer" in p.command().note
    p.key("w", 15.1)
    assert p.throttle == 0.0


def test_manual_uses_the_motor_trim():
    cfg = load_control_config(REPO / "config" / "control.json")
    cfg["outputs"]["left_motor_scale"] = 0.85
    p = ManualPilot()
    for _ in range(10):
        p.key("w", 0.0)
    thr, du = Outputs(cfg, DryRunDAC()).motor_trim(p.command())
    assert (thr - du / 2, thr + du / 2) == pytest.approx((0.85, 1.0))


# ---- hold-to-move (tools/pilot.py on the laptop -> manual.py --remote) ----

def test_keys_ignore_auto_repeat_but_see_a_real_release():
    k = Keys()
    k.press("w", 0.0)
    k.press("a", 0.1)                                    # W and A held together
    for i in range(5):                                   # A auto-repeats: release + press pairs
        k.release("a", 0.5 + i * 0.03)
        k.press("a", 0.5 + i * 0.03 + 0.001)
        k.settle(0.5 + i * 0.03 + 0.01)
    assert k.held == {"w", "a"}
    k.release("w", 1.0)
    k.settle(1.0 + RELEASE_S / 2)
    assert "w" in k.held                                 # not sure yet
    k.settle(1.0 + RELEASE_S)
    assert k.held == {"a"}                               # let go of W
    k.clear()
    assert k.held == set()


def test_sticks_hold_w_to_move_and_a_d_to_turn():
    s = Sticks(level=0.8, steer=0.5)
    assert s.command(set()) == (0.0, 0.0)
    assert s.command({"w"}) == (0.8, 0.0)
    assert s.command({"w", "a"}) == (0.8, 0.5)           # + = right motor faster = turn left
    assert s.command({"d"}) == (0.0, -0.5)
    assert s.command({"a", "d"}) == (0.0, 0.0)
    s.key_down("6")
    assert s.command({"w"}) == (0.6, 0.0)
    s.key_down("0")
    assert s.level == 1.0


def test_remote_pilot_follows_lines_with_caps():
    r = RemotePilot(max_throttle=0.9, max_steering=0.4)
    r.line("1.0 0.7", 0.0)
    r.update(0.01)
    assert (r.throttle, r.steering) == (0.9, 0.4)
    r.line("0 -0.2", 0.04)
    assert (r.throttle, r.steering) == (0.0, -0.2)
    r.line("rubbish", 0.08)
    r.line("", 0.08)
    assert r.command().throttle == 0.0


def test_remote_watchdog_cuts_and_needs_zero_before_restarting():
    r = RemotePilot(watchdog_s=0.3)
    r.line("1 0", 0.0)
    r.update(0.29)
    assert r.throttle == 1.0
    r.update(0.31)                                       # lines stopped (wifi): motors off
    assert r.throttle == 0.0 and "no signal" in r.command().note
    r.line("1 0", 0.5)                                   # comes back still holding W: stays off
    assert r.throttle == 0.0
    r.line("0 0", 0.54)                                  # laptop let go of W
    r.line("1 0", 0.58)
    r.update(0.6)
    assert r.throttle == 1.0


def test_remote_run_timer_and_quit():
    r = RemotePilot(max_run_s=2.0)
    r.line("1 0", 0.0)
    for i in range(1, 60):
        r.line("1 0", i * 0.04)
        r.update(i * 0.04)
    assert r.timed_out and r.throttle == 0.0
    r.line("q", 3.0)
    assert r.quit
