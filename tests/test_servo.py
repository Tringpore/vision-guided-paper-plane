"""control/servo.py (launcher servo on the Pi 5's hardware PWM), its use in fly.py, and the
throw launch's settle / find-within (18 Nov 2026)."""

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from control import servo as sv  # noqa: E402
from control.controller import DEFAULTS, FlightPlan  # noqa: E402
from vision.tracker import SEARCHING, TRACKING, TrackState  # noqa: E402


def fake_sysfs(tmp_path, device="1f00098000.pwm", channel=0, exported=True):
    """/sys/class/pwm with one RP1 PWM0 chip (and the fan's PWM1 next to it)."""
    root = tmp_path / "pwm"
    for n, dev in (("pwmchip0", "1f0009c000.pwm"), ("pwmchip2", device)):
        chip = root / n
        chip.mkdir(parents=True)
        (tmp_path / "devices" / dev).mkdir(parents=True, exist_ok=True)
        os.symlink(tmp_path / "devices" / dev, chip / "device")
        (chip / "export").write_text("")
        (chip / "npwm").write_text("4")
    if exported:
        ch = root / "pwmchip2" / f"pwm{channel}"
        ch.mkdir()
        for f, v in (("period", "0"), ("duty_cycle", "0"), ("enable", "0")):
            (ch / f).write_text(v)
    return root


def test_pulse_width_for_an_angle():
    assert sv.pulse_us(0) == 500 and sv.pulse_us(180) == 2400 and sv.pulse_us(90) == 1450
    assert sv.pulse_us(-10) == 500 and sv.pulse_us(500) == 2400          # clamped to the travel


def test_finds_the_gpio_pwm_chip_not_the_fan(tmp_path):
    root = fake_sysfs(tmp_path)
    assert sv.find_chip(root).name == "pwmchip2"
    assert sv.find_chip(tmp_path / "nothing") is None


def test_hold_and_release_write_the_hardware_pwm(tmp_path):
    root = fake_sysfs(tmp_path)
    s = sv.PWMServo(12, sysfs=root)
    d = root / "pwmchip2" / "pwm0"
    s.hold()
    assert (d / "period").read_text() == "20000000" and (d / "duty_cycle").read_text() == "500000"
    assert (d / "enable").read_text() == "1" and s.is_holding() and s.current() == (True, 0.0)
    s.release()
    assert (d / "duty_cycle").read_text() == "2400000" and not s.is_holding()
    s.off()
    assert (d / "enable").read_text() == "0" and s.current()[0] is False


def test_pins_and_missing_overlay_are_explained(tmp_path):
    with pytest.raises(ValueError, match="no hardware PWM"):
        sv.PWMServo(23, sysfs=fake_sysfs(tmp_path))
    with pytest.raises(RuntimeError, match="dtoverlay=pwm-2chan"):
        sv.PWMServo(12, sysfs=tmp_path / "empty")
    root = fake_sysfs(tmp_path / "b", channel=2)
    assert sv.PWMServo(18, sysfs=root).dir.name == "pwm2"


def test_make_servo_is_dry_unless_real():
    L = dict(DEFAULTS["launcher"])
    assert sv.make_servo(L, real=True) is None                          # no servo_pin: no servo
    c = sv.make_servo(dict(L, servo_pin=18), real=False)                 # default: the 360 deg MG996R
    assert c.continuous and (c.spin_us, c.spin_s, c.stop_us) == (2000, 1.1, 1500)
    assert (c.rewind_us, c.rewind_s, c.reset_after_s) == (1000, 0.95, 3.0)    # bench 24 Nov: +1.1 / -0.95
    d = sv.make_servo(dict(L, servo_pin=18, continuous=False), real=False)
    assert isinstance(d, sv.DryServo)
    d.quiet = True
    d.hold(); d.release()
    assert d.moves == [0.0, 180.0] and not d.is_holding()


def cfg(**seq):
    c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    c["sequence"] = dict(c["sequence"], **dict(dict(launch="throw", connect_pulse_s=0.0, arm_s=1.0, spinup_s=1.0), **seq))
    return c


def seen(x=1152.0):
    return TrackState(TRACKING, x, 648.0, 0.0, 0.0, 100.0, None, None, None, "colour")


def test_throw_releases_once_then_settles_then_guides():
    plan = FlightPlan(cfg(throw_settle_s=0.25))
    fired = []
    plan.on_release = lambda: fired.append(True)
    tgt = (1152.0, 400.0)
    assert plan.step(seen(), 0.0, tgt).phase == "arm"
    assert plan.step(seen(), 1.5, tgt).phase == "spinup"                 # motors on, still held
    assert plan.step(seen(), 2.0, tgt).phase == "settle" and fired == [True]
    assert plan.step(seen(), 2.2, tgt).phase == "settle"
    assert plan.step(seen(1600.0), 2.3, tgt).phase == "guide" and fired == [True]


def test_throw_motors_off_if_not_found_after_the_release():
    plan = FlightPlan(cfg(release_find_s=1.0))
    tgt = (1152.0, 400.0)
    plan.step(TrackState(SEARCHING), 0.0, tgt)
    assert plan.step(TrackState(SEARCHING), 2.5, tgt).phase == "guide"   # 0.5 s after the release
    cmd = plan.step(TrackState(SEARCHING), 3.1, tgt)
    assert (cmd.phase, cmd.throttle) == ("done", 0.0) and "not seen after the release" in cmd.note
    plan = FlightPlan(cfg(release_find_s=1.0))                          # found in time: flies on
    plan.step(TrackState(SEARCHING), 0.0, tgt)
    plan.step(seen(), 2.5, tgt)
    assert plan.step(TrackState(SEARCHING), 3.1, tgt).phase == "guide"


def test_fly_dry_run_with_a_servo_never_moves_it_for_real(tmp_path):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for _ in range(40):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    args = [sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
            "--launch", "throw", "--release-at", "0.5", "--servo-pin", "18", "--servo-positional", "--settle", "0.25",
            "--find-within", "1", "--seconds", "1.2", "--log", str(tmp_path / "fly.csv")]
    r = subprocess.run(args, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "(dry run) launcher servo on GPIO 18 -> 0 deg" in r.stdout
    assert "(dry run) launcher servo on GPIO 18 -> 180 deg" in r.stdout and ">>> RELEASE <<<" in r.stdout
    assert "Launcher servo back at hold" in r.stdout
    assert "servo GPIO 18 0 -> 180 deg; then straight for 0.25 s; motors off if not tracked within 1 s" in r.stdout
    r = subprocess.run(args[:6] + ["--launch", "throw-in", "--servo-pin", "18", "--seconds", "0.1"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "--servo-pin is for --launch throw" in r.stderr


# ---- pushbutton that toggles the servo / releases now (18 Nov 2026) ----

class FakeButton:
    when_pressed = None

    def press(self):
        self.when_pressed()


def test_button_counts_each_press_once():
    fb = FakeButton()
    b = sv.ToggleButton(16, button=fb)
    assert b.take() == 0
    fb.press(); fb.press()
    assert b.take() == 2 and b.take() == 0


def test_toggle_flips_hold_and_release_from_any_state():
    d = sv.DryServo(12, quiet=True)
    assert sv.toggle(d) == "hold"           # limp (nothing set yet) -> hold first, never straight to release
    assert sv.toggle(d) == "release" and sv.toggle(d) == "hold"
    d.angle(90)
    assert sv.toggle(d) == "hold"           # somewhere in between -> hold
    assert d.moves == [0.0, 180.0, 0.0, 90.0, 0.0]


def test_trigger_release_only_during_spinup():
    plan = FlightPlan(cfg(spinup_s=5.0))
    tgt = (1152.0, 400.0)
    plan.step(seen(), 0.0, tgt)
    assert plan.trigger_release(0.5) is False            # still arming: motors not on
    assert plan.step(seen(), 1.5, tgt).phase == "spinup"
    assert plan.trigger_release(1.6) is True and plan.release_t == 1.6
    assert plan.step(seen(), 1.7, tgt).phase == "guide" and plan.released
    assert plan.trigger_release(1.8) is False            # already released


def _clip(tmp_path, n=60):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for _ in range(n):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    return clip


def test_fly_button_releases_early_then_toggles(tmp_path):
    clip = _clip(tmp_path)
    log = tmp_path / "fly.csv"
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
                        "--launch", "throw", "--no-connect", "--servo-pin", "18", "--servo-positional", "--wait-button",
                        "--button-at", "0.3", "1.4", "1.6", "--seconds", "1.9", "--log", str(log)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "until the button is pressed" in r.stdout
    assert "Button at 0.3" in r.stdout and "ignored" in r.stdout            # still arming
    assert ">>> BUTTON at 1.4" in r.stdout and ">>> RELEASE <<<" in r.stdout
    assert "launcher servo -> HOLD" in r.stdout                              # 1.6 s: toggled back
    rows = list(__import__("csv").DictReader(open(log)))
    phases = [(float(x["t_s"]), x["phase"]) for x in rows]
    assert all(p == "spinup" for t, p in phases if 1.0 <= t < 1.39)
    assert any(p in ("guide", "settle") for t, p in phases if t >= 1.4)


def test_fly_wait_button_never_pressed_never_releases(tmp_path):
    clip = _clip(tmp_path, 40)
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
                        "--launch", "throw", "--no-connect", "--servo-pin", "18", "--servo-positional", "--wait-button", "--button-at", "99",
                        "--seconds", "1.2", "--log", str(tmp_path / "f.csv")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "launcher servo on GPIO 18 -> 180 deg" not in r.stdout and ">>> RELEASE" not in r.stdout
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--launch", "throw",
                        "--button-pin", "16", "--seconds", "0.1"], capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "need --servo-pin" in r.stderr


# ---- continuous-rotation (360 deg) servo: release = a timed spin (24 Nov 2026) ----

def test_continuous_hold_is_the_stop_pulse_and_release_a_timed_spin(tmp_path):
    import time
    root = fake_sysfs(tmp_path, channel=2)
    s = sv.PWMServo(18, sysfs=root, continuous=True, stop_us=1500, spin_us=2000, spin_s=0.15)
    d = root / "pwmchip2" / "pwm2"
    s.hold()
    assert (d / "duty_cycle").read_text() == "1500000" and (d / "enable").read_text() == "1"
    assert s.is_holding() and s.current_us() == 1500.0
    t0 = time.monotonic()
    s.release()                                        # returns at once: the camera loop never waits
    assert time.monotonic() - t0 < 0.05
    assert (d / "duty_cycle").read_text() == "2000000" and s.spinning and not s.is_holding()
    time.sleep(0.3)
    assert (d / "duty_cycle").read_text() == "1500000" and not s.spinning
    assert not s.is_holding()                          # stopped, but released until the next hold()
    s.rewind()                                         # the other way, then stop (waits)
    assert (d / "duty_cycle").read_text() == "1500000" and s.is_holding()
    s.release()
    s.hold()                                           # a hold during the spin cancels it
    time.sleep(0.25)
    assert (d / "duty_cycle").read_text() == "1500000" and s.is_holding()
    s.off()
    assert (d / "enable").read_text() == "0" and s.current_us() is None


def test_continuous_dry_servo_and_toggle():
    d = sv.DryServo(18, quiet=True, continuous=True, spin_us=1100, spin_s=0.05)
    d.hold()
    assert d.is_holding() and d.moves == [("us", 1500.0)]
    assert sv.toggle(d) == "release"                   # a button press: spin (the other way, 1100 us)
    d.spin(0, 0)                                       # (any spin replaces the running one)
    d.hold()
    assert sv.toggle(d) == "release"
    import time
    time.sleep(0.15)
    assert d.moves[-2:] == [("us", 1100.0), ("us", 1500.0)]
    assert sv.toggle(d) == "hold" and d.is_holding()
    assert "continuous" in d.describe()


def test_make_servo_passes_the_continuous_settings():
    L = dict(sv.DEFAULTS, servo_pin=18, continuous=True, spin_us=1000, spin_s=0.3, stop_us=1490)
    d = sv.make_servo(L, real=False)
    assert d.continuous and (d.spin_us, d.spin_s, d.stop_us) == (1000, 0.3, 1490)
    assert not sv.make_servo(dict(L, continuous=False), real=False).continuous


def test_fly_dry_run_with_a_continuous_servo(tmp_path):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for _ in range(40):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
                        "--launch", "throw", "--release-at", "0.5", "--servo-pin", "18", "--servo-continuous",
                        "--servo-spin-us", "2100", "--servo-spin-s", "0.2", "--settle", "0.25", "--launch-throttle", "0.6",
                        "--seconds", "1.2", "--log", str(tmp_path / "fly.csv")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "(dry run) launcher servo on GPIO 18 -> 1500 us (stop)" in r.stdout
    assert "(dry run) launcher servo on GPIO 18 -> 2100 us (spin)" in r.stdout and ">>> RELEASE <<<" in r.stdout
    assert "servo GPIO 18 continuous: spin 2100 us for 0.2 s" in r.stdout
    assert "motors at 0.6 while held" in r.stdout
    assert "resets itself 3 s later" in r.stdout
    assert "Launcher reset by itself (900 us for 0.95 s): started 3.0 s after the release" in r.stdout
    assert out_index(r.stdout, "900 us (spin)") > out_index(r.stdout, ">>> RELEASE <<<")
    assert "Launcher servo stopped; reset by itself" in r.stdout
    out = r.stdout
    assert out.index("2100 us (spin)") < out.rindex("1500 us (stop)")     # stopped after the spin


def out_index(text, sub):
    return text.index(sub)


def test_bench_tool_refuses_angles_on_a_continuous_servo(tmp_path):
    r = subprocess.run([sys.executable, str(REPO / "pi" / "servo.py"), "stop"], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode != 0 and ("add --continuous" in r.stderr or "No hardware PWM" in r.stderr)


def test_continuous_resets_itself_after_the_release():
    import time
    d = sv.DryServo(18, quiet=True, continuous=True, spin_us=2000, spin_s=0.1, rewind_s=0.05,
                    reset_after_s=0.3)
    done = []
    d.on_reset = lambda: done.append(time.monotonic())
    d.hold()
    t0 = time.monotonic()
    d.release()
    assert d.reset_pending and not d.is_holding()
    while d.reset_pending and time.monotonic() - t0 < 3:
        time.sleep(0.01)
    assert done and 0.3 <= done[0] - t0 < 0.6                     # reset_after_s, then the 0.05 s rewind
    assert d.moves == [("us", 1500.0), ("us", 2000.0), ("us", 1500.0), ("us", 1000.0), ("us", 1500.0)]
    assert d.is_holding()                                         # stopped and reset: ready to load


def test_hold_or_off_cancels_the_automatic_reset():
    import time
    d = sv.DryServo(18, quiet=True, continuous=True, spin_s=0.05, rewind_s=0.05, reset_after_s=0.2)
    d.release()
    d.hold()
    assert not d.reset_pending
    d.release(reset=False)                                        # a release without the reset
    assert not d.reset_pending
    time.sleep(0.4)
    assert ("us", 1000.0) not in d.moves                          # never rewound
    d.release()
    d.off()
    time.sleep(0.4)
    assert ("us", 1000.0) not in d.moves and not d.reset_pending


def test_rewind_uses_its_own_time(tmp_path):
    import time
    root = fake_sysfs(tmp_path, channel=2)
    s = sv.PWMServo(18, sysfs=root, continuous=True, spin_s=0.5, rewind_s=0.1)
    t0 = time.monotonic()
    s.rewind()
    assert 0.08 <= time.monotonic() - t0 < 0.4                    # 0.1 s, not the 0.5 s release spin
    assert (root / "pwmchip2" / "pwm2" / "duty_cycle").read_text() == "1500000"
