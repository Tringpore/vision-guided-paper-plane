"""Launcher servo (MG946R) on the Raspberry Pi 5's hardware PWM.

The launcher rail's latch is held by a servo; the Pi releases it at the
launch moment (fly.py --launch throw --servo-pin 18). Hardware PWM, not
software PWM: on a busy Pi (camera, tracker, video encoder, AI hat) a
software-timed servo signal jitters and the servo twitches while it holds
the loaded rubber band.

Setup on the Pi 5 (once, then reboot) - the RP1 chip's PWM0 on GPIO 18/19
(func 2 = the Pi 4 numbering ALT5, which the Pi 5 maps to PWM0_CHAN2/3 - func 7 fails
with "brcm,function 7 not supported on pin 18"; before 24 Nov 2026 it was GPIO 12/13, func 4):

    echo "dtoverlay=pwm-2chan,pin=18,func=2,pin2=19,func2=2" | sudo tee -a /boot/firmware/config.txt

GPIO -> PWM0 channel: 12 -> 0, 13 -> 1, 18 -> 2, 19 -> 3. The PWM is driven
through sysfs (/sys/class/pwm/pwmchipN/pwmM); the user must be in the gpio
group (robot-pc is). Wiring: servo signal (orange) to GPIO 18 (physical pin 12;
also the I2S PCM_CLK pin, so no I2S audio device alongside), servo power
from the external 5-6 V supply, and that supply's ground joined to a Pi GND.

Pushbutton (optional): between a GPIO (default 16, physical pin 36) and 3V3,
using the Pi's internal pull-down, so pressed = HIGH. Each press (debounced
50 ms, counted once until it is let go) toggles the servo: holding ->
release, anything else -> hold (pi/servo.py button; fly.py --button-pin).

Continuous-rotation ("360 deg") servos (continuous: true; fly.py
--servo-continuous, pi/servo.py --continuous): the pulse sets speed and
direction, not an angle, so there is no position to hold. hold = the stop pulse
(stop_us, ~1500 us; the servo doesn't move), release = spin at spin_us for
spin_s seconds and then the stop pulse again (timed in a background thread, so
fly.py's camera loop never waits), rewind = a spin the other way for rewind_s
(bench 24 Nov: +1.1 s opens, -0.95 s resets). With reset_after_s > 0 the
launcher rewinds itself that long after each release (default 3 s). A
stopped continuous servo gives NO holding torque: the band must not rely on it.

A hardware PWM keeps running after the program exits, so "hold" set once
stays until something moves it - but before anything has set it (e.g. while
the Pi boots) there is no signal and the servo is limp. Load the rubber band
only after `pi/servo.py hold`.
"""

import glob
import os
import threading
import time
from pathlib import Path

PIN_CHANNEL = {12: 0, 13: 1, 18: 2, 19: 3}     # RP1 PWM0 channel for each GPIO
SERVO_PIN = 18                                 # the launcher servo's GPIO (physical pin 12)
OVERLAY = "dtoverlay=pwm-2chan,pin=18,func=2,pin2=19,func2=2"
RP1_PWM0 = "1f00098000.pwm"                    # its device name (the fan uses PWM1, 1f0009c000)

DEFAULTS = {
    "servo_pin": None,      # GPIO for the launcher servo (fly.py --servo-pin); None = no servo
    "hold_deg": 0.0,        # latch closed: the plane is held (ESP32 test sketch: ANGLE_A)
    "release_deg": 180.0,   # latch open: the plane goes (ANGLE_B)
    "min_us": 500,          # pulse width at 0 deg (MG946R, as in the ESP32 sketch)
    "max_us": 2400,         # pulse width at range_deg
    "range_deg": 180.0,
    "period_us": 20000,     # 50 Hz
    "button_pin": 16,       # pushbutton to 3V3 that toggles the servo (pi/servo.py button, fly.py --button-pin)
    "continuous": True,     # the launcher's 360 deg MG996R: release = a timed spin, hold = stop
    "stop_us": 1500,        # continuous: the pulse at which it stands still (trim if it creeps)
    "spin_us": 2000,        # continuous: the pulse while releasing (below stop_us = the other way)
    "spin_s": 1.1,          # continuous: release spin (bench 24 Nov: +1.1 s opens the latch)
    "rewind_s": 0.95,       # continuous: the spin back that resets the latch (bench 24 Nov: -0.95 s)
    "reset_after_s": 3.0,   # continuous: rewind by itself this long after a release (0 = never)
}

SERVO_KEYS = ("hold_deg", "release_deg", "min_us", "max_us", "range_deg", "period_us",
              "continuous", "stop_us", "spin_us", "spin_s", "rewind_s", "reset_after_s")


def pulse_us(angle, min_us=500, max_us=2400, range_deg=180.0):
    """Pulse width for an angle (clamped to 0..range_deg)."""
    a = min(max(float(angle), 0.0), float(range_deg))
    return min_us + (max_us - min_us) * a / range_deg


def find_chip(sysfs="/sys/class/pwm"):
    """The pwmchip directory of the RP1's PWM0 (the GPIO 12/13/18/19 one), or None."""
    for chip in sorted(glob.glob(os.path.join(sysfs, "pwmchip*"))):
        dev = os.path.realpath(os.path.join(chip, "device"))
        if dev.endswith(RP1_PWM0):
            return Path(chip)
    return None


class _Servo:
    """hold() / release() / rewind() / spin() for both kinds of servo. Subclasses
    provide angle(deg), _pulse(us) and current_us() (None when the signal is off)."""

    def _setup(self, hold_deg, release_deg, min_us, max_us, range_deg, continuous, stop_us, spin_us, spin_s,
               rewind_s=None, reset_after_s=0.0):
        self.hold_deg, self.release_deg = float(hold_deg), float(release_deg)
        self.min_us, self.max_us, self.range_deg = min_us, max_us, range_deg
        self.continuous = bool(continuous)
        self.stop_us, self.spin_us, self.spin_s = float(stop_us), float(spin_us), float(spin_s)
        self.rewind_s = float(spin_s if rewind_s is None else rewind_s)
        self.reset_after_s = float(reset_after_s or 0.0)
        self.released = False               # continuous: released since the last hold()
        self.on_reset = None                # called (from the timer thread) after an automatic reset
        self._lock = threading.Lock()
        self._timer = None                  # stops the current spin
        self._reset = None                  # the automatic rewind after a release

    def _cancel_reset(self):
        with self._lock:
            if self._reset is not None:
                self._reset.cancel()
                self._reset = None

    @property
    def reset_pending(self):
        """An automatic reset is scheduled or running."""
        with self._lock:
            return self._reset is not None

    def _auto_reset(self, t):
        with self._lock:
            if self._reset is not t:            # cancelled (hold / off) in the meantime
                return
        self.rewind(wait=True)
        with self._lock:
            if self._reset is t:
                self._reset = None
        if self.on_reset:
            self.on_reset()

    def _cancel(self):
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    def spin(self, us, seconds, wait=False):
        """Continuous: run at pulse `us` for `seconds`, then the stop pulse. Returns at once
        (a timer stops it) unless wait=True."""
        self._cancel()
        self._pulse(us)
        if seconds <= 0:
            self._pulse(self.stop_us)
            return
        def stop():
            with self._lock:
                if self._timer is not t:     # cancelled or replaced in the meantime
                    return
                self._timer = None
            self._pulse(self.stop_us)
        t = threading.Timer(seconds, stop)
        t.daemon = False                    # a bench run waits for the stop before exiting
        with self._lock:
            self._timer = t
        t.start()
        if wait:
            t.join()

    @property
    def spinning(self):
        with self._lock:
            return self._timer is not None

    def hold(self):
        self._cancel_reset()
        if self.continuous:
            self._cancel()
            self._pulse(self.stop_us)       # stand still; no movement
            self.released = False
        else:
            self.angle(self.hold_deg)

    def release(self, wait=False, reset=True):
        """Continuous: the release spin; then, if reset and reset_after_s > 0, the latch
        rewinds by itself reset_after_s after the release started (a background timer)."""
        if self.continuous:
            self._cancel_reset()
            self.released = True
            if reset and self.reset_after_s > 0:
                t = threading.Timer(self.reset_after_s, lambda: self._auto_reset(t))
                t.daemon = False                # a bench run waits for the reset before exiting
                with self._lock:
                    self._reset = t
                t.start()
            self.spin(self.spin_us, self.spin_s, wait=wait)
        else:
            self.angle(self.release_deg)

    @property
    def rewind_us(self):
        return 2 * self.stop_us - self.spin_us      # the release pulse mirrored about the stop

    def rewind(self, wait=True):
        """Continuous: spin the other way for rewind_s (resets the latch), then stop."""
        self.spin(self.rewind_us, self.rewind_s, wait=wait)
        self.released = False

    def is_holding(self, tol_deg=3.0, tol_us=20.0):
        if self.continuous:
            us = self.current_us()
            return (us is not None and abs(us - self.stop_us) <= tol_us
                    and not self.spinning and not self.released)
        en, deg = self.current()
        return en and deg is not None and abs(deg - self.hold_deg) <= tol_deg

    def describe(self):
        """The hold/release setting in words (for fly.py and pi/servo.py)."""
        if self.continuous:
            return (f"continuous: stop {self.stop_us:g} us, release = {self.spin_us:g} us "
                    f"for {self.spin_s:g} s, reset = {self.rewind_us:g} us for {self.rewind_s:g} s"
                    + (f", {self.reset_after_s:g} s after the release" if self.reset_after_s > 0 else
                       " (by hand)"))
        return f"hold {self.hold_deg:g} deg, release {self.release_deg:g} deg"


class PWMServo(_Servo):
    """A servo on one hardware PWM channel. hold() / release() / angle()."""

    def __init__(self, pin, hold_deg=0.0, release_deg=180.0, min_us=500, max_us=2400,
                 range_deg=180.0, period_us=20000, sysfs="/sys/class/pwm", chip=None, wait_s=1.0,
                 continuous=False, stop_us=1500, spin_us=2000, spin_s=0.4, rewind_s=None, reset_after_s=0.0):
        if pin not in PIN_CHANNEL:
            raise ValueError(f"GPIO {pin} has no hardware PWM on the Pi 5; use one of {sorted(PIN_CHANNEL)}")
        self.pin, self.channel = pin, PIN_CHANNEL[pin]
        self._setup(hold_deg, release_deg, min_us, max_us, range_deg, continuous, stop_us, spin_us, spin_s,
                    rewind_s, reset_after_s)
        self.period_us = period_us
        self.chip = Path(chip) if chip else find_chip(sysfs)
        if self.chip is None:
            raise RuntimeError(
                f"No hardware PWM for GPIO {pin} (RP1 PWM0 not found in /sys/class/pwm). Add "
                f"'{OVERLAY}' to /boot/firmware/config.txt "
                "and reboot (see control/servo.py).")
        self.dir = self.chip / f"pwm{self.channel}"
        if not self.dir.exists():
            (self.chip / "export").write_text(str(self.channel))
            t0 = time.monotonic()
            while not (self.dir / "enable").exists() and time.monotonic() - t0 < wait_s:
                time.sleep(0.02)        # udev creates the files (and their permissions) a moment later
        self.last = None

    def _write(self, name, value):
        for _ in range(25):             # just after export the files may not be writable yet
            try:
                (self.dir / name).write_text(str(value))
                return
            except PermissionError:
                time.sleep(0.02)
        (self.dir / name).write_text(str(value))

    def _read(self, name):
        try:
            return (self.dir / name).read_text().strip()
        except OSError:
            return None

    def _pulse(self, us):
        """Send this pulse width (us) and keep the signal on."""
        period_ns = int(self.period_us * 1000)
        duty_ns = int(round(float(us) * 1000))
        if self._read("period") != str(period_ns):
            if int(self._read("duty_cycle") or 0) > period_ns:
                self._write("duty_cycle", 0)        # the duty can't exceed the period
            self._write("period", period_ns)
        self._write("duty_cycle", duty_ns)
        self._write("enable", 1)

    def angle(self, deg):
        """Drive to an angle and keep the signal on."""
        self._cancel()
        self._pulse(pulse_us(deg, self.min_us, self.max_us, self.range_deg))
        self.last = float(deg)

    def current_us(self):
        """The pulse width being sent (us), or None when the signal is off."""
        en, duty = self._read("enable"), self._read("duty_cycle")
        if en != "1" or duty is None:
            return None
        return int(duty) / 1000.0

    def current(self):
        """(enabled, angle in degrees or None) read back from the PWM."""
        en, duty = self._read("enable"), self._read("duty_cycle")
        if en is None or duty is None:
            return False, None
        us = int(duty) / 1000.0
        deg = (us - self.min_us) / (self.max_us - self.min_us) * self.range_deg
        return en == "1", round(deg, 1)

    def off(self):
        """Signal off: the servo goes limp (the latch is no longer held)."""
        self._cancel_reset()
        self._cancel()
        self._write("enable", 0)
        self.last = None


class DryServo(_Servo):
    """Stand-in for dry runs and replays: prints what the servo would do.
    moves: angles (positional) or ("us", pulse) entries (continuous)."""

    def __init__(self, pin=None, hold_deg=0.0, release_deg=180.0, quiet=False, min_us=500, max_us=2400,
                 range_deg=180.0, continuous=False, stop_us=1500, spin_us=2000, spin_s=0.4, rewind_s=None,
                 reset_after_s=0.0, **_):
        self.pin, self.quiet = pin, quiet
        self._setup(hold_deg, release_deg, min_us, max_us, range_deg, continuous, stop_us, spin_us, spin_s,
                    rewind_s, reset_after_s)
        self.moves = []
        self.last = None
        self._us = None

    def _pulse(self, us):
        self._us = float(us)
        self.moves.append(("us", float(us)))
        if not self.quiet:
            what = "stop" if abs(us - self.stop_us) < 1 else "spin"
            print(f"(dry run) launcher servo on GPIO {self.pin} -> {us:g} us ({what})", flush=True)

    def angle(self, deg):
        self._cancel()
        self.moves.append(float(deg))
        self.last = float(deg)
        self._us = pulse_us(deg, self.min_us, self.max_us, self.range_deg)
        if not self.quiet:
            print(f"(dry run) launcher servo on GPIO {self.pin} -> {deg:g} deg", flush=True)

    def current_us(self):
        return self._us

    def current(self):
        return self.last is not None, self.last

    def off(self):
        self._cancel_reset()
        self._cancel()
        self.last = None
        self._us = None


def make_servo(launcher, real):
    """PWMServo when real (fly.py --arm on the Pi), else DryServo; None without a servo_pin."""
    pin = launcher.get("servo_pin")
    if pin is None:
        return None
    kw = {k: launcher[k] for k in SERVO_KEYS if k in launcher}
    return PWMServo(int(pin), **kw) if real else DryServo(int(pin), **kw)


class ToggleButton:
    """A pushbutton between a GPIO and 3V3 (internal pull-down: pressed = HIGH).

    Each press counts once (debounced by gpiozero; it must be let go before the
    next one counts). take() returns the presses since the last call. The
    callback runs in gpiozero's thread, so the count is locked.
    button: anything with a when_pressed attribute (tests); default a gpiozero Button.
    """

    def __init__(self, pin, bounce_s=0.05, button=None):
        import threading
        if button is None:
            from gpiozero import Button
            button = Button(pin, pull_up=False, bounce_time=bounce_s)
        self.pin, self._button = pin, button
        self._lock, self._presses = threading.Lock(), 0
        button.when_pressed = self._pressed

    def _pressed(self, *_):
        with self._lock:
            self._presses += 1

    def take(self):
        with self._lock:
            n, self._presses = self._presses, 0
        return n

    def close(self):
        close = getattr(self._button, "close", None)
        if close:
            close()


def toggle(servo):
    """Holding -> release; released, limp or anywhere else -> hold. Returns the new state."""
    if servo.is_holding():
        servo.release()
        return "release"
    servo.hold()
    return "hold"
