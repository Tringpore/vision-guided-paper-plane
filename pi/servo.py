"""Bench control of the launcher servo (MG946R on the Pi 5's hardware PWM).

    python3 pi/servo.py status                    # is the PWM there, enabled, at what angle
    python3 pi/servo.py hold                      # latch closed - do this BEFORE loading the band
    python3 pi/servo.py release                   # latch open (asks first; --yes to skip)
    python3 pi/servo.py test                      # hold, release, hold (band UNLOADED; asks first)
    python3 pi/servo.py angle 90                  # any angle, to find hold/release on the bench
    python3 pi/servo.py off                       # signal off: the servo goes limp
    python3 pi/servo.py button                    # pushbutton on GPIO 16 toggles hold <-> release (Ctrl+C ends)

Continuous-rotation (360 deg) servo - add --continuous (or "continuous": true
in the control file's "launcher"; the default): hold = stop, release = spin at
--spin-us for --spin-s s (1.1) then stop, and --reset-after s (3) after the
release it rewinds by itself (the other way for --rewind-s, 0.95).
    python3 pi/servo.py stop --continuous         # the stop pulse; trim --stop-us until it doesn't creep
    python3 pi/servo.py spin 0.4 --continuous     # spin 0.4 s the release way, then stop (-0.4 = the other way)
    python3 pi/servo.py release --continuous      # the release spin, then the automatic reset (asks first)
    python3 pi/servo.py rewind --continuous       # the reset spin (backwards, --rewind-s), by hand
    python3 pi/servo.py test --continuous         # stop, release spin, automatic reset (band UNLOADED; asks first)

Options: --pin (default 18, physical pin 12), --hold / --release (degrees, default from
config/control.json "launcher" or 0 / 180), --min-us / --max-us (pulse at
0 deg / 180 deg, default 500 / 2400), --button-pin (default 16: a
pushbutton between that GPIO and 3V3). See control/servo.py for the one-time
PWM setup and the wiring. The PWM keeps its last setting after this exits.
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from control.controller import load_control_config  # noqa: E402
from control.servo import SERVO_KEYS, SERVO_PIN, PWMServo, ToggleButton, toggle  # noqa: E402


def confirm(msg, yes):
    if yes:
        return True
    try:
        return input(f"{msg} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def wait_reset(s, t0):
    """Wait for the automatic reset after a release (reset_after_s), saying when it ran."""
    if not s.reset_pending:
        print("No automatic reset (--reset-after 0): reset it with `pi/servo.py rewind`.")
        return
    print(f"Automatic reset in {s.reset_after_s - (time.perf_counter() - t0):.1f} s "
          f"({s.rewind_us:g} us for {s.rewind_s:g} s)...", flush=True)
    while s.reset_pending:
        time.sleep(0.02)
    print(f"Reset done {time.perf_counter() - t0:.2f} s after the release started; stopped.")


def main():
    p = argparse.ArgumentParser(description="Bench control of the launcher servo.")
    p.add_argument("action", choices=["status", "hold", "release", "test", "angle", "off", "button",
                                      "stop", "spin", "rewind"])
    p.add_argument("value", nargs="?", type=float,
                   help="angle: degrees; spin: seconds (negative = the other way)")
    p.add_argument("--control", default=REPO / "config" / "control.json")
    p.add_argument("--pin", type=int)
    p.add_argument("--hold", type=float, help="hold angle, degrees")
    p.add_argument("--release", type=float, help="release angle, degrees")
    p.add_argument("--min-us", type=int)
    p.add_argument("--max-us", type=int)
    p.add_argument("--button-pin", type=int, help="button: GPIO of the pushbutton (to 3V3; default 16)")
    p.add_argument("--continuous", action="store_true",
                   help="a continuous-rotation (360 deg) servo: release = a timed spin, hold = stop (the default)")
    p.add_argument("--positional", action="store_true", help="a normal 180 deg servo (angles)")
    p.add_argument("--stop-us", type=float, help="continuous: pulse at which it stands still (default 1500)")
    p.add_argument("--spin-us", type=float, help="continuous: release pulse (default 2000; <stop = other way)")
    p.add_argument("--spin-s", type=float, help="continuous: release spin time, s (default 1.1)")
    p.add_argument("--rewind-s", type=float, help="continuous: reset spin time (backwards), s (default 0.95)")
    p.add_argument("--reset-after", type=float, metavar="S",
                   help="continuous: rewind by itself S s after a release (default 3; 0 = never)")
    p.add_argument("--yes", action="store_true", help="don't ask before release / test / button")
    a = p.parse_args()

    L = dict(load_control_config(a.control).get("launcher", {}))
    for k, v in (("servo_pin", a.pin), ("hold_deg", a.hold), ("release_deg", a.release),
                 ("min_us", a.min_us), ("max_us", a.max_us), ("button_pin", a.button_pin),
                 ("stop_us", a.stop_us), ("spin_us", a.spin_us), ("spin_s", a.spin_s),
                 ("rewind_s", a.rewind_s), ("reset_after_s", a.reset_after)):
        if v is not None:
            L[k] = v
    if a.continuous:
        L["continuous"] = True
    if a.positional:
        L["continuous"] = False
    pin = int(L.get("servo_pin") or SERVO_PIN)
    try:
        s = PWMServo(pin, **{k: L[k] for k in SERVO_KEYS if k in L})
    except (RuntimeError, ValueError) as e:
        sys.exit(str(e))
    where = f"GPIO {pin} ({s.chip.name}/pwm{s.channel})"

    if s.continuous:
        if a.action in ("angle",):
            sys.exit("A continuous servo has no angles: use stop / spin / release / rewind "
                     "(--positional for a 180 deg servo).")
        if a.action == "status":
            us = s.current_us()
            print(f"Launcher servo {where} (continuous): " +
                  ("off (limp)" if us is None else f"{us:g} us" +
                   (" = STOP" if abs(us - s.stop_us) <= 20 else " = SPINNING")) + f" ({s.describe()})")
            return
        if a.action in ("hold", "stop"):
            s.hold()
            print(f"Launcher servo {where}: STOP ({s.stop_us:g} us). If it creeps, trim --stop-us. "
                  "A stopped continuous servo does NOT hold the band.")
            return
        if a.action == "spin":
            sec = s.spin_s if a.value is None else a.value
            us = s.spin_us if sec >= 0 else 2 * s.stop_us - s.spin_us
            s.spin(us, abs(sec), wait=True)
            print(f"Launcher servo {where}: spun at {us:g} us for {abs(sec):g} s, now stopped.")
            return
        if a.action == "rewind":
            if not confirm("Spin the latch back the other way? Everyone clear of the launcher?", a.yes):
                sys.exit("Not rewound.")
            s.rewind(wait=True)
            print(f"Launcher servo {where}: rewound ({s.rewind_us:g} us for {s.rewind_s:g} s), stopped.")
            return
        if a.action == "release":
            if not confirm("Release (timed spin)? Everyone clear of the launcher?", a.yes):
                sys.exit("Not released.")
            t0 = time.perf_counter()
            s.release(wait=True)
            print(f"Launcher servo {where}: RELEASE spin {s.spin_us:g} us for {s.spin_s:g} s "
                  f"(took {time.perf_counter() - t0:.2f} s), now stopped.", flush=True)
            wait_reset(s, t0)
            return
        if a.action == "test":
            if not confirm("Test stop -> release spin -> rewind. Is the band UNLOADED?", a.yes):
                sys.exit("Not tested.")
            s.hold()
            print(f"stop {s.stop_us:g} us")
            time.sleep(1.0)
            t0 = time.perf_counter()
            s.release(wait=True)
            print(f"release: {s.spin_us:g} us for {s.spin_s:g} s, stopped", flush=True)
            if s.reset_pending:
                wait_reset(s, t0)
            else:
                time.sleep(1.0)
                s.rewind(wait=True)
                print(f"rewind: {s.rewind_us:g} us for {s.rewind_s:g} s, stopped")
            print("Check the latch is back where it started.")
            return
    elif a.action in ("stop", "spin", "rewind"):
        sys.exit(f"{a.action} is for a continuous servo (leave out --positional).")

    if a.action == "status":
        en, deg = s.current()
        state = ("off (limp)" if not en else
                 f"{deg:g} deg" + (" = HOLD" if s.is_holding() else
                                   " = RELEASE" if abs(deg - s.release_deg) <= 3 else ""))
        print(f"Launcher servo {where}: {state} (hold {s.hold_deg:g}, release {s.release_deg:g})")
    elif a.action == "hold":
        s.hold()
        print(f"Launcher servo {where}: HOLD at {s.hold_deg:g} deg. Safe to load the band.")
    elif a.action == "release":
        if not confirm("Release the latch? Everyone clear of the launcher?", a.yes):
            sys.exit("Not released.")
        s.release()
        print(f"Launcher servo {where}: RELEASE at {s.release_deg:g} deg.")
    elif a.action == "test":
        if not confirm("Test hold -> release -> hold. Is the band UNLOADED?", a.yes):
            sys.exit("Not tested.")
        s.hold()
        print(f"hold {s.hold_deg:g} deg")
        time.sleep(1.0)
        t0 = time.perf_counter()
        s.release()
        print(f"release {s.release_deg:g} deg (command took {(time.perf_counter() - t0) * 1000:.1f} ms)")
        time.sleep(1.0)
        s.hold()
        print(f"hold {s.hold_deg:g} deg - check it's back at the latch position")
    elif a.action == "angle":
        if a.value is None:
            sys.exit("angle needs a value, e.g. `pi/servo.py angle 90`")
        s.angle(a.value)
        print(f"Launcher servo {where}: {a.value:g} deg")
    elif a.action == "button":
        bpin = int(L.get("button_pin") or 16)
        if not confirm(f"A press on GPIO {bpin} will move the latch. Everyone clear of the launcher?", a.yes):
            sys.exit("Not started.")
        try:
            button = ToggleButton(bpin)
        except Exception as e:                  # no GPIO (not a Pi), pin busy, ...
            sys.exit(f"Pushbutton on GPIO {bpin}: {e}")
        if s.continuous:
            s.hold()                            # stopped, so the first press is a release spin
            s.on_reset = lambda: print(f"{time.strftime('%H:%M:%S')}  automatic reset done "
                                       f"({s.rewind_us:g} us for {s.rewind_s:g} s)", flush=True)
        en, deg = s.current()
        print(f"Launcher servo {where}: {'off (limp)' if not en else f'{deg:g} deg'}. "
              f"Each press on GPIO {bpin}: holding -> release, otherwise -> hold. Ctrl+C to stop.", flush=True)
        try:
            while True:
                for _ in range(button.take()):
                    state = toggle(s)
                    print(f"{time.strftime('%H:%M:%S')}  button -> {state.upper()} "
                          + (f"({s.describe()})" if s.continuous else
                             f"({s.release_deg if state == 'release' else s.hold_deg:g} deg)"), flush=True)
                time.sleep(0.02)
        except KeyboardInterrupt:
            pass
        finally:
            button.close()
        en, deg = s.current()
        if s.continuous:
            if s.reset_pending:
                print("Waiting for the automatic reset...", flush=True)
                while s.reset_pending:
                    time.sleep(0.02)
            s.hold()
            print("Stopped. The servo is at the stop pulse.")
        else:
            print(f"Stopped. The servo stays at {deg:g} deg." if en else "Stopped. The servo is off (limp).")
    elif a.action == "off":
        s.off()
        print(f"Launcher servo {where}: signal off - the servo is limp, the latch is NOT held.")


if __name__ == "__main__":
    main()
