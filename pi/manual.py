"""Fly the plane by hand from the keyboard (over ssh), through the DAC.

    python3 pi/manual.py                     # DRY RUN: shows the commands, DAC untouched
    python3 pi/manual.py --arm --connect     # drives the DAC; connect pulse first

Keys (lower or upper case):
    W / S       throttle up / down by --throttle-step (10%)
    A / D       turn left / right: steering jumps --steer-step (0.3) that way;
                press again or hold the key to turn harder. It stays for
                --hold seconds (0.6, longer than the keyboard's repeat delay)
                after the last press, then springs back to centre
                (--centre-rate per second).
    X           steering centre now
    SPACE       motors off (throttle 0, steering centre) - press W to start again
    Q / Ctrl+C  quit (motors off)

Safety: the motors go off on quit, on any error, if the ssh connection
closes, and --max-run seconds (default 15) after the throttle first went
above zero. A wifi drop can leave ssh hanging without closing, so the run
timer is the backstop: keep it short. Turn direction uses the same settings
as fly.py (config/control.json, or a plane's --control file): A = right motor
faster = turns left. --left-motor / --right-motor trims apply here too.
Logs every command to <recordings>/manual_<time>.csv.

--remote: hold-to-move from the laptop instead (tools/pilot.py starts this
over ssh). Reads "throttle steering" lines on stdin, ~25 a second, from a
window on the laptop that sees real key-down / key-up. No line for
--watchdog seconds (0.3; wifi drop, laptop asleep) = motors off, and they
stay off until the laptop sends throttle 0 again.
"""

import argparse
import csv
import os
import select
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pi"))

from control.controller import Command, Outputs, load_control_config  # noqa: E402
from control.dac import DryRunDAC  # noqa: E402


class ManualPilot:
    """Keys -> (throttle, steering). No I/O, so it can be tested."""

    def __init__(self, throttle_step=0.1, steer_step=0.3, max_throttle=1.0, max_steering=0.7,
                 centre_rate=1.5, max_run_s=15.0, hold_s=0.6):
        self.throttle_step, self.steer_step = throttle_step, steer_step
        self.max_throttle, self.max_steering = max_throttle, max_steering
        self.centre_rate, self.max_run_s, self.hold_s = centre_rate, max_run_s, hold_s
        self.turned = None              # time of the last A / D
        self.throttle = self.steering = 0.0
        self.started = None             # time the throttle first went above zero
        self.timed_out = False
        self.quit = False

    def key(self, k, t):
        """One key press at time t (s)."""
        k = k.lower()
        if k == "w" and not self.timed_out:
            self.throttle = min(self.throttle + self.throttle_step, self.max_throttle)
        elif k == "s":
            self.throttle = max(self.throttle - self.throttle_step, 0.0)
        elif k == "a":                  # turn left = right motor faster = + steering
            self.steering = min(max(self.steering, 0.0) + self.steer_step, self.max_steering)
            self.turned = t
        elif k == "d":
            self.steering = max(min(self.steering, 0.0) - self.steer_step, -self.max_steering)
            self.turned = t
        elif k == "x":
            self.steering = 0.0
        elif k == " ":
            self.throttle = self.steering = 0.0
        elif k in ("q", "\x03"):
            self.quit = True
            self.throttle = self.steering = 0.0
        if self.throttle > 0 and self.started is None:
            self.started = t

    def update(self, t, dt):
        """Advance time: steering springs back to centre, the run timer cuts the motors."""
        held = self.turned is not None and t - self.turned < self.hold_s
        step = 0.0 if held else self.centre_rate * dt
        self.steering = max(self.steering - step, 0.0) if self.steering > 0 else min(self.steering + step, 0.0)
        if self.started is not None and t - self.started >= self.max_run_s:
            self.timed_out = True
            self.throttle = self.steering = 0.0

    def command(self):
        return Command(self.throttle, self.steering, "manual",
                       "run timer: motors off" if self.timed_out else "")


class RemotePilot:
    """'throttle steering' lines from tools/pilot.py -> commands, with a watchdog. No I/O."""

    def __init__(self, max_throttle=1.0, max_steering=0.7, max_run_s=15.0, watchdog_s=0.3):
        self.max_throttle, self.max_steering = max_throttle, max_steering
        self.max_run_s, self.watchdog_s = max_run_s, watchdog_s
        self.throttle = self.steering = 0.0
        self.last_rx = None
        self.started = None
        self.timed_out = self.tripped = self.quit = False

    def line(self, text, t):
        """One line from the laptop at time t (s)."""
        parts = text.split()
        if not parts:
            return
        if parts[0].lower() == "q":
            self.quit = True
            self.throttle = self.steering = 0.0
            return
        try:
            thr, steer = float(parts[0]), float(parts[1])
        except (ValueError, IndexError):
            return
        self.last_rx = t
        thr = min(max(thr, 0.0), self.max_throttle)
        if self.tripped:                # after a watchdog cut: only once the laptop asks for 0 again
            if thr > 0:
                return
            self.tripped = False
        if self.timed_out:
            thr = 0.0
        self.throttle, self.steering = thr, min(max(steer, -self.max_steering), self.max_steering)
        if self.throttle > 0 and self.started is None:
            self.started = t

    def update(self, t):
        if self.last_rx is not None and t - self.last_rx > self.watchdog_s and not self.tripped:
            self.tripped = True
            self.throttle = self.steering = 0.0
        if self.started is not None and t - self.started >= self.max_run_s:
            self.timed_out = True
            self.throttle = self.steering = 0.0

    def command(self):
        note = ("run timer: motors off" if self.timed_out else
                "no signal from the laptop: motors off" if self.tripped else "")
        return Command(self.throttle, self.steering, "manual", note)


def main():
    p = argparse.ArgumentParser(description="Fly the plane by hand with W A S D.")
    p.add_argument("--arm", action="store_true", help="drive the DAC for real (default: dry run)")
    p.add_argument("--connect", action="store_true", help="connect pulse (off -> full -> off) first")
    p.add_argument("--throttle-step", type=float, default=0.1)
    p.add_argument("--steer-step", type=float, default=0.3)
    p.add_argument("--max-throttle", type=float, default=1.0)
    p.add_argument("--max-steering", type=float, default=0.7)
    p.add_argument("--centre-rate", type=float, default=1.5,
                   help="how fast steering springs back to centre (stick units per second)")
    p.add_argument("--hold", type=float, default=0.6,
                   help="seconds a turn stays after the last A / D press before springing back")
    p.add_argument("--max-run", type=float, default=15.0,
                   help="motors off this many seconds after the throttle first went up")
    p.add_argument("--left-motor", type=float, metavar="SCALE")
    p.add_argument("--right-motor", type=float, metavar="SCALE")
    p.add_argument("--control", default=REPO / "config" / "control.json")
    p.add_argument("--recordings", default=str(Path.home() / "recordings"))
    p.add_argument("--remote", action="store_true",
                   help="hold-to-move: read 'throttle steering' lines from tools/pilot.py on the laptop")
    p.add_argument("--watchdog", type=float, default=0.3,
                   help="--remote: motors off if no line arrives for this long (s)")
    a = p.parse_args()

    if not a.remote and not sys.stdin.isatty():
        raise SystemExit("Run this in a terminal (ssh pi5, then the command) - it reads single key presses.")
    cfg = load_control_config(a.control)
    if a.left_motor is not None:
        cfg["outputs"]["left_motor_scale"] = a.left_motor
    if a.right_motor is not None:
        cfg["outputs"]["right_motor_scale"] = a.right_motor
    if a.arm:
        from control.dac import GP8413
        dac = GP8413()
    else:
        dac = DryRunDAC()
    out = Outputs(cfg, dac)
    if a.remote:
        pilot = RemotePilot(min(a.max_throttle, 1.0), min(a.max_steering, 1.0), a.max_run, a.watchdog)
    else:
        pilot = ManualPilot(a.throttle_step, a.steer_step, min(a.max_throttle, 1.0), min(a.max_steering, 1.0),
                            a.centre_rate, a.max_run, a.hold)

    log_path = Path(a.recordings) / time.strftime("manual_%H%M%S.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "w", newline="")
    log = csv.writer(fh)
    log.writerow(["t_s", "key", "throttle", "steering", "v_throttle", "v_steering", "note"])

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP, stop)          # ssh closed
    signal.signal(signal.SIGTERM, stop)

    fd = sys.stdin.fileno()
    old = None
    if not a.remote:
        import termios
        import tty
        old = termios.tcgetattr(fd)
    t0 = time.monotonic()
    try:
        out.safe()
        if a.connect:
            from bench import connect

            def send(throttle, steering, label):
                v_t, v_s = out.send(Command(throttle, steering, "manual"))
                print(f"  {label:44s} throttle {v_t:.2f} V, steering {v_s:.2f} V", flush=True)
            connect(send, cfg["sequence"])
        print(f"{'ARMED - DRIVING THE DAC' if a.arm else 'DRY RUN (DAC untouched)'}. "
              + ("Hold-to-move from the laptop window" if a.remote else
                 "W/S throttle, A/D turn, X centre, SPACE motors off, Q quit") +
              f". Motors off {a.max_run:g} s after the first W. Log {log_path}", flush=True)
        buf = ""
        if a.remote:
            while select.select([fd], [], [], 0)[0] and os.read(fd, 4096):
                pass                            # drop what queued up during the connect pulse
            t0 = time.monotonic()
        else:
            tty.setcbreak(fd)
        last, last_show, shown = time.monotonic(), 0.0, None
        while not pilot.quit:
            ready, _, _ = select.select([fd], [], [], 0.02)
            now = time.monotonic()
            key = ""
            if ready:
                data = os.read(fd, 4096).decode(errors="ignore")
                if not data:                    # stdin closed (ssh gone)
                    break
                if a.remote:
                    buf += data
                    *lines, buf = buf.split("\n")
                    for ln in lines:
                        pilot.line(ln, now - t0)
                    key = lines[-1].strip() if lines else ""
                else:
                    for k in data:
                        pilot.key(k, now - t0)
                        key = k
            if a.remote:
                pilot.update(now - t0)
            else:
                pilot.update(now - t0, now - last)
            last = now
            cmd = pilot.command()
            v_t, v_s = out.send(cmd)
            state = (round(cmd.throttle, 2), round(cmd.steering, 2), cmd.note)
            if (key and not a.remote) or state != shown:
                log.writerow([round(now - t0, 3), repr(key) if key else "", *state[:2],
                              round(v_t, 3), round(v_s, 3), cmd.note])
            if state != shown or now - last_show > 0.5:
                turn = "LEFT " if cmd.steering > 0.01 else "RIGHT" if cmd.steering < -0.01 else "     "
                print(f"\r  throttle {cmd.throttle:4.0%}   steering {cmd.steering:+.2f} {turn}"
                      f"  ({v_t:.2f} V / {v_s:.2f} V)  {cmd.note:24s}", end="", flush=True)
                shown, last_show = state, now
    except KeyboardInterrupt:
        pass
    finally:
        if old is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        out.safe()
        dac.close()
        fh.close()
        print(f"\nMotors off, steering centred. Log {log_path}")


if __name__ == "__main__":
    main()
