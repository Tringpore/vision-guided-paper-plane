"""Hold-to-move manual control of the plane from the laptop (W A S D in a window).

    python tools/pilot.py --control config/control_plane2.json             # dry run on the Pi
    python tools/pilot.py --arm --connect --control config/control_plane2.json

Opens a small window; click it so it has the keyboard. Keys:
    hold W      motors on at the throttle level (shown; 1-9, 0 set 10-90%, 100%)
    hold A / D  turn left / right by --steer (0.5); let go = straight
    let go of W motors off
    Q / Esc     quit (motors off). Closing the window or the window losing
                the keyboard (clicking elsewhere) also lets go of every key.

A terminal can't do this over ssh: it never says when a key is released and
only repeats the last key. A window gets real key-down / key-up events, so
W + A held together work. It starts pi/manual.py --remote on the Pi over ssh
and sends "throttle steering" ~25 times a second; the Pi cuts the motors if
those stop for 0.3 s (wifi drop, laptop asleep) and after --max-run seconds
(15) from the first W. Paths in --control are on the Pi (~/yolo_test).
"""

import argparse
import queue
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SEND_S = 0.04           # how often the stick positions go to the Pi
RELEASE_S = 0.05        # a release followed by a press within this is the keyboard's auto-repeat


class Keys:
    """Which keys are held, with the keyboard's auto-repeat (release + press pairs) filtered out."""

    def __init__(self):
        self.held = set()
        self.pending = {}               # key -> time of a release not yet confirmed

    def press(self, k, t):
        self.pending.pop(k, None)
        self.held.add(k)

    def release(self, k, t):
        if k in self.held:
            self.pending[k] = t

    def settle(self, t):
        for k, t_rel in list(self.pending.items()):
            if t - t_rel >= RELEASE_S:
                self.held.discard(k)
                del self.pending[k]

    def clear(self):
        self.held.clear()
        self.pending.clear()


class Sticks:
    """Held keys -> (throttle, steering). + steering = right motor faster = turns left."""

    def __init__(self, level=1.0, steer=0.5):
        self.level, self.steer = level, steer

    def key_down(self, k):
        if k in "1234567890" and len(k) == 1:
            self.level = 1.0 if k == "0" else int(k) / 10

    def command(self, held):
        throttle = self.level if "w" in held else 0.0
        steering = (self.steer if "a" in held else 0.0) - (self.steer if "d" in held else 0.0)
        return throttle, steering


def remote_command(a):
    args = ["--remote", "--max-run", str(a.max_run), "--max-steering", str(a.max_steering),
            "--watchdog", str(a.watchdog)]
    if a.arm:
        args.append("--arm")
    if a.connect:
        args.append("--connect")
    if a.control:
        args += ["--control", a.control]
    if a.left_motor is not None:
        args += ["--left-motor", str(a.left_motor)]
    if a.right_motor is not None:
        args += ["--right-motor", str(a.right_motor)]
    if a.local:                         # testing: run the Pi side here, always dry
        return [sys.executable, "-u", str(REPO / "pi" / "manual.py"),
                *[x for x in args if x not in ("--arm",)],
                "--recordings", str(Path(a.local))]
    return ["ssh", a.host, "cd ~/yolo_test && .venv-cam/bin/python -u pi/manual.py " + shlex.join(args)]


class App:
    def __init__(self, a):
        import tkinter as tk
        self.tk = tk
        self.keys, self.sticks = Keys(), Sticks(a.throttle, a.steer)
        self.proc = subprocess.Popen(remote_command(a), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.lines = queue.Queue()
        threading.Thread(target=self.read_pi, daemon=True).start()
        self.sent = (0.0, 0.0)
        self.closing = False

        self.root = tk.Tk()
        self.root.title("plane pilot - hold W to fly")
        self.big = tk.Label(self.root, font=("Helvetica", 28, "bold"), width=24)
        self.big.pack(padx=20, pady=(20, 6))
        self.info = tk.Label(self.root, font=("Helvetica", 12), justify="left",
                             text="hold W = motors on, A / D = turn, 1-9 / 0 = throttle level, Q = quit\n"
                                  "click here first so this window has the keyboard")
        self.info.pack(padx=20)
        self.pi = tk.Label(self.root, font=("Courier", 11), justify="left", anchor="w", width=90)
        self.pi.pack(padx=20, pady=(10, 20))
        self.root.bind("<KeyPress>", self.on_press)
        self.root.bind("<KeyRelease>", self.on_release)
        self.root.bind("<FocusOut>", lambda e: self.keys.clear())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.after(int(SEND_S * 1000), self.tick)

    def read_pi(self):
        for chunk in iter(lambda: self.proc.stdout.readline(), ""):
            for part in chunk.replace("\r", "\n").split("\n"):
                if part.strip():
                    self.lines.put(part.strip())
        self.lines.put("(connection to the Pi closed)")

    def on_press(self, e):
        k = e.keysym.lower()
        if k in ("q", "escape"):
            self.quit()
            return
        if k not in self.keys.held:
            self.sticks.key_down(k)
        self.keys.press(k, time.monotonic())

    def on_release(self, e):
        self.keys.release(e.keysym.lower(), time.monotonic())

    def send(self, line):
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError):
            pass

    def tick(self):
        if self.closing:
            return
        self.keys.settle(time.monotonic())
        thr, steer = self.sticks.command(self.keys.held)
        self.send(f"{thr:.3f} {steer:.3f}")
        self.sent = (thr, steer)
        turn = "LEFT" if steer > 0 else "RIGHT" if steer < 0 else "straight"
        self.big.config(text=f"{'MOTORS ' + format(thr, '.0%') if thr else 'motors off'}  |  {turn}",
                        fg="red" if thr else "gray30")
        self.info.config(text=f"throttle level {self.sticks.level:.0%} (keys 1-9, 0)   turn {self.sticks.steer:g}\n"
                              "hold W = motors on, A / D = turn, Q = quit")
        last = None
        while not self.lines.empty():
            last = self.lines.get()
            if not last.startswith("throttle"):
                print("Pi:", last, flush=True)
        if last:
            self.pi.config(text="Pi: " + last[:88])
        if self.proc.poll() is not None and self.lines.empty():
            self.big.config(text="Pi side stopped", fg="red")
        self.root.after(int(SEND_S * 1000), self.tick)

    def quit(self):
        if self.closing:
            return
        self.closing = True
        self.keys.clear()
        self.send("0 0")
        self.send("q")
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except (subprocess.TimeoutExpired, OSError, ValueError):
            self.proc.terminate()
        while not self.lines.empty():
            print("Pi:", self.lines.get(), flush=True)
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    p = argparse.ArgumentParser(description="Hold-to-move manual control (W A S D window on the laptop).")
    p.add_argument("--host", default="pi5")
    p.add_argument("--arm", action="store_true", help="drive the DAC for real (default: dry run)")
    p.add_argument("--connect", action="store_true", help="connect pulse first (on the Pi)")
    p.add_argument("--control", help="control file on the Pi, e.g. config/control_plane2.json")
    p.add_argument("--left-motor", type=float, metavar="SCALE")
    p.add_argument("--right-motor", type=float, metavar="SCALE")
    p.add_argument("--throttle", type=float, default=1.0, help="throttle while W is held (keys 1-9, 0 change it)")
    p.add_argument("--steer", type=float, default=0.5, help="steering while A / D is held")
    p.add_argument("--max-steering", type=float, default=0.7)
    p.add_argument("--max-run", type=float, default=15.0)
    p.add_argument("--watchdog", type=float, default=0.3)
    p.add_argument("--local", metavar="DIR", help=argparse.SUPPRESS)    # testing: Pi side here, dry
    a = p.parse_args()
    print(("ARMED" if a.arm else "DRY RUN") + ": starting the Pi side ...", flush=True)
    App(a).run()


if __name__ == "__main__":
    main()
