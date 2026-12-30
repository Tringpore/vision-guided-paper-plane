"""Bench tests of the plane's motors through the DAC (the transmitter sticks).

PROPELLERS OFF (or the plane held firmly) - these really drive the motors.

    python3 pi/bench.py off          # throttle off, steering centred (do this before plugging the battery in)
    python3 pi/bench.py connect      # connect pulse: off -> full -> off (the receiver needs it)
    python3 pi/bench.py throttle     # connect, then 0 -> 100% -> 0 in 5% steps: where do the motors start / stop?
    python3 pi/bench.py steering     # connect, then 30% with steering +0.4 / -0.4: which motor speeds up?

throttle and steering start with the connect pulse; --no-connect skips it
(receiver already connected). Uses config/control.json (throttle reversed:
3.3 V = off), so every run ends at throttle off, steering centred - also on
Ctrl+C. Bench results so far: docs/CONTROL.md (NEEDS CHECKING list).
For raw voltages or one fixed command, see pi/dac_check.py.
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from control.controller import Command, Outputs, load_control_config  # noqa: E402


def connect(send, seq):
    """off -> full -> off, then wait for the link (sequence.connect_pulse_s / connect_wait_s)."""
    pulse, wait = seq["connect_pulse_s"] or 1.0, seq["connect_wait_s"]
    send(0.0, 0.0, "connect: off"); time.sleep(pulse)
    send(1.0, 0.0, "connect: full"); time.sleep(pulse)
    send(0.0, 0.0, f"connect: off, waiting {wait:.0f} s for the link"); time.sleep(wait)


def throttle_test(send):
    print("UP - note when the motors START and when they stop getting faster:")
    for i in range(0, 21):
        send(i / 20, 0.0, f"{i * 5:3d}%"); time.sleep(0.5)
    print("DOWN - note when the motors STOP:")
    for i in range(20, -1, -1):
        send(i / 20, 0.0, f"{i * 5:3d}%"); time.sleep(0.5)


def steering_test(send):
    send(0.3, 0.0, "30%, centred (both motors the same?)"); time.sleep(2)
    send(0.3, 0.4, "steering +0.4: RIGHT motor should be faster"); time.sleep(2)
    send(0.3, 0.0, "centred"); time.sleep(1)
    send(0.3, -0.4, "steering -0.4: LEFT motor should be faster"); time.sleep(2)


def main():
    p = argparse.ArgumentParser(description="Bench tests of the motors through the DAC.")
    p.add_argument("test", choices=["off", "connect", "throttle", "steering"])
    p.add_argument("--no-connect", action="store_true", help="throttle / steering: skip the connect pulse")
    p.add_argument("--control", default=REPO / "config" / "control.json")
    a = p.parse_args()

    cfg = load_control_config(a.control)
    from control.dac import GP8413
    dac = GP8413()
    out = Outputs(cfg, dac)

    def send(throttle, steering, label):
        v_t, v_s = out.send(Command(throttle, steering, "bench"))
        print(f"  {label:44s} throttle {v_t:.2f} V, steering {v_s:.2f} V", flush=True)

    try:
        if a.test == "connect" or (a.test in ("throttle", "steering") and not a.no_connect):
            connect(send, cfg["sequence"])
        if a.test == "throttle":
            throttle_test(send)
        elif a.test == "steering":
            steering_test(send)
    finally:
        out.safe()
        dac.close()
        print("done: throttle off, steering centred")


if __name__ == "__main__":
    main()
