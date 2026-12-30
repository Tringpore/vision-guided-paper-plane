"""Bench check of the DAC -> transmitter wiring, before trusting pi/fly.py.

PROPELLERS OFF (or the plane held firmly) - these really drive the motors.

    python3 pi/dac_check.py --show                    # what fly.py would output, no I2C
    python3 pi/dac_check.py --throttle 0.2 --hold 1   # 20% throttle for 1 s, then zero
    python3 pi/dac_check.py --steering 0.5 --throttle 0.2 --hold 1
    python3 pi/dac_check.py --volts 0 1.0 --hold 2    # raw: channel 0 at 1.0 V for 2 s

Every run ends with zero throttle and centred steering. Use it to fill in the
NEEDS CHECKING items in docs/CONTROL.md: which channel is throttle, which way
the steering goes, and the stick voltages.
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from control.controller import Command, Outputs, load_control_config  # noqa: E402
from control.dac import MAX_V, DryRunDAC  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Bench-check the DAC outputs.")
    p.add_argument("--throttle", type=float, default=0.0, help="0..1")
    p.add_argument("--steering", type=float, default=0.0, help="-1..1 (+ = right motor faster)")
    p.add_argument("--volts", nargs=2, metavar=("CHANNEL", "V"), help="raw voltage on one channel")
    p.add_argument("--hold", type=float, default=1.0, help="seconds, then back to safe (max 3)")
    p.add_argument("--show", action="store_true", help="print the voltages only, no I2C")
    p.add_argument("--left-motor", type=float, metavar="SCALE",
                   help="left motor gets this fraction of its command (outputs.left_motor_scale), e.g. 0.75")
    p.add_argument("--right-motor", type=float, metavar="SCALE",
                   help="right motor gets this fraction of its command (outputs.right_motor_scale)")
    p.add_argument("--control", default=REPO / "config" / "control.json")
    a = p.parse_args()

    cfg = load_control_config(a.control)
    if a.left_motor is not None:
        cfg["outputs"]["left_motor_scale"] = a.left_motor
    if a.right_motor is not None:
        cfg["outputs"]["right_motor_scale"] = a.right_motor
    cmd = Command(min(max(a.throttle, 0.0), 1.0), min(max(a.steering, -1.0), 1.0), "bench")
    if a.show:
        out = Outputs(cfg, DryRunDAC())
        thr, steer = out.volts(cmd)
        o = cfg["outputs"]
        print(f"throttle {cmd.throttle:.2f} -> channel {o['throttle_channel']} {thr:.3f} V; "
              f"steering {cmd.steering:+.2f} -> channel {o['steering_channel']} {steer:.3f} V "
              f"(cap {MAX_V} V)")
        return

    from control.dac import GP8413
    dac = GP8413()
    out = Outputs(cfg, dac)
    hold = min(max(a.hold, 0.0), 3.0)                 # short bursts only (HARDWARE_NOTES)
    try:
        out.safe()
        time.sleep(0.5)                               # receiver sees zero throttle first
        if a.volts:
            ch, v = int(a.volts[0]), float(a.volts[1])
            code = dac.set_volts(ch, v)
            print(f"channel {ch}: {min(max(v, 0), MAX_V):.3f} V (code {code}) for {hold:.1f} s")
        else:
            thr, steer = out.send(cmd)
            print(f"throttle {cmd.throttle:.2f} = {thr:.3f} V, steering {cmd.steering:+.2f} = "
                  f"{steer:.3f} V, for {hold:.1f} s")
        time.sleep(hold)
    finally:
        out.safe()
        dac.close()
        print("back to zero throttle, centred steering")


if __name__ == "__main__":
    main()
