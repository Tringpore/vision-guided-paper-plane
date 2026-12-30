"""Turn the tracker's output into throttle and steering, and those into DAC voltages.

Three parts, kept separate so each can be checked on its own:

  Guidance     tracker state -> (throttle, steering) in normalised units.
               Same law as the plane simulator (RIC_plane_sim/planesim.py,
               design E gains): keep the plane on the line from the camera to
               the target. Sideways error -> differential thrust; height
               error -> collective throttle around the trim throttle.
  FlightPlan   when to do what: arm at zero throttle, spin up shortly before
               release, guide, then cut. Follows the rules in
               RIC_plane_sim/HARDWARE_NOTES.md (receiver cuts out after ~12 s
               at full throttle; spin up 2-3 s before release).
  Outputs      normalised commands -> joystick voltages on the DAC.

Every setting marked NEEDS CHECKING in DEFAULTS is an assumption about the
hardware that hasn't been verified - see docs/CONTROL.md.
"""

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

DEFAULTS = {
    "camera": {
        # Pixels -> angles. pi5 has the standard Camera Module 3 (~66 deg
        # across): ~1770 px at 2304 px wide (set at the venue, 7 Nov 2026).
        # The Wide module (~102 deg) would be ~933 px. NEEDS CHECKING: replace
        # with a checkerboard calibration (tools/calibrate_camera.py).
        "focal_px": 1770.0,
        "width": 2304,
        "height": 1296,
        # Image row of the horizon (where a level floor meets the far
        # distance), for the runway lift-off check. null = the picture's
        # centre row (a level camera). Venue, 7 Nov 2026: ~695 (the camera
        # tilts slightly up), which made lift-off show ~0.5 s late. Click the
        # far floor line in tools/pi_view.py; fly.py --horizon-y. 695 since
        # 13 Nov 2026: the thrown planes lay on the floor at y 697-702; it
        # also turns on the throw-in landed check (sequence.landed_widths).
        # NEEDS CHECKING whenever the camera is moved.
        "horizon_y": 695.0,
    },
    "plane": {
        # Range from apparent size: range = focal_px * span_m / width_px.
        # The plane flown at the venue (7 Nov 2026): 0.22 m (was design E's
        # 0.60, which put every range at the 15 m cap).
        "span_m": 0.22,
        "min_range_m": 0.3,
        "max_range_m": 15.0,
        # Range can't grow faster than the plane flies. Far away only motion
        # updates the track (no width), so the width-based range drifts up -
        # in a flight02 replay it hit 15 m within 2 s. Cap: range at release
        # + max speed x time since release. NEEDS CHECKING (both values).
        "release_range_m": 1.0,
        # The same for a runway start (sequence.launch "runway"): where the
        # plane sits on the floor. NEEDS CHECKING.
        "runway_range_m": 1.0,
        "max_speed_mps": 8.0,
        # How fast the range grows after release (the plane flies away from
        # the camera): adds range_rate x angle-off-the-line to the error rates
        # (TUNING: tools/sim_flight.py, 6 Nov 2026). NEEDS CHECKING: the
        # plane's real cruise speed.
        "cruise_speed_mps": 5.0,
        # Banking: the wings tilt in the picture by the roll angle, and the
        # tracker's width is their horizontal extent, so it shrinks as
        # cos(roll) and the range jumps away (fly_182024, 16 Nov 2026: 4.5 ->
        # 15 m in under 1 s in a hard left bank, a few metres away). When the
        # tracker reports roll, divide the width by cos(roll), with the roll
        # capped at this (60 = at most 2x wider). 0 = off. fly.py --roll-range.
        "roll_range_max_deg": 0.0,
        # Largest change in the measured range per second (m/s). The plane
        # flies < ~6-8 m/s, and only the part along the line of sight changes
        # the range, so a width drop that moves the range 9.5 -> 15 m in two
        # frames (fly_182709) is the measurement, not the plane. Each colour /
        # learned range may move at most this x the time since the last one.
        # 0 = off. fly.py --max-range-rate.
        "max_range_rate_mps": 0.0,
    },
    "guidance": {
        # Simulator gains for design E (results/measured/reference_E_F.json):
        # errors in metres, rates in m/s.
        "kp_y": 0.4,
        "kd_y": 2.0,
        "kp_z": 3.0,
        "kd_z": 1.5,
        # Integral gains (24 Nov 2026; 0 = off, plain PD as before): steering
        # per metre-second the plane has spent off the line sideways (ki_y),
        # throttle per metre-second above/below it (ki_z). They take out a
        # steady offset the PD leaves (a plane trimmed to turn, a steady
        # crosswind, a trim_throttle that's a little off). The sum is only
        # built on real fixes (tracking, not coasting or lost) in the guide
        # phase, and anti-windup keeps it in check: the I term is clamped to
        # +/- i_limit_y (steering) / i_limit_z (throttle), and it stops
        # growing while the command is already at its limit in that direction.
        # fly.py --ki-y / --ki-z / --i-limit-y / --i-limit-z.
        "ki_y": 0.0,
        "ki_z": 0.0,
        "i_limit_y": 0.1,
        "i_limit_z": 0.15,
        # Throttle that flies the plane along the line with no error (sim
        # "u0"), and the lowest throttle guidance may ask for (sim 'floor'
        # mode: never below level-flight throttle). NEEDS CHECKING per design
        # (summary lists 60-80% level-flight throttle).
        "trim_throttle": 0.80,
        "min_throttle": 0.73,
        # Highest throttle guidance may ask for (fly.py --max-throttle). 1.0 =
        # full. 19 Nov 2026, 40 cm plane: with min 0.3 the throttle swung
        # between 0.3 and 1.0 about half the time each, and every full-power
        # burst carried the plane ~1 m back above the target line. Only
        # guidance: the settle time, lost grace and launch keep their own.
        "max_throttle": 1.0,
        # Aim ahead by the loop delay: camera->tracker (~47 ms measured on the
        # Pi) + DAC + transmitter + motor response. NEEDS CHECKING (only the
        # first part is measured).
        "latency_s": 0.07,
        # Smooth the error rates (the kd terms) with this time constant (s).
        # When only motion holds the track the positions are noisier, and the
        # raw rates flipped steering between -0.4 and +0.4 frame to frame
        # (fly_204934). 0 = off.
        "rate_smooth_s": 0.15,
        # Largest steering command guidance may give (1 = full stick). At
        # full stick and full throttle on the floor the plane ground-looped
        # and flipped (fly_202516, 7 Nov 2026); guidance now only runs in the
        # air. 0.4 together with the motor trim left no room to turn left
        # (fly_210210, crashed), so 0.7.
        "max_steering": 0.7,
        # Bank-angle limit. Guidance alone doesn't look at the bank: in
        # fly_182024 (16 Nov 2026) it held +0.4 (left turn) for a whole second
        # while the plane banked further and further left, rolled past
        # vertical and spiralled into the floor. When the tracker reports roll
        # (both wings seen) and the plane is banked more than bank_limit_deg
        # either way, bank_level_per_deg of steering per degree past the limit
        # is added towards level (after max_steering, and capped by it
        # again): a turn into the bank eases off, and max_steering /
        # bank_level_per_deg degrees past the limit it is reversed. Signs:
        # roll > 0 = right wing lower in the picture = banked right; steering
        # > 0 (right motor faster) turns left, so levelling a left bank (roll
        # < 0) takes steering < 0. Roll unknown (None): no change. 0 = off.
        # In that flight the tracker lost the wing pair before the bank passed
        # ~10 deg, so this alone would not have acted (see hold_frames).
        # fly.py --bank-limit, --bank-level.
        "bank_limit_deg": 0.0,
        "bank_level_per_deg": 0.02,
        # Steering-hold limit, for when the bank can't be seen: after
        # hold_frames guidance frames in a row at max_steering in the same
        # direction, steering is centred for rest_frames, then guidance steers
        # again. 16 Nov 2026: both throw-ins rolled past vertical while held at
        # the cap, and the tracker lost the wing pair (so had no roll) as soon
        # as the bank passed ~10 deg: fly_182024 at +0.4 from frame 162 (roll
        # -10 deg at 174, -44 at 180, -97 at 189), fly_182709 at +0.25 from 103
        # (-12 at 111, -50 at 117, -95 at 123); roll measured in the full-size
        # frames. Applies whatever the roll (the tracker's roll stays at its
        # last reading for ~10 frames after the pair is lost). 0 = off.
        # fly.py --hold-frames, --rest-frames.
        "hold_frames": 0,
        "rest_frames": 6,
        # Throttle while the plane is lost: the tracker has nothing, or only a
        # prediction that has left the picture. 0 = motors off (7 Nov 2026:
        # holding 80% blind for 3 s after a plane rolled out of view).
        "lost_throttle": 0.0,
        # Grace period (s) before lost_throttle: for this long after the
        # tracker last saw the plane in the picture, keep the motors at
        # lost_grace_throttle (steering centred) so the plane keeps flying
        # and can be found again. 0 = off (motors go straight to
        # lost_throttle). fly_123541 (17 Nov 2026): a far, edge-on plane was
        # lost against a dark balcony while flying well; motors off after
        # 0.5 s of coasting and it glided down short of the target.
        # fly.py --lost-grace, --lost-grace-throttle.
        "lost_grace_s": 0.0,
        "lost_grace_throttle": 1.0,
    },
    # Launcher servo on the Pi 5's hardware PWM (control/servo.py, pi/servo.py).
    # fly.py --servo-pin sets servo_pin (and with --launch throw releases it at
    # the release moment, only with --arm). Angles and pulses as the MG946R in
    # the ESP32 test sketch (0 deg = hold, 180 deg = release).
    "launcher": {
        "servo_pin": None,
        "hold_deg": 0.0,
        "release_deg": 180.0,
        "min_us": 500,
        "max_us": 2400,
        "button_pin": 16,
        # The launcher's servo is a continuous-rotation (360 deg) MG996R (24 Nov
        # 2026): release = spin at spin_us for spin_s, then stop_us; hold = stop.
        # Bench-tested: +1.1 s (2000 us) opens the latch, -0.95 s (1000 us)
        # resets it; reset_after_s after each release it resets by itself.
        # fly.py --servo-positional / pi/servo.py --positional for a 180 deg one.
        "continuous": True,
        "stop_us": 1500,
        "spin_us": 2000,
        "spin_s": 1.1,
        "rewind_s": 0.95,
        "reset_after_s": 3.0,
    },
    "sequence": {
        # The plane's receiver only connects after the throttle goes off ->
        # full -> off (bench, 6 Nov 2026). connect_pulse_s > 0 does that first:
        # off for this long, full for this long, then off for connect_wait_s
        # while the link comes up. 0 = no pulse (fly.py --release-at replays).
        "connect_pulse_s": 1.0,
        "connect_wait_s": 3.0,
        "arm_s": 1.0,            # zero throttle first (receiver arming)
        # "throw": spin up while held, release, guide. "runway": the plane
        # rolls along the floor as soon as the motors start (release = motors
        # on, no spin-up), full throttle and centred steering until it lifts
        # off, then guide. "throw_in": motors at throw_in_throttle as soon as
        # they start (steering centred) while the plane is thrown into view
        # from outside the picture; guidance starts once the tracker has held
        # it (colour or learned) for throw_in_frames frames in a row, after
        # first not seeing it. Not seen within throw_in_max_s: motors off.
        # fly.py --launch overrides it.
        "launch": "throw",
        "throw_in_throttle": 0.8,
        "throw_in_frames": 3,
        "throw_in_max_s": 6.0,
        # After the throw-in handover: steering centred for this long, at the
        # same throttle as while held (throw_in_throttle, so the power doesn't
        # drop at the release: 23 Nov 2026 the plane dived at a lower settle
        # throttle), so the plane settles before guidance steers (13 Nov 2026:
        # the first throws sank, with guidance at minimum throttle and steering
        # hard straight after release). 0 = guide at once.
        "throw_in_settle_s": 0.5,
        # Landed: after a throw-in, the plane is on the floor when it sits at
        # the floor line for landed_frames frames in a row: its centre within
        # landed_widths of its own width above camera.horizon_y (the camera
        # stands on the floor, so the floor at any range is at the horizon
        # row). Then motors off for good. 13 Nov 2026 (fly_163211,
        # fly_163357): both throws came down within ~0.7 s, at y 697-702 with
        # horizon ~695; one ran full throttle with steering 0.4 on the floor
        # to the end, the other guided a coasting prediction down "through"
        # the floor. Off while camera.horizon_y is null.
        # Only frames where the plane is SEEN (tracker status "tracking")
        # count; predicted ("coasting") and lost frames neither count nor
        # reset the count. 20 Nov 2026 (fly_151240, fly_152956): the tracker
        # lost a far, banked plane and its prediction drifted down to the floor
        # line while the plane flew on beside the target - motors were cut
        # 0.1 s before fly_152956 passed 35 px from it.
        "landed_widths": 0.3,
        "landed_frames": 2,
        "spinup_s": 2.5,         # throw: motors at launch throttle before release
        # Throw (launcher servo): after the release, full throttle with steering
        # centred for this long before guidance steers (like throw_in_settle_s;
        # fly.py --settle sets both). 0 = guide at once.
        "throw_settle_s": 0.0,
        # Throw: motors off if the tracker hasn't held the plane within this
        # long of the release (fly.py --find-within). 0 = off.
        "release_find_s": 0.0,
        # Throw: the launcher fires this long AFTER the release moment (continuous servo: 1.1 s).
        # Until then the plane is still held: launch throttle, steering centred. The clocks that
        # need the plane in flight (find-within, lost grace, settle, flight_s) start when it ends.
        # 0 = off.
        "release_delay_s": 0.0,
        "launch_throttle": 1.0,
        "flight_s": 4.5,         # after guidance starts: cut to zero (flight is ~2 s to the target)
        "max_run_s": 8.0,        # hard limit since the motors started, well under the ~12 s cut-out
        # Runway: lift-off = the plane is this many of its own widths above
        # where the floor would be at its range (the floor's image position is
        # taken from where the plane sat, scaled with its width as it rolls
        # away), after at least roll_min_s. Not lifted off by roll_max_s: the
        # run ends, motors off (guiding on the floor flipped the plane,
        # fly_202516). NEEDS CHECKING (all three) against a filmed takeoff.
        "liftoff_widths": 0.5,
        "roll_min_s": 0.3,
        "roll_max_s": 1.5,
        # Keep-straight steering on the floor roll: guidance's steering, capped
        # at this (0 = off, centred as before). Plane 2's rolls always ended
        # curving left and it lifted off already heading away from the line
        # (fly_220859, fly_221010); full stick on the floor flipped plane 1
        # (fly_202516), so keep it small. fly.py --roll-steering.
        "roll_steering": 0.0,
    },
    "outputs": {
        # DAC channel 0 -> left stick (throttle), channel 1 -> right stick
        # (differential steering) - confirmed by the team (6 Nov 2026).
        # Steering centre / span voltages are still assumed.
        "throttle_channel": 0,
        "steering_channel": 1,
        # The throttle is reversed: higher voltage = less throttle (found on
        # the bench, 6 Nov 2026 - 0 V kept the motors running, 3.3 V stops them).
        "throttle_v_zero": 3.3,     # off
        "throttle_v_full": 0.0,     # full
        "steering_v_centre": 1.65,  # stick centred. NEEDS CHECKING
        "steering_v_span": 1.65,    # full deflection = centre +/- this. NEEDS CHECKING
        # +1: positive steering (right motor faster -> turns left) moves the
        # stick towards higher voltage. -1 if the transmitter is the other way.
        # +1 on the bench (6 Nov 2026); -1 at the venue (7 Nov 2026: +1 sped
        # up the left motor). Recheck with pi/dac_check.py each session.
        "steering_sign": -1,
        # Stick deflection per unit of differential command (sim du; uL/uR =
        # throttle -/+ du/2). A guess (6 Nov 2026): 1 = full stick for the
        # largest du guidance gives. The direction is confirmed on the bench;
        # the size isn't measured (it depends on how the transmitter mixes the
        # right stick into the two motors). Check it in the first flight logs.
        "steering_gain": 1.0,
        # Per-motor strength trim: each motor gets this fraction of what it
        # would get, before the commands go to the sticks. 7 Nov 2026: the
        # right motor is stronger (the plane drifts left with steering
        # centred). The motors are driven through the transmitter's throttle
        # and steering sticks, so this uses the same left/right split as the
        # simulator (left = throttle - steering/2, right = throttle +
        # steering/2); how the transmitter really mixes is NEEDS CHECKING 4.
        # Only on the floor roll, bench checks and pi/manual.py: in the air 0.62 acted as
        # a constant 38% right turn at full throttle and cancelled guidance's
        # left turn - fly_210210 flew 8 m off the line and crashed.
        "left_motor_scale": 1.0,
        "right_motor_scale": 1.0,
    },
}


def load_control_config(path=None):
    """Defaults, overridden by the file's values. Keys starting with _ are notes.

    "_extends": "control.json" (relative to the file) loads that file first,
    so a per-plane file (control_stock.json, control_custom.json) only lists
    what differs from the shared settings.
    """
    cfg = copy.deepcopy(DEFAULTS)
    if path is None or not Path(path).exists():
        return cfg
    data = json.loads(Path(path).read_text())
    if data.get("_extends"):
        cfg = load_control_config(Path(path).parent / data["_extends"])
    for section, values in data.items():
        if not section.startswith("_"):
            cfg.setdefault(section, {}).update(values)
    return cfg


@dataclass
class Command:
    """One frame's output, normalised. throttle 0..1, steering -1..1."""
    throttle: float
    steering: float
    phase: str
    note: str = ""
    errors: dict = field(default_factory=dict)    # ye, ze (m), rates, range - for logging


# ---- guidance ----

class Guidance:
    """Line-of-sight guidance, as in the simulator (planesim.simulate)."""

    def __init__(self, cfg):
        self.cam, self.plane, self.g = cfg["camera"], cfg["plane"], cfg["guidance"]
        self.start_range = self.plane["release_range_m"]     # runway: runway_range_m
        self.rates = None               # (t_flight, ye_rate, ze_rate) after smoothing
        self.measured = None            # (t_flight, range) from the last colour / learned width
        self.held = (0, 0)              # (direction, frames in a row) at max_steering; hold_frames
        self.resting = 0                # frames of centred steering still to come; rest_frames
        self.iy = 0.0                   # integral of ye (m s), for ki_y
        self.iz = 0.0                   # integral of ze (m s), for ki_z
        self.i_t = None                 # t_flight of the last integration step

    def range_m(self, s, t_flight=None):
        """Distance to the plane (m) from its apparent width, clamped to a sane range.

        t_flight: seconds since release. When given, the range is also capped at
        start_range + max_speed_mps * t_flight - the plane can't be further
        than it could have flown (far away the width estimate drifts up).
        Optional (plane settings, off by default): the width is corrected for
        the tracker's roll (roll_range_max_deg), and each measured range may
        move at most max_range_rate_mps x the time since the last one.
        """
        p = self.plane
        width = s.width or 0.0
        cap = p.get("roll_range_max_deg", 0.0)
        if cap > 0 and getattr(s, "roll", None) is not None:
            # banked: the wing line tilts by roll, its horizontal extent shrinks as cos(roll)
            width /= math.cos(math.radians(min(abs(s.roll), min(cap, 89.0))))
        rng = self.cam["focal_px"] * p["span_m"] / max(width, 1.0)
        rng = min(max(rng, p["min_range_m"]), p["max_range_m"])
        if t_flight is not None and s.cue in ("colour", "learned"):
            rate = p.get("max_range_rate_mps", 0.0)
            if rate > 0 and self.measured is not None:
                t0, r0 = self.measured
                step = rate * max(t_flight - t0, 0.0)
                rng = min(max(rng, r0 - step), r0 + step)
            self.measured = (t_flight, rng)
        elif t_flight is not None and self.measured is not None:
            # Motion / coasting: the tracker's width isn't measured, and its
            # width rate carries on - in fly_204934 it shrank to 4 px (range
            # pinned at the cap). Go on from the last measured range instead,
            # flying away at cruise speed.
            t0, r0 = self.measured
            rng = min(r0 + p["cruise_speed_mps"] * max(t_flight - t0, 0.0), p["max_range_m"])
        if t_flight is not None:
            rng = min(rng, self.start_range + p["max_speed_mps"] * max(t_flight, 0.0))
        return rng

    def errors(self, s, target_px, t_flight=None):
        """Sideways / vertical distance (m) from the camera->target line, and their rates.

        s: TrackState. target_px: (x, y) of the target in the image.
        t_flight: seconds since release (caps the range, see range_m).
        Image x grows right, y grows down; ye > 0 = plane right of the line,
        ze > 0 = plane above it (same signs as the simulator).
        The rates are d/dt of range x angle: range x angular rate, plus (after
        release) range rate x angle - a plane flying straight away from the
        camera drifts off the line in metres even when its angle stays put.
        """
        f = self.cam["focal_px"]
        cx, cy = self.cam["width"] / 2, self.cam["height"] / 2
        lat = self.g["latency_s"]
        x, y = s.x + s.vx * lat, s.y + s.vy * lat         # where it will be when the command acts
        rng = self.range_m(s, t_flight)
        rng_rate = self.plane["cruise_speed_mps"] if t_flight is not None else 0.0
        tx, ty = target_px
        az, az_t = math.atan((x - cx) / f), math.atan((tx - cx) / f)
        el, el_t = math.atan(-(y - cy) / f), math.atan(-(ty - cy) / f)
        return {
            "ye": rng * (az - az_t), "ze": rng * (el - el_t),
            "ye_rate": rng * s.vx / f + rng_rate * (az - az_t),
            "ze_rate": -rng * s.vy / f + rng_rate * (el - el_t),
            "range": rng,
        }

    def _integrate(self, e, s, t_flight, du_pd, uc_pd, top):
        """Add this frame's errors to the integrals (anti-windup: clamp, and no growth
        while the command is at its limit in the same direction). Real fixes only."""
        g = self.g
        ki_y, ki_z = g.get("ki_y", 0.0), g.get("ki_z", 0.0)
        if (ki_y <= 0 and ki_z <= 0) or t_flight is None:
            return
        dt = 0.0 if self.i_t is None else min(max(t_flight - self.i_t, 0.0), 0.1)   # gaps count 0.1 s at most
        self.i_t = t_flight
        if dt <= 0 or s.status != "tracking":
            return
        cap = g.get("max_steering", 1.0) or 1.0
        if ki_y > 0:
            lim = g.get("i_limit_y", 0.1) / ki_y
            du = du_pd + ki_y * self.iy
            if not ((du >= cap and e["ye"] > 0) or (du <= -cap and e["ye"] < 0)):
                self.iy = min(max(self.iy + e["ye"] * dt, -lim), lim)
        if ki_z > 0:
            lim = g.get("i_limit_z", 0.15) / ki_z
            uc = uc_pd - ki_z * self.iz
            # ze > 0 (too high) wants less throttle: stop at min_throttle; ze < 0 stops at the top
            if not ((uc <= g["min_throttle"] and e["ze"] > 0) or (uc >= top and e["ze"] < 0)):
                self.iz = min(max(self.iz + e["ze"] * dt, -lim), lim)

    def command(self, s, target_px, t_flight=None, integrate=True):
        """(throttle, steering, errors). steering = sim du: + = right motor faster.
        integrate=False: use the integrals but don't add to them (runway roll)."""
        g = self.g
        e = self.errors(s, target_px, t_flight)
        tau = g.get("rate_smooth_s", 0.0)
        if tau > 0 and t_flight is not None:
            if self.rates is not None and t_flight > self.rates[0]:
                a = (t_flight - self.rates[0]) / (tau + t_flight - self.rates[0])
                e["ye_rate"] = self.rates[1] + a * (e["ye_rate"] - self.rates[1])
                e["ze_rate"] = self.rates[2] + a * (e["ze_rate"] - self.rates[2])
            self.rates = (t_flight, e["ye_rate"], e["ze_rate"])
        du_pd = g["kp_y"] * e["ye"] + g["kd_y"] * e["ye_rate"]
        uc_pd = g["trim_throttle"] - (g["kp_z"] * e["ze"] + g["kd_z"] * e["ze_rate"])
        top = min(max(g.get("max_throttle", 1.0), g["min_throttle"]), 1.0)
        if integrate:
            self._integrate(e, s, t_flight, du_pd, uc_pd, top)
        e["i_steer"] = g.get("ki_y", 0.0) * self.iy        # the I terms, for the log
        e["i_throttle"] = -g.get("ki_z", 0.0) * self.iz
        du = du_pd + e["i_steer"]
        uc = uc_pd + e["i_throttle"]
        throttle = min(max(uc, g["min_throttle"]), top)
        return throttle, min(max(du, -1.0), 1.0), e

    def limit_hold(self, steering):
        """Steering after the steering-hold limit (guidance.hold_frames; see DEFAULTS).

        Call once per guidance frame, with steering already within max_steering
        (0 for a frame guidance doesn't steer, which breaks a run at the cap).
        """
        g = self.g
        n = g.get("hold_frames", 0)
        if n <= 0:
            return steering
        if self.resting > 0:
            self.resting -= 1
            return 0.0
        at_cap = g["max_steering"] > 0 and abs(steering) >= g["max_steering"] - 1e-9
        d = (1 if steering > 0 else -1) if at_cap else 0
        count = self.held[1] + 1 if (d and d == self.held[0]) else (1 if d else 0)
        self.held = (d, count)
        if count > n:
            self.held, self.resting = (0, 0), max(int(g.get("rest_frames", 6)), 1) - 1
            return 0.0
        return steering

    def limit_bank(self, steering, roll):
        """Steering after the bank-angle limit (guidance.bank_limit_deg; see DEFAULTS).

        roll: the tracker's roll (deg, > 0 = banked right), or None when unknown.
        Past the limit, adds bank_level_per_deg per degree towards level: > 0
        (turn left) for a right bank, < 0 for a left bank. Result within
        +/- max_steering. Off (limit 0) or roll unknown: steering unchanged.
        """
        g = self.g
        limit = g.get("bank_limit_deg", 0.0)
        if limit <= 0 or roll is None or abs(roll) <= limit:
            return steering
        level = g.get("bank_level_per_deg", 0.02) * (roll - math.copysign(limit, roll))
        cap = g["max_steering"]
        return min(max(steering + level, -cap), cap)


# ---- flight sequence ----

class FlightPlan:
    """Decides the command for each frame from the time and the tracker.

    Times are seconds since the first step. Throw: release at connect + arm_s
    + spinup_s, when the launcher should fire (on_release hook) and guidance
    starts. Runway: release = motors on (connect + arm_s), then the "roll"
    phase until lift-off, then guidance.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.seq = cfg["sequence"]
        self.runway = self.seq.get("launch", "throw") == "runway"
        self.throw_in = self.seq.get("launch", "throw") == "throw_in"
        self.guidance = Guidance(cfg)
        if self.runway:
            self.guidance.start_range = cfg["plane"]["runway_range_m"]
        self.t0 = None
        self.released = False
        self.on_release = None          # called once at release time (launcher servo goes here)
        self.on_floor = None            # runway: (y, width) of the plane sitting on the floor
        self.guide_t = None             # when guidance started (s since start)
        self.ended = None               # note, once the run has ended early (motors off for good)
        self.absent = False             # throw_in: the plane has been out of view since the motors started
        self.entered = 0                # throw_in: frames in a row it has been held since
        self.on_floor_frames = 0        # throw_in: frames in a row at the floor line (landed)
        self.last_seen = None           # when guidance last saw the plane (tracking, not coasting; lost_grace_s)
        self.seen_after_release = False # throw: the tracker has held the plane since the release (release_find_s)
        self.release_now_t = None       # throw: release time set by trigger_release (pushbutton)

    @property
    def connect_t(self):
        """Seconds the connect pulse takes before arming starts (0 without one)."""
        p = self.seq.get("connect_pulse_s", 0.0)
        return 2 * p + self.seq.get("connect_wait_s", 0.0) if p > 0 else 0.0

    @property
    def release_t(self):
        if self.release_now_t is not None:
            return self.release_now_t
        spin = 0.0 if (self.runway or self.throw_in) else self.seq["spinup_s"]
        return self.connect_t + self.seq["arm_s"] + spin

    @property
    def launch_t(self):
        """When the plane actually leaves the launcher: the release moment + sequence.release_delay_s
        (throw only). Everything after the release is timed from here."""
        if self.runway or self.throw_in:
            return self.release_t
        return self.release_t + self.seq.get("release_delay_s", 0.0)

    def trigger_release(self, el):
        """Throw: release now (a pushbutton, fly.py --button-pin) instead of after spinup_s.
        Only while the motors are spinning up with the plane held; returns whether it took."""
        if self.runway or self.throw_in or self.released or el < self.connect_t + self.seq["arm_s"]:
            return False
        self.release_now_t = el
        return True

    def lifted_off(self, s, roll_t):
        """Runway: is the plane off the floor? (see sequence.liftoff_widths)"""
        q = self.seq
        if roll_t < q["roll_min_s"] or self.on_floor is None or s.status == "searching" or not s.width:
            return False
        y0, w0 = self.on_floor
        cam = self.cfg["camera"]
        cy = cam["height"] / 2 if cam.get("horizon_y") is None else cam["horizon_y"]
        floor_y = cy + (y0 - cy) * s.width / w0          # floor at the plane's range now
        return floor_y - s.y >= q["liftoff_widths"] * s.width

    def at_floor_line(self, s):
        """Throw-in: is the plane SEEN at the floor line? (sequence.landed_widths)

        True / False for a frame where the tracker found the plane; None when it
        only predicted it (coasting) or lost it - those frames say nothing about
        where the plane is, so they don't count towards landed_frames."""
        h = self.cfg["camera"].get("horizon_y")
        if h is None:
            return False
        if s.status != "tracking" or s.y is None:
            return None
        w = s.width or 0.0
        return s.y >= h - self.seq.get("landed_widths", 0.3) * w

    def off_picture(self, s):
        """The tracker is only predicting, and the prediction has left the picture."""
        cam = self.cfg["camera"]
        return s.status == "coasting" and not (0 <= s.x < cam["width"] and 0 <= s.y < cam["height"])

    def step(self, s, t, target_px):
        """Command for tracker state s at time t (seconds, any clock)."""
        if self.t0 is None:
            self.t0 = t
        el = t - self.t0
        q = self.seq
        if el < self.connect_t:
            p = q["connect_pulse_s"]
            if p <= el < 2 * p:
                return Command(1.0, 0.0, "connect", "connect pulse: full")
            return Command(0.0, 0.0, "connect", "connect pulse: off")
        since_spinup = el - self.connect_t - q["arm_s"]
        if el < self.connect_t + q["arm_s"]:
            if s.status != "searching" and s.width:
                self.on_floor = (s.y, s.width)              # runway: where it sits
            return Command(0.0, 0.0, "arm", "zero throttle to arm the receiver")
        if since_spinup >= q["max_run_s"]:
            return Command(0.0, 0.0, "done", "run timer: motors off")
        if self.ended:
            return Command(0.0, 0.0, "done", self.ended)
        if el < self.release_t:
            return Command(q["launch_throttle"], 0.0, "spinup")
        if not self.released:
            self.released = True
            if self.on_release:
                self.on_release()
        if el < self.launch_t:
            return Command(q["launch_throttle"], 0.0, "spinup", "servo firing: plane still held")
        if not (self.runway or self.throw_in):
            # throw (launcher servo): the plane must be held soon after the release
            self.seen_after_release = self.seen_after_release or s.status == "tracking"
            find_s = q.get("release_find_s", 0.0)
            if find_s > 0 and not self.seen_after_release and el - self.launch_t >= find_s:
                self.ended = "plane not seen after the release: motors off"
                return Command(0.0, 0.0, "done", self.ended)
        if self.guide_t is None and self.throw_in:
            if el - self.launch_t >= q["throw_in_max_s"]:
                self.ended = "plane never entered the picture: motors off"
                return Command(0.0, 0.0, "done", self.ended)
            held = s.status == "tracking" and s.cue in ("colour", "learned")
            self.absent = self.absent or s.status == "searching"
            self.entered = self.entered + 1 if (held and self.absent) else 0
            if self.entered < q["throw_in_frames"]:
                note = ("throw it in" if self.absent else "plane in view at start: waiting for it to leave")
                return Command(q["throw_in_throttle"], 0.0, "wait", note)
            self.guide_t = el
        if self.guide_t is None:
            if self.runway and self.on_floor is None and s.status == "tracking" and s.width:
                # not seen while arming (e.g. too close to the camera): its
                # first sighting on the roll, still on the floor, is the reference
                self.on_floor = (s.y, s.width)
            if self.runway and not self.lifted_off(s, el - self.launch_t):
                if el - self.launch_t >= q["roll_max_s"]:
                    self.ended = "no lift-off: motors off"
                    return Command(0.0, 0.0, "done", self.ended)
                if self.off_picture(s):
                    self.ended = "rolled out of the picture: motors off"
                    return Command(0.0, 0.0, "done", self.ended)
                if s.cue in ("colour", "learned"):
                    self.guidance.range_m(s, el - self.launch_t)    # remember the measured range
                cap = q.get("roll_steering", 0.0)
                if cap > 0 and target_px is not None and s.status == "tracking":
                    _, steer, e = self.guidance.command(s, target_px, el - self.launch_t, integrate=False)
                    return Command(q["launch_throttle"], min(max(steer, -cap), cap), "roll",
                                   "on the floor: full, keep straight", e)
                return Command(q["launch_throttle"], 0.0, "roll", "on the floor: full, centred")
            self.guide_t = el
        if el - self.guide_t >= q["flight_s"]:
            return Command(0.0, 0.0, "done", "flight over: motors off")
        if self.throw_in:
            at = self.at_floor_line(s)
            if at is not None:              # predicted / lost frames: keep the count as it is
                self.on_floor_frames = self.on_floor_frames + 1 if at else 0
            if self.on_floor_frames >= q.get("landed_frames", 2):
                self.ended = "landed (at the floor line): motors off"
                return Command(0.0, 0.0, "done", self.ended)
        if target_px is None:
            return Command(self.cfg["guidance"]["trim_throttle"], 0.0, "guide", "no target: hold")
        g = self.cfg["guidance"]
        lost = ("plane lost" if s.status == "searching"
                else "left the picture" if self.off_picture(s) else None)    # off picture: don't chase it
        if self.last_seen is None:
            self.last_seen = self.guide_t       # guidance starts on a sighting (thrown in / lifted off)
        if lost:
            self.guidance.limit_hold(0.0)
            grace = g.get("lost_grace_s", 0.0)
            if grace > 0 and self.last_seen is not None and el - self.last_seen < grace:
                return Command(g.get("lost_grace_throttle", 1.0), 0.0, "guide",
                               f"{lost}: grace, motors on {grace - (el - self.last_seen):.1f} s more, centred")
            return Command(g["lost_throttle"], 0.0, "guide", f"{lost}: lost_throttle, centred")
        if s.status == "tracking":
            self.last_seen = el                 # seen, not just coasting on a prediction
        settle = (q.get("throw_in_settle_s", 0.0) if self.throw_in else
                  q.get("throw_settle_s", 0.0) if not self.runway else 0.0)
        if el - self.guide_t < settle:
            if s.cue in ("colour", "learned"):
                self.guidance.range_m(s, el - self.launch_t)    # remember the measured range
            hold = q["throw_in_throttle"] if self.throw_in else q["launch_throttle"]   # same power as before the release
            return Command(hold, 0.0, "settle", "after the throw: straight")
        throttle, steering, e = self.guidance.command(s, target_px, el - self.launch_t)
        steering = min(max(steering, -g["max_steering"]), g["max_steering"])
        banked = self.guidance.limit_bank(steering, s.roll)
        limited = self.guidance.limit_hold(banked)
        note = s.cue or ""
        if banked != steering:
            note += f" bank {s.roll:+.0f}: {steering:+.2f}->{banked:+.2f}"
        if limited != banked:
            note += f" held at the cap: {banked:+.2f}->0"
        return Command(throttle, limited, "guide", note, e)


# ---- outputs ----

class Outputs:
    """Normalised commands -> stick voltages -> DAC."""

    def __init__(self, cfg, dac):
        self.o = cfg["outputs"]
        self.dac = dac

    # Phases the left/right motor scales apply in: the floor roll, bench
    # checks, manual flying, and the throw-in wait (plane held, 13 Nov 2026).
    # Not while guidance steers (fly_210210).
    TRIM_PHASES = ("roll", "bench", "manual", "wait")

    def motor_trim(self, cmd):
        """(throttle, steering) after left/right_motor_scale (see DEFAULTS) - floor roll only."""
        ls, rs = self.o.get("left_motor_scale", 1.0), self.o.get("right_motor_scale", 1.0)
        if (ls == rs == 1.0) or cmd.phase not in self.TRIM_PHASES:
            return cmd.throttle, cmd.steering
        left = (cmd.throttle - cmd.steering / 2) * ls
        right = (cmd.throttle + cmd.steering / 2) * rs
        return (left + right) / 2, right - left

    def volts(self, cmd):
        o = self.o
        throttle, steering = self.motor_trim(cmd)
        thr = o["throttle_v_zero"] + throttle * (o["throttle_v_full"] - o["throttle_v_zero"])
        stick = max(-1.0, min(1.0, o["steering_sign"] * o["steering_gain"] * steering))
        steer = o["steering_v_centre"] + stick * o["steering_v_span"]
        return thr, steer

    def send(self, cmd):
        thr, steer = self.volts(cmd)
        self.dac.set_volts(self.o["throttle_channel"], thr)
        self.dac.set_volts(self.o["steering_channel"], steer)
        return thr, steer

    def safe(self):
        """Throttle zero, steering centred - on exit, errors and Ctrl+C."""
        return self.send(Command(0.0, 0.0, "safe"))
