"""Closed-loop check of the flight logic: simulated plane -> camera -> controller -> DAC -> plane.

    python tools/sim_flight.py                                   # all scenarios, config/control.json
    python tools/sim_flight.py --control config/control_stock.json --true-span 0.25

Not an aerodynamic model (that's RIC_plane_sim/planesim.py, not on this
machine): a point-mass plane whose speed follows the mean motor command,
whose heading turns with the motor difference (right motor faster -> turns
left) and whose climb follows throttle above level-flight throttle. Its job
is to run the REAL control code end to end - FlightPlan (connect pulse, arm,
spin-up, release, guide, cut), Guidance (pixels -> metres -> commands) and
Outputs (commands -> DAC volts) - and turn the volts back into motor speeds
the way the bench found the transmitter works (6 Nov 2026: throttle reversed,
3.3 V = off; + steering voltage = right motor faster). So a wrong sign, a
wrong voltage mapping or a sequence bug shows up as a miss.

The camera sits at the origin looking along +x (y right, z up), like the
real one behind the launcher. Each scenario prints the miss distance where
the plane passes the target, with guidance and without it (motors at trim,
no steering), plus the checks on the sequence.

The transmitter's steering direction is the control config's
outputs.steering_sign (the transmitter as it was when that sign was set: -1
at the venue since 7 Nov 2026, +1 on the 6 Nov bench), so a config whose sign
matches its transmitter steers the right way; --tx-sign overrides it.

--plane config/sim_plane2.json swaps the point mass for plane 2 as fitted to
the 16 Nov 2026 throw-ins (tools/plane_model.py, tools/sim_validate.py): it
banks with the steering after a delay, turns and sinks with the bank, and
descends even at full throttle. Then the scenarios are throw-ins like the real
ones (the plane comes in from above the picture at ~3 m, guidance after the
0.5 s settle), and --sweep compares guidance settings on many throws:

    python tools/sim_flight.py --control config/control_plane2.json --plane config/sim_plane2.json
    python tools/sim_flight.py --control config/control_plane2.json --plane config/sim_plane2.json --sweep
"""

import argparse
import copy
import math
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from control.controller import FlightPlan, Outputs, load_control_config  # noqa: E402
from control.dac import DryRunDAC  # noqa: E402
from plane_model import FittedPlane, load_plane_params  # noqa: E402
from plane_model import project as project_tilted  # noqa: E402
from plane_model import unproject  # noqa: E402
from vision.tracker import SEARCHING, TRACKING, TrackState  # noqa: E402

FPS = 30.0
TARGET = (6.0, 0.3, -0.2)          # m: 6 m out, a bit right of and below the camera axis
RELEASE = (1.0, 0.0, -0.1)         # launcher, 1 m in front of the camera (release_range_m)
FLOOR = -0.5                       # runway launch: the floor, 0.5 m below the camera
RUNWAY = (1.0, 0.0, FLOOR)         # where the plane sits (runway_range_m)


class Transmitter:
    """DAC volts -> motor commands. Throttle reversed as on the bench (6 Nov 2026).

    steer_sign: which way the transmitter turns a steering voltage above
    centre: +1 = right motor faster (6 Nov bench), -1 = left motor faster (the
    venue, 7 Nov). run() takes it from the control config's
    outputs.steering_sign, i.e. assumes the config matches the transmitter.
    """

    def __init__(self, steer_mix=1.0, reversed_throttle=True, steer_sign=1):
        self.mix, self.rev, self.sign = steer_mix, reversed_throttle, steer_sign

    def sticks(self, v_throttle, v_steer):
        """(throttle 0..1, steering -1..1 with + = right motor faster)."""
        thr = (3.3 - v_throttle) / 3.3 if self.rev else v_throttle / 3.3
        thr = min(max(thr, 0.0), 1.0)
        stick = self.sign * (v_steer - 1.65) / 1.65             # + = right motor faster
        return thr, self.mix * stick

    def motors(self, v_throttle, v_steer):
        thr, du = self.sticks(v_throttle, v_steer)
        left, right = thr - du / 2, thr + du / 2
        on = thr >= 0.12                                        # motors start ~15%, stop ~10%
        return (min(max(left, 0.0), 1.0) if on else 0.0), (min(max(right, 0.0), 1.0) if on else 0.0)


class Plane:
    """Point mass: speed, heading (rad, 0 = +x, + = towards +y) and climb rate."""
    V_PER_U = 6.5           # m/s at full throttle (~5 m/s at trim)
    YAW_PER_DU = 3.0        # rad/s per unit of (right - left) motor difference
    U_LEVEL = 0.75          # mean motor command for level flight
    CLIMB_PER_U = 6.0       # m/s climb per unit above level
    TAU = 0.3               # s, speed / climb lag
    V_LIFTOFF = 3.5         # m/s: runway - leaves the floor at this speed
    ROLL_TAU = 0.6          # s, speed lag on the floor (friction)

    def __init__(self, heading_deg=0.0, climb_deg=0.0, v0=5.0, runway=False):
        self.p = list(RUNWAY if runway else RELEASE)
        self.v, self.psi = (0.0 if runway else v0), math.radians(heading_deg)
        self.vz = 0.0 if runway else v0 * math.sin(math.radians(climb_deg))
        self.released = False
        self.on_ground = runway
        self.liftoff_t = None
        self.touched_down = False
        self.t = 0.0

    def step(self, left, right, dt):
        if not self.released:
            return
        self.t += dt
        u = (left + right) / 2
        self.psi -= self.YAW_PER_DU * (right - left) * dt       # right faster -> turns left (-y)
        if self.on_ground:
            self.v += (self.V_PER_U * u - self.v) * dt / self.ROLL_TAU
            if self.v >= self.V_LIFTOFF and u > self.U_LEVEL:
                self.on_ground, self.liftoff_t = False, self.t
        else:
            self.v += (self.V_PER_U * u - self.v) * dt / self.TAU
            self.vz += (self.CLIMB_PER_U * (u - self.U_LEVEL) - self.vz) * dt / self.TAU
        self.p[0] += self.v * math.cos(self.psi) * dt
        self.p[1] += self.v * math.sin(self.psi) * dt
        self.p[2] += self.vz * dt
        if self.p[2] < FLOOR:
            self.p[2], self.vz = FLOOR, 0.0
            if self.liftoff_t is not None or not self.on_ground:
                self.touched_down = True


def project(p, f, cx, cy):
    """Camera (origin, looking +x, y right, z up) -> pixel x, y."""
    return cx + f * p[1] / p[0], cy - f * p[2] / p[0]


def run(cfg, heading_deg=0.0, climb_deg=0.0, guided=True, true_f=None, true_span=0.25, noise_px=1.0,
        lost=None, tx=None, seed=0, launch="throw"):
    """One flight. Returns a dict: miss (m), miss_y, miss_z, phase log checks, max |steering|."""
    cfg = copy.deepcopy(cfg)
    cfg["sequence"]["launch"] = launch
    rnd = random.Random(seed)
    cam = cfg["camera"]
    f_true = true_f or cam["focal_px"]
    cx, cy = cam["width"] / 2, cam["height"] / 2
    plan, dac = FlightPlan(cfg), DryRunDAC()
    out = Outputs(cfg, dac)
    tx = tx or Transmitter(steer_sign=cfg["outputs"]["steering_sign"])
    plane = Plane(heading_deg, climb_deg, runway=launch == "runway")
    target_px = project(TARGET, f_true, cx, cy)
    plan.on_release = lambda: setattr(plane, "released", True)
    prev, phases, max_steer, t, end = None, [], 0.0, 0.0, None
    pre_release_motors = []
    for n in range(int(20 * FPS)):
        t = n / FPS
        x0, y0 = project(plane.p, f_true, cx, cy)
        x, y = x0 + rnd.gauss(0, noise_px), y0 + rnd.gauss(0, noise_px)
        w = f_true * true_span / plane.p[0]
        # Velocity like the tracker's Kalman filter gives it: the true pixel
        # velocity plus the jitter measured on flight08 (std ~5 px/s while the
        # plane is >= 15 px wide, ~23 px/s below), scaled with noise_px.
        jit = (5.0 if w >= 15 else 23.0) * noise_px
        vx, vy = ((x0 - prev[0]) * FPS, (y0 - prev[1]) * FPS) if prev else (0.0, 0.0)
        vx, vy = vx + rnd.gauss(0, jit), vy + rnd.gauss(0, jit)
        prev = (x0, y0)
        t_rel = t - plan.release_t
        if lost and lost[0] <= t_rel < lost[1]:
            s = TrackState(SEARCHING)
        else:
            s = TrackState(TRACKING, x=x, y=y, vx=vx, vy=vy, width=w, cue="colour")
        cmd = plan.step(s, t, target_px)
        if not guided and cmd.phase == "guide":
            cmd.throttle, cmd.steering = cfg["guidance"]["trim_throttle"], 0.0
        out.send(cmd)
        left, right = tx.motors(dac.volts[0], dac.volts[1])
        if not phases or phases[-1][0] != cmd.phase:
            phases.append((cmd.phase, round(t, 2)))
        if not plane.released:
            pre_release_motors.append((cmd.phase, round((left + right) / 2, 2)))
        if cmd.phase == "guide":
            max_steer = max(max_steer, abs(cmd.steering))
        if end is None:
            plane.step(left, right, 1 / FPS)
            if plane.p[0] >= TARGET[0] or plane.p[2] < -3.0:
                end = (list(plane.p), t)            # passed the target: freeze it, let the plan finish
        elif cmd.phase == "done":
            break
    plane.p, t = end if end else (plane.p, t)
    my, mz = plane.p[1] - TARGET[1], plane.p[2] - TARGET[2]
    guide_t = next((t0 for ph, t0 in phases if ph == "guide"), None)
    return {"miss": math.hypot(my, mz), "miss_y": my, "miss_z": mz, "t_flight": t - plan.release_t,
            "phases": phases, "pre": pre_release_motors, "max_steer": max_steer,
            "reached": plane.p[0] >= TARGET[0], "final_volts": (dac.volts[0], dac.volts[1]),
            "liftoff": plane.liftoff_t, "guide_after": None if guide_t is None else guide_t - plan.release_t,
            "touched_down": plane.touched_down}


# ---- throw-ins with the fitted plane (--plane) ----

# Where the throws were when guidance could start (16 Nov 2026, fitted states
# at guidance start: x 4.0-5.4 m, 0.5-0.65 m right, 1.4-1.9 m above the lens,
# 2.1-2.5 m/s, heading 7-21 deg right, bank -16..+6 deg, each still rolling at
# ~80 deg/s from the throw). The plane is seen ~0.6 s earlier (3 frames to
# hand over + the 0.5 s settle), so it enters the picture here (at guidance
# start: x 4.6 m, 0.6 m right, 1.55 m up, 3.4 m/s, sinking 0.4 m/s):
THROW_ENTRY = {"p": (3.1, 0.2, 1.45), "speed": 1.5, "heading_deg": 14.0, "climb_mps": 1.5,
               "bank_deg": 0.0, "roll_rate": 0.0}
THROW_TARGET_PX = (1148.0, 646.0)     # where the blue ball was in the picture (fly_18* logs)


def throw_target(k, f, cx, rng=8.0):
    """The ball on the line through THROW_TARGET_PX, rng metres away (its range wasn't measured)."""
    return unproject(THROW_TARGET_PX[0], THROW_TARGET_PX[1], rng, f, cx, k["horizon_y"])


def run_throw_in(cfg, k, entry=None, target_range=8.0, roll_visible_deg=75.0, noise_px=1.0, seed=0,
                 enter_after_s=1.0, max_s=4.0, guided=True):
    """One throw-in with the fitted plane (k: plane_model params) and the real FlightPlan.

    The plane is out of the picture for enter_after_s after the motors start,
    then thrown in at `entry` (THROW_ENTRY's keys). The tracker sees the wing
    pair - position, width (shrinking as |cos(bank)|) and roll - while
    |bank| <= roll_visible_deg (75 = the detector's max_roll_deg; ~10 is what
    the tracker managed in fly_182024), only the motion cue beyond it.
    Returns a dict: miss (m, closest approach to the target), passed (reached
    the target's range), floor (hit the floor first), max_bank, spiral
    (|bank| > 90 at some point), max_steer, t_floor (s after entering).
    """
    cfg = copy.deepcopy(cfg)
    cfg["sequence"]["launch"] = "throw_in"
    cfg["sequence"]["connect_pulse_s"] = 0.0          # skip the receiver pulse: nothing happens in it
    rnd = random.Random(seed)
    cam = cfg["camera"]
    f, cx, W, H = cam["focal_px"], cam["width"] / 2, cam["width"], cam["height"]
    e = dict(THROW_ENTRY, **(entry or {}))
    plan, dac = FlightPlan(cfg), DryRunDAC()
    out = Outputs(cfg, dac)
    tx = Transmitter(steer_sign=cfg["outputs"]["steering_sign"])
    plane = FittedPlane(k, e["p"], speed=e["speed"], heading_deg=e["heading_deg"], climb_mps=e["climb_mps"],
                        bank_deg=e["bank_deg"], roll_rate=e["roll_rate"], released=False, dt=1 / FPS)
    tgt = throw_target(k, f, cx, target_range)
    target_px = project_tilted(tgt, f, cx, k["horizon_y"])
    span = cfg["plane"]["span_m"]
    prev, best, max_steer, t_in, passed, t_floor = None, (math.inf, None), 0.0, None, False, None
    for n in range(int(20 * FPS)):
        t = n / FPS
        if t_in is None and plan.released and t - plan.release_t >= enter_after_s:
            plane.released, t_in = True, t
        x0, y0 = project_tilted(plane.p, f, cx, k["horizon_y"])
        seen = plane.released and plane.p[0] > 0.3 and 0 <= x0 < W and 0 <= y0 < H
        if seen:
            jit = 5.0 * noise_px
            vx, vy = ((x0 - prev[0]) * FPS, (y0 - prev[1]) * FPS) if prev else (0.0, 0.0)
            prev = (x0, y0)
            dist = math.dist(plane.p, (0.0, 0.0, 0.0))
            wings = abs(plane.phi) <= roll_visible_deg
            width = f * span * max(abs(math.cos(math.radians(plane.phi))), 0.1) / dist
            s = TrackState(TRACKING, x=x0 + rnd.gauss(0, noise_px), y=y0 + rnd.gauss(0, noise_px),
                           vx=vx + rnd.gauss(0, jit), vy=vy + rnd.gauss(0, jit), width=width,
                           roll=plane.phi + rnd.gauss(0, 3.0) if wings else None,
                           cue="colour" if wings else "motion")
        else:
            prev, s = None, TrackState(SEARCHING)
        cmd = plan.step(s, t, target_px)
        if not guided and cmd.phase == "guide":
            cmd.throttle, cmd.steering = 1.0, 0.0
        out.send(cmd)
        thr, steer = tx.sticks(dac.volts[0], dac.volts[1])
        if cmd.phase == "guide":
            max_steer = max(max_steer, abs(cmd.steering))
        if plane.released:
            p_old = list(plane.p)
            plane.step(thr, steer, 1 / FPS)
            # closest approach to the target along this step (straight segment)
            d = [b - a for a, b in zip(p_old, plane.p)]
            dd = sum(v * v for v in d)
            u = 0.0 if dd == 0 else min(max(sum((tc - a) * v for tc, a, v in zip(tgt, p_old, d)) / dd, 0.0), 1.0)
            q = [a + u * v for a, v in zip(p_old, d)]
            if math.dist(q, tgt) < best[0]:
                best = (math.dist(q, tgt), q)
            passed = passed or plane.p[0] >= tgt[0]
            if plane.touched_down and t_floor is None:
                t_floor = t - t_in
            if plane.touched_down or plane.p[0] > tgt[0] + 1.0 or t - t_in > max_s:
                break
    q = best[1] or plane.p
    return {"miss": best[0], "miss_y": q[1] - tgt[1], "miss_z": q[2] - tgt[2], "passed": passed,
            "floor": not passed, "max_bank": plane.max_bank, "spiral": plane.max_bank > 90.0,
            "max_steer": max_steer, "t_floor": t_floor, "target": tgt}


# Throws like the three on 16 Nov, varied: (name, entry changes)
THROWS = [("as thrown on 16 Nov", {}),
          ("heading 0 deg (at the line)", {"heading_deg": 0.0, "p": (3.1, 0.0, 1.45)}),
          ("heading 25 deg right", {"heading_deg": 25.0}),
          ("heading 10 deg left", {"heading_deg": -10.0, "p": (3.1, 0.0, 1.45)}),
          ("rolling left 80 deg/s", {"roll_rate": -80.0}),
          ("rolling right 80 deg/s", {"roll_rate": 80.0}),
          ("banked 20 left", {"bank_deg": -20.0}),
          ("banked 20 right", {"bank_deg": 20.0}),
          ("thrown low (z 1.0 m)", {"p": (3.1, 0.2, 1.0)}),
          ("thrown slower, sinking", {"speed": 1.0, "climb_mps": 0.0})]


def random_throws(n, seed=1):
    """n throws drawn around THROW_ENTRY, spread like the 16 Nov ones."""
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        out.append({"p": (rnd.uniform(2.6, 3.6), rnd.uniform(-0.3, 0.6), rnd.uniform(1.0, 1.8)),
                    "speed": rnd.uniform(1.0, 2.5), "heading_deg": rnd.uniform(-10, 25),
                    "climb_mps": rnd.uniform(0.0, 2.0), "bank_deg": rnd.uniform(-20, 20),
                    "roll_rate": rnd.uniform(-80, 80)})
    return out


def throw_summary(cfg, k, throws, **kw):
    """Run each throw: median / 90% miss, mean sideways miss, mean / worst max bank, spirals, floor first."""
    rs = [run_throw_in(cfg, k, entry=e, seed=i, **kw) for i, e in enumerate(throws)]
    miss = sorted(r["miss"] for r in rs)
    return {"median_miss": miss[len(miss) // 2], "p90_miss": miss[int(0.9 * (len(miss) - 1))],
            "mean_y": sum(abs(r["miss_y"]) for r in rs) / len(rs),
            "mean_bank": sum(r["max_bank"] for r in rs) / len(rs), "worst_bank": max(r["max_bank"] for r in rs),
            "spirals": sum(r["spiral"] for r in rs), "floor": sum(r["floor"] for r in rs), "n": len(rs)}


# (name, guidance changes, sequence changes), each on top of SWEEP_RESET (limits
# off); other settings (min_throttle, ...) as in the config / --set.
SWEEP_RESET = {"hold_frames": 0, "rest_frames": 6, "bank_limit_deg": 0.0, "bank_level_per_deg": 0.02}
SWEEP = [("max 0.4 (as 16 Nov)", {"max_steering": 0.4}, {}),
         ("max 0.3", {"max_steering": 0.3}, {}),
         ("max 0.25", {"max_steering": 0.25}, {}),
         ("max 0.2", {"max_steering": 0.2}, {}),
         ("max 0.15", {"max_steering": 0.15}, {}),
         ("max 0.4 hold 8/6", {"max_steering": 0.4, "hold_frames": 8, "rest_frames": 6}, {}),
         ("max 0.4 hold 6/10", {"max_steering": 0.4, "hold_frames": 6, "rest_frames": 10}, {}),
         ("max 0.3 hold 8/6", {"max_steering": 0.3, "hold_frames": 8, "rest_frames": 6}, {}),
         ("max 0.3 hold 6/10", {"max_steering": 0.3, "hold_frames": 6, "rest_frames": 10}, {}),
         ("max 0.3 hold 4/10", {"max_steering": 0.3, "hold_frames": 4, "rest_frames": 10}, {}),
         ("max 0.25 hold 6/10", {"max_steering": 0.25, "hold_frames": 6, "rest_frames": 10}, {}),
         ("max 0.4 bank 20", {"max_steering": 0.4, "bank_limit_deg": 20}, {}),
         ("max 0.3 bank 15 0.04", {"max_steering": 0.3, "bank_limit_deg": 15, "bank_level_per_deg": 0.04}, {}),
         ("max 0.3 hold 4/10 settle 0.25", {"max_steering": 0.3, "hold_frames": 4, "rest_frames": 10},
          {"throw_in_settle_s": 0.25}),
         ("max 0.25 hold 6/10 settle 0.25", {"max_steering": 0.25, "hold_frames": 6, "rest_frames": 10},
          {"throw_in_settle_s": 0.25}),
         ("max 0.3 hold 4/10 bank 15 settle 0.25", {"max_steering": 0.3, "hold_frames": 4, "rest_frames": 10,
                                                    "bank_limit_deg": 15, "bank_level_per_deg": 0.04},
          {"throw_in_settle_s": 0.25})]


def sweep(cfg, k, n=60, roll_visible=(10.0, 75.0), **kw):
    """Compare SWEEP's settings on n random throws (on top of cfg)."""
    throws = random_throws(n)
    for vis in roll_visible:
        print(f"\nRoll seen while |bank| <= {vis:g} deg; {n} random throws; miss = closest approach (m), "
              f"|y| = its sideways part")
        print(f"  {'settings':38s} {'median':>7s} {'90%':>6s} {'|y| mean':>8s} {'bank mean/worst':>16s} {'>90 deg':>8s} "
              f"{'floor first':>11s}")
        u = throw_summary(cfg, k, throws, roll_visible_deg=vis, guided=False, **kw)
        print(f"  {'unguided (full, centred)':38s} {u['median_miss']:7.2f} {u['p90_miss']:6.2f} {u['mean_y']:8.2f} "
              f"{u['mean_bank']:7.0f} /{u['worst_bank']:4.0f}   {u['spirals']:5d}    {u['floor']:5d}")
        for name, g, q in SWEEP:
            c = copy.deepcopy(cfg)
            c["guidance"].update(SWEEP_RESET)
            c["guidance"].update(g)
            c["sequence"].update(q)
            r = throw_summary(c, k, throws, roll_visible_deg=vis, **kw)
            print(f"  {name:38s} {r['median_miss']:7.2f} {r['p90_miss']:6.2f} {r['mean_y']:8.2f} {r['mean_bank']:7.0f} "
                  f"/{r['worst_bank']:4.0f}   {r['spirals']:5d}    {r['floor']:5d}")


def throw_in_main(cfg, k, a):
    tgt = throw_target(k, cfg["camera"]["focal_px"], cfg["camera"]["width"] / 2, a.target_range)
    g = cfg["guidance"]
    print(f"Fitted plane ({a.plane}); throw-in; target {tuple(round(v, 2) for v in tgt)} m "
          f"(pixel {THROW_TARGET_PX}, {a.target_range} m away); roll seen while |bank| <= {a.roll_visible:g} deg")
    print(f"guidance: max_steering {g['max_steering']}, hold {g['hold_frames']}/{g['rest_frames']}, "
          f"bank_limit {g['bank_limit_deg']} ({g['bank_level_per_deg']}/deg), min_throttle {g['min_throttle']}")
    print(f"\n  {'throw':30s} {'miss':>6s} {'(y, z)':>14s} {'max bank':>9s} {'unguided':>9s}  result")
    for name, e in THROWS:
        r = run_throw_in(cfg, k, entry=e, target_range=a.target_range, roll_visible_deg=a.roll_visible)
        u = run_throw_in(cfg, k, entry=e, target_range=a.target_range, roll_visible_deg=a.roll_visible, guided=False)
        res = ("ROLLED PAST 90 DEG " if r["spiral"] else "") + (
            f"floor {r['t_floor']:.2f} s after entering, before the target" if r["floor"] else "passed the target")
        print(f"  {name:30s} {r['miss']:6.2f} ({r['miss_y']:+.2f}, {r['miss_z']:+.2f}) {r['max_bank']:8.0f}  "
              f"{u['miss']:8.2f}  {res}")
    if a.sweep:
        sweep(cfg, k, n=a.sweep_n, target_range=a.target_range)


def sequence_check(cfg):
    """The motor commands before release: connect pulse, arm at zero, spin-up at launch throttle."""
    r = run(cfg)
    runs, last = [], None
    for phase, u in r["pre"]:
        if (phase, u) != last:
            runs.append((phase, u))
            last = (phase, u)
    print("Sequence before release (phase, mean motor command):", runs)
    print("Phase start times (s):", r["phases"])
    if cfg["sequence"].get("connect_pulse_s", 0) > 0:
        ok = [p for p, _ in runs[:3]] == ["connect"] * 3 and [u for _, u in runs[:3]] == [0.0, 1.0, 0.0]
        print(f"  connect pulse off -> full -> off: {'OK' if ok else 'WRONG'}")
    spin = [u for p, u in runs if p == "spinup"]
    print(f"  spin-up at launch throttle: {'OK' if spin and spin[0] == cfg['sequence']['launch_throttle'] else 'WRONG'}")


def main():
    p = argparse.ArgumentParser(description="Closed-loop check of the flight logic.")
    p.add_argument("--control", default=REPO / "config" / "control.json")
    p.add_argument("--true-span", type=float, default=None, help="the simulated plane's real span (default: the config's)")
    p.add_argument("--true-focal", type=float, default=None, help="the simulated camera's real focal length (default: the config's)")
    p.add_argument("--tx-sign", type=int, choices=(-1, 1), default=None,
                   help="the simulated transmitter's steering direction (default: the config's outputs.steering_sign)")
    p.add_argument("--plane", default=None, metavar="JSON",
                   help="fitted plane model (config/sim_plane2.json): throw-in scenarios instead of the point mass")
    p.add_argument("--target-range", type=float, default=8.0, help="--plane: the ball's distance (m)")
    p.add_argument("--roll-visible", type=float, default=75.0,
                   help="--plane: the tracker reports roll while |bank| <= this (deg)")
    p.add_argument("--sweep", action="store_true", help="--plane: compare guidance settings on random throws")
    p.add_argument("--sweep-n", type=int, default=60, help="--sweep: number of random throws")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a guidance setting, e.g. --set min_throttle=1.0 --set max_steering=0.25")
    a = p.parse_args()

    cfg = load_control_config(a.control)
    for kv in a.set:
        key, val = kv.split("=", 1)
        if key not in cfg["guidance"]:
            p.error(f"--set: no guidance setting {key!r}")
        cfg["guidance"][key] = int(float(val)) if float(val).is_integer() and key.endswith("frames") else float(val)
    if a.plane:
        return throw_in_main(cfg, load_plane_params(a.plane), a)
    sign = cfg["outputs"]["steering_sign"] if a.tx_sign is None else a.tx_sign
    tx = Transmitter(steer_sign=sign)
    span = a.true_span or cfg["plane"]["span_m"]
    f = a.true_focal or cfg["camera"]["focal_px"]
    print(f"transmitter steering sign {sign:+d} (config outputs.steering_sign {cfg['outputs']['steering_sign']:+d})")
    print(f"{Path(a.control).name}: config span {cfg['plane']['span_m']} m, focal {cfg['camera']['focal_px']} px; "
          f"simulated plane span {span} m, camera focal {f} px; target {TARGET} m\n")
    sequence_check(cfg)

    print("\nMiss distance where the plane passes the target (m): with guidance / without (trim, no steering)")
    print(f"  {'scenario':34s} {'guided':>8s} {'(y, z)':>16s} {'unguided':>9s}  max|steer|")
    scen = [("straight at the line", {}),
            ("launched 10 deg right", {"heading_deg": 10}),
            ("launched 10 deg left", {"heading_deg": -10}),
            ("launched 20 deg right", {"heading_deg": 20}),
            ("launched 8 deg up", {"climb_deg": 8}),
            ("launched 8 deg down", {"climb_deg": -8}),
            ("10 deg right, track lost 0.3-0.6 s", {"heading_deg": 10, "lost": (0.3, 0.6)}),
            ("10 deg right, 3 px tracker noise", {"heading_deg": 10, "noise_px": 3.0})]
    for name, kw in scen:
        g = run(cfg, true_f=f, true_span=span, tx=tx, **kw)
        u = run(cfg, true_f=f, true_span=span, guided=False, tx=tx, **kw)
        tag = "" if g["reached"] else " (fell/stopped before the target)"
        print(f"  {name:34s} {g['miss']:8.2f} ({g['miss_y']:+.2f}, {g['miss_z']:+.2f}) {u['miss']:9.2f}  "
              f"{g['max_steer']:.2f}{tag}")

    print("\nRunway launch (rolls from the floor 0.5 m below the camera, lifts off at 3.5 m/s):")
    print(f"  {'scenario':34s} {'guided':>8s} {'(y, z)':>16s} {'unguided':>9s}  lift-off / guidance from (s after motors on)")
    for name, kw in [("straight", {}), ("pointing 10 deg right", {"heading_deg": 10}),
                     ("pointing 10 deg left", {"heading_deg": -10}),
                     ("10 deg right, track lost 0.5-0.8 s", {"heading_deg": 10, "lost": (0.5, 0.8)})]:
        g = run(cfg, true_f=f, true_span=span, launch="runway", tx=tx, **kw)
        u = run(cfg, true_f=f, true_span=span, launch="runway", guided=False, tx=tx, **kw)
        lo = "never" if g["liftoff"] is None else f"{g['liftoff']:.2f}"
        ga = "never" if g["guide_after"] is None else f"{g['guide_after']:.2f}"
        tag = (" TOUCHED DOWN" if g["touched_down"] else "") + ("" if g["reached"] else " (stopped before the target)")
        print(f"  {name:34s} {g['miss']:8.2f} ({g['miss_y']:+.2f}, {g['miss_z']:+.2f}) {u['miss']:9.2f}  "
              f"{lo} / {ga}{tag}")

    g = run(cfg, heading_deg=10, true_f=f, true_span=span, tx=Transmitter(steer_sign=-sign))
    print(f"\nSanity check - if the steering were the other way round, 10 deg right: miss {g['miss']:.2f} m "
          f"(should be clearly worse)")
    r = run(cfg, true_f=f, true_span=span, tx=tx)
    print(f"Throttle / steering left on the DAC after the run: {r['final_volts'][0]:.2f} V / "
          f"{r['final_volts'][1]:.2f} V (off = {cfg['outputs']['throttle_v_zero']} V)")


if __name__ == "__main__":
    main()
