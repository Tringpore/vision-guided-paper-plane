"""LQR steering against the PD steering, in the throw-in simulator (tools/sim_flight.py --plane).

    python3 tools/sim_lqr.py                                   # the comparison tables
    python3 tools/sim_lqr.py --plane config/sim_plane40.json --n 120

Why: in the fitted plane model (tools/plane_model.py) steering sets the ROLL
RATE, the bank turns the plane, and the turn moves it sideways. From steering
to sideways error that is three integrators, plus the roll delay. The flown
steering law is PD on the sideways error only:

    du = kp_y * ye + kd_y * ye_rate

which has no term for the bank, so the bank can keep growing while the
plane is still off the line (the steep left banks of 22 Nov 2026, fly_182748,
fly_185357). The fixes so far are add-ons: --bank-limit, --hold-frames.

LQR here is full-state feedback on the lateral model, linearised about level
flight, in discrete time at 30 frames/s:

    state z = [ye, ye_rate, bank, roll_rate, u(k-1) .. u(k-d)]
      ye' = ye_rate,  ye_rate' = turn_gain * g * bank,  bank' = roll_rate,
      roll_rate' = (-roll_per_steer * u(k-d) - roll_rate) / roll_lag
    du = -K z,  K from the discrete Riccati equation for weights Q, R.

ye and ye_rate come from the flown Guidance (pixels -> metres, the same rate
smoothing). The bank and roll rate come from a small observer: it runs the
model forward on the commands actually sent and pulls towards the tracker's
roll whenever the wing pair gives one. The past commands are known exactly.
Throttle is the unchanged PD law. Nothing here is used by pi/fly.py.

The model is rough (config/sim_plane40.json's _about: 5 flights, bank 13-31
deg rms off), so every gain is also tested on planes that differ from the
one it was designed for: roll response x0.5 / x2, 3 frames more delay, a bank
that grows or levels by itself, a weaker turn.

First results (22 Nov 2026, 300 throws, 6 m target, throttle 0.45, steering
capped at 0.25 for both):
- On the linear model, PD as flown (kp_y 0.07, kd_y 0.2) has poles at
  |z| = 1.017: unstable. Only the steering cap, bank limit and hold keep it
  flying. The LQR's poles are all inside |z| < 0.95.
- LQR (ye 1.0 m, bank 20 deg) plus the existing bank limit, with roll seen to
  60 deg: sideways miss median 0.34 m and 90% 1.00 m, against PD's 0.54 m
  and 1.45 m. Mean max bank 21 deg against 27, and it reached the target's
  range more often (98 short of 300 against 146).
- It still wins with 2x harder roll and with 3 more frames of delay. It is
  about even with 2x softer roll (90%: 1.27 against 1.07). With roll seen
  only to 10 deg it is a little better (90%: 0.96 against 1.15).
- The model's height is rough (3D misses ~1.5-2 m, mostly vertical), so the
  numbers compare steering laws; they don't predict a real miss.
"""

import argparse
import copy
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import sim_flight  # noqa: E402
from control.controller import FlightPlan, Guidance, load_control_config  # noqa: E402
from plane_model import G, load_plane_params  # noqa: E402

FPS = sim_flight.FPS


# ---- the linear model and the gains ----

def expm(M):
    """Matrix exponential (scaling and squaring, Taylor series)."""
    n = max(int(np.ceil(np.log2(max(np.linalg.norm(M, 1), 1e-12)))) + 1, 0)
    A = M / (2 ** n)
    E, term = np.eye(len(M)), np.eye(len(M))
    for i in range(1, 20):
        term = term @ A / i
        E = E + term
    for _ in range(n):
        E = E @ E
    return E


def lateral_model(k, dt=1 / FPS):
    """Discrete (A, B) for z = [ye, ye_rate, bank, roll_rate, u(k-1) .. u(k-d)] (bank in rad).

    d = round(roll_delay_s / dt), as FittedPlane's delay queue. The plane feels
    u(k-d); B puts the new command into the u(k-1) slot."""
    R = math.radians(k["roll_per_steer"])
    lag = max(k["roll_lag_s"], 1e-3)
    Ac = np.array([[0, 1, 0, 0],
                   [0, 0, k["turn_gain"] * G, 0],
                   [0, 0, k.get("spiral_per_s", 0.0), 1],
                   [0, 0, 0, -1 / lag]], float)
    Bc = np.array([[0], [0], [0], [-R / lag]], float)
    M = np.zeros((5, 5))
    M[:4, :4], M[:4, 4:] = Ac * dt, Bc * dt
    E = expm(M)
    Ad, Bd = E[:4, :4], E[:4, 4:]
    d = max(int(round(k["roll_delay_s"] / dt)), 0)
    if d == 0:
        return Ad, Bd, 0
    n = 4 + d
    A = np.zeros((n, n))
    A[:4, :4] = Ad
    A[:4, n - 1:n] = Bd                 # the oldest stored command drives the plane
    for i in range(1, d):
        A[4 + i, 4 + i - 1] = 1.0       # shift the command history
    B = np.zeros((n, 1))
    B[4, 0] = 1.0
    return A, B, d


def dlqr(A, B, Q, R, iters=20000, tol=1e-12):
    """K for u = -K z (discrete Riccati equation by iteration)."""
    P = Q.copy()
    for _ in range(iters):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        Pn = Q + A.T @ P @ (A - B @ K)
        if np.max(np.abs(Pn - P)) < tol * max(1.0, np.max(np.abs(P))):
            P = Pn
            break
        P = Pn
    BtP = B.T @ P
    return np.linalg.solve(R + BtP @ B, BtP @ A)


def gains(k, ye_m=0.5, rate_mps=1.0, bank_deg=20.0, roll_dps=90.0, steer=0.25):
    """Bryson's rule: each state weighted by 1 / (the size we'd accept)^2, steering by 1 / steer^2."""
    A, B, d = lateral_model(k)
    q = [1 / ye_m ** 2, 1 / rate_mps ** 2, 1 / math.radians(bank_deg) ** 2, 1 / math.radians(roll_dps) ** 2]
    Q = np.diag(q + [0.0] * d)
    K = dlqr(A, B, Q, np.array([[1 / steer ** 2]]))
    poles = np.linalg.eigvals(A - B @ K)
    return K.ravel(), d, poles


# ---- the controller in the loop ----

class LQRGuidance(Guidance):
    """Guidance whose steering is -K z; throttle and the errors as the flown Guidance."""

    def __init__(self, cfg, K, k, obs_gain=0.5, obs_rate_gain=0.15):
        super().__init__(cfg)
        self.K, self.k = np.asarray(K, float), k
        A, B, self.d = lateral_model(k)
        self.Ar = A[2:4, 2:4]                       # bank / roll rate part
        self.Br = A[2:4, 4 + self.d - 1] if self.d else B[2:4, 0]
        self.bank, self.rate = 0.0, 0.0             # observer (rad, rad/s)
        self.hist = [0.0] * self.d                  # u(k-1) .. u(k-d)
        self.a, self.b = obs_gain, obs_rate_gain

    def correct(self, roll_deg):
        """Pull the bank estimate towards the tracker's roll (deg), when there is one."""
        if roll_deg is not None:
            innov = math.radians(roll_deg) - self.bank
            self.bank += self.a * innov
            self.rate += self.b * innov * FPS

    def predict(self, sent):
        """Run the bank model one frame on what was sent."""
        u_felt = self.hist[-1] if self.d else sent
        x = self.Ar @ np.array([self.bank, self.rate]) + self.Br * u_felt
        self.bank, self.rate = float(x[0]), float(x[1])
        if self.d:
            self.hist = [sent] + self.hist[:-1]

    def command(self, s, target_px, t_flight=None):
        throttle, _, e = super().command(s, target_px, t_flight)
        z = np.array([e["ye"], e["ye_rate"], self.bank, self.rate] + self.hist)
        du = float(-self.K @ z)
        return throttle, min(max(du, -1.0), 1.0), e


def lqr_plan(K, k, **obs):
    """A FlightPlan class with LQRGuidance, its observer corrected by each roll and run on each command sent after release."""

    class LQRPlan(FlightPlan):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.guidance = LQRGuidance(cfg, K, k, **obs)

        def step(self, s, t, target_px):
            if self.released:
                self.guidance.correct(s.roll if s.status == "tracking" else None)
            cmd = super().step(s, t, target_px)
            if self.released:
                self.guidance.predict(cmd.steering)
            return cmd

    return LQRPlan


# ---- the comparison ----

def venue_config(control):
    """config/control_plane40.json with the 22 Nov 2026 fly.py flags (README_TUNING.md section 3)."""
    cfg = load_control_config(control)
    g, q, p = cfg["guidance"], cfg["sequence"], cfg["plane"]
    g.update(kp_y=0.07, kd_y=0.2, kp_z=0.2, kd_z=0.3, trim_throttle=0.35, min_throttle=0.3, max_throttle=1.0,
             max_steering=0.25, hold_frames=12, rest_frames=4, bank_limit_deg=20.0, bank_level_per_deg=0.02,
             lost_grace_s=1.0, lost_grace_throttle=0.35)
    q.update(throw_in_throttle=0.45, throw_in_settle_s=0.35, flight_s=6.0,
             max_run_s=12.0)
    p.update(roll_range_max_deg=60.0, max_range_rate_mps=8.0)
    return cfg


def no_limits(cfg):
    c = copy.deepcopy(cfg)
    c["guidance"].update(hold_frames=0, bank_limit_deg=0.0)
    return c


def bank_limit_only(cfg):
    c = copy.deepcopy(cfg)
    c["guidance"].update(hold_frames=0)
    return c


def summary(cfg, k_true, throws, plan_cls=None, **kw):
    """Run the throws. Steering is judged on the sideways miss (|y| at the closest approach) and the bank."""
    old = sim_flight.FlightPlan
    if plan_cls is not None:
        sim_flight.FlightPlan = plan_cls
    try:
        rs = [sim_flight.run_throw_in(cfg, k_true, entry=e, seed=i, **kw) for i, e in enumerate(throws)]
    finally:
        sim_flight.FlightPlan = old
    n = len(rs)
    y = sorted(abs(r["miss_y"]) for r in rs)
    miss = sorted(r["miss"] for r in rs)
    return {"y_med": y[n // 2], "y_p90": y[int(0.9 * (n - 1))], "miss": miss[n // 2],
            "bank": sum(r["max_bank"] for r in rs) / n, "worst": max(r["max_bank"] for r in rs),
            "spirals": sum(r["spiral"] for r in rs), "short": sum(r["floor"] for r in rs), "n": n}


def score(r):
    """For picking weights: the 90% sideways miss, plus a penalty for steep banks."""
    return r["y_p90"] + 0.01 * max(r["bank"] - 20.0, 0.0) + r["spirals"] / r["n"]


def row(name, r):
    return (f"  {name:40s} {r['y_med']:6.2f} {r['y_p90']:6.2f} {r['miss']:7.2f} {r['bank']:6.0f} /{r['worst']:4.0f}"
            f" {r['spirals']:6d} {r['short']:6d}")


HEAD = (f"  {'steering':40s} {'|y| med':>6s} {'|y| 90%':>6s} {'3D med':>7s} {'bank mean/worst':>13s} {'>90deg':>6s}"
        f" {'short':>6s}")


WEIGHTS = [  # (name, gains() arguments): bigger number = that state may be bigger before it costs
    ("LQR ye 0.5 bank 20", dict(ye_m=0.5, bank_deg=20.0)),
    ("LQR ye 0.5 bank 30", dict(ye_m=0.5, bank_deg=30.0)),
    ("LQR ye 1.0 bank 20", dict(ye_m=1.0, bank_deg=20.0)),
    ("LQR ye 1.0 bank 30", dict(ye_m=1.0, bank_deg=30.0)),
    ("LQR ye 0.3 bank 20", dict(ye_m=0.3, bank_deg=20.0)),
    ("LQR ye 0.5 bank 15", dict(ye_m=0.5, bank_deg=15.0)),
]

PLANTS = [  # the simulated plane differs from the design model (name, changes to its params)
    ("as designed", {}),
    ("rolls 2x harder", {"roll_per_steer": 2.0}),
    ("rolls 2x softer", {"roll_per_steer": 0.5}),
    ("+3 frames delay", {"roll_delay_s": +0.1}),
    ("bank grows (+0.5/s)", {"spiral_per_s": +0.5}),
    ("bank levels (-0.5/s)", {"spiral_per_s": -0.5}),
    ("turns 30% weaker", {"turn_gain": 0.7}),
]


def perturb(k, change):
    k = dict(k)
    for key, v in change.items():
        if key in ("roll_per_steer", "turn_gain"):
            k[key] *= v
        else:
            k[key] = k.get(key, 0.0) + v
    return k


def main():
    p = argparse.ArgumentParser(description="LQR steering against PD in the throw-in simulator.")
    p.add_argument("--control", default=str(REPO / "config" / "control_plane40.json"))
    p.add_argument("--plane", default=str(REPO / "config" / "sim_plane40.json"))
    p.add_argument("--n", type=int, default=80, help="random throws per test")
    p.add_argument("--target-range", type=float, default=6.0,
                   help="the target's distance (m); at 8 m the model plane rarely gets there at these throttles")
    p.add_argument("--min-throttle", type=float, default=0.45, help="as flown up to fly_185357 (0.3 after)")
    p.add_argument("--trim-throttle", type=float, default=0.45, help="as flown up to fly_185357 (0.35 after)")
    p.add_argument("--max-s", type=float, default=8.0, help="end a throw this long after it enters (s)")
    a = p.parse_args()

    k = load_plane_params(a.plane)
    cfg = venue_config(a.control)
    cfg["guidance"].update(min_throttle=a.min_throttle, trim_throttle=a.trim_throttle)
    tune = sim_flight.random_throws(a.n, seed=1)       # to pick the weights
    test = sim_flight.random_throws(a.n, seed=2)       # to report them (other throws)
    kw = dict(target_range=a.target_range, max_s=a.max_s)

    print(f"Plane model {Path(a.plane).name}; {Path(a.control).name} with the 22 Nov fly.py flags, throttle "
          f"min {a.min_throttle} / trim {a.trim_throttle}; target {a.target_range:g} m; {a.n} random throw-ins each.")
    print("|y| = sideways miss at the closest approach (m): the steering's job. 3D med = the whole miss, mostly"
          " height (the model's climb is rough). short = never reached the target's range.\n")
    A, B, d = lateral_model(k)
    for name, w in WEIGHTS[:1]:
        K, _, poles = gains(k, **w)
        print(f"{name}: du = -K z, K = [ye {K[0]:.3f}/m, ye_rate {K[1]:.3f}/(m/s), bank {K[2] * math.pi / 180:.4f}/deg,"
              f" roll_rate {K[3] * math.pi / 180:.5f}/(deg/s), past steering {', '.join(f'{v:.3f}' for v in K[4:])}]")
        print(f"  closed-loop poles |z|: {', '.join(f'{abs(z):.3f}' for z in sorted(poles, key=abs))}")
    Kpd = np.array([-cfg["guidance"]["kp_y"], -cfg["guidance"]["kd_y"], 0, 0] + [0] * d)
    pd_poles = sorted(np.linalg.eigvals(A - B @ Kpd[None, :]), key=abs)
    print(f"PD as flown (kp_y {cfg['guidance']['kp_y']}, kd_y {cfg['guidance']['kd_y']}), same model, no limits: "
          f"closed-loop poles |z|: {', '.join(f'{abs(z):.3f}' for z in pd_poles)}"
          + ("  -> UNSTABLE (> 1): only the steering cap, bank limit and hold keep it flying" if abs(pd_poles[-1]) > 1
             else ""))
    print()

    scores = {}
    for vis in (60.0, 10.0):
        print(f"Throws set 1 (for choosing the weights); roll seen while |bank| <= {vis:g} deg:")
        print(HEAD)
        print(row("PD as flown (bank limit 20, hold 12/4)", summary(cfg, k, tune, roll_visible_deg=vis, **kw)))
        print(row("PD without the limits", summary(no_limits(cfg), k, tune, roll_visible_deg=vis, **kw)))
        for name, w in WEIGHTS:
            K, _, _ = gains(k, **w)
            r = summary(no_limits(cfg), k, tune, lqr_plan(K, k), roll_visible_deg=vis, **kw)
            scores[name] = scores.get(name, 0.0) + score(r)
            print(row(name, r))
        print()

    best = min(WEIGHTS, key=lambda nw: scores[nw[0]])
    K, _, _ = gains(k, **best[1])
    print(f"Picked on set 1: {best[0]}. Throws set 2 (not used for choosing), on planes unlike the design model:\n")
    for vis in (60.0, 10.0):
        print(f"Roll seen while |bank| <= {vis:g} deg:")
        print(HEAD)
        for pname, change in PLANTS:
            kt = perturb(k, change)
            print(row(f"{pname}: PD as flown", summary(cfg, kt, test, roll_visible_deg=vis, **kw)))
            print(row(f"{pname}: LQR", summary(no_limits(cfg), kt, test, lqr_plan(K, k), roll_visible_deg=vis, **kw)))
            print(row(f"{pname}: LQR + bank limit 20", summary(bank_limit_only(cfg), kt, test, lqr_plan(K, k),
                                                                roll_visible_deg=vis, **kw)))
        print()


if __name__ == "__main__":
    main()
