"""Check the fitted plane model (tools/plane_model.py) against guided throw-ins.

    python tools/sim_validate.py data/venue_16nov/flights/fly_182024 data/venue_16nov/flights/fly_182709 \
        data/venue_16nov/flights/fly_183214 --plane config/sim_plane2.json

For each flight (fly.py's .mp4 + .csv): follows the pink (left) and green
(right) wing blobs frame by frame in the video, seeded where the log's
tracker first saw the plane - position, roll (tilt of the pink->green line,
> 0 = right wing lower) and span (extent along that line; range = focal x
span_m / span while |roll| < 25 deg). Then replays the logged throttle and
steering through the model:

1. the start (speed, heading, climb, range scale) is fitted to the settle
   frames and the first roll_delay_s of guidance (before the steering can act
   on the plane), with the measured bank imposed;
2. "bank from video": the measured bank is imposed - checks speed, descent and
   turn;
3. "bank from model": from guidance start the bank comes from the steering
   (no throw roll rate, and with the throw's roll rate at handover that fits
   best within +-80 deg/s - every 16 Nov throw was still rolling ~80 deg/s).

Prints the rms image error (x, y px) and bank error (deg), and when the
plane reaches the floor (real and simulated frame).
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

from plane_model import FittedPlane, load_plane_params, project, unproject  # noqa: E402

FPS = 30.0
FOCAL, CX = 1770.0, 1152.0
SPAN_M = 0.30                 # plane 2
FLOOR_Y = 765                 # camera px: the plane is on the floor below this row (16 Nov: lying at ~776)


# ---- wing blobs ----

def _hsv_range(c):
    return np.array((c["h_lo"], c["s_lo"], c["v_lo"])), np.array((c["h_hi"], c["s_hi"], c["v_hi"]))


def track_wings(video, log, detector_cfg, seed=None):
    """Follow the wing blobs; list of {frame, x, y, span, roll, kind} in camera px ("pair", "pink", "green", "none")."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    scale = 2304 / frames[0].shape[1]
    bg = np.median(np.stack(frames[::4]), axis=0).astype(np.uint8)       # the still scene
    pink, green = _hsv_range(detector_cfg["wing_left"]["colour"]), _hsv_range(detector_cfg["wing_right"]["colour"])
    if seed is None:
        seed = next(i for i, r in enumerate(log) if r["cue"] == "colour")
    pos = (float(log[seed]["x"]) / scale, float(log[seed]["y"]) / scale)
    vel, span = (0.0, 0.0), float(log[seed]["width"] or 100) / scale
    out, miss = [], 0
    for n in range(seed, len(frames)):
        im = frames[n]
        h, w = im.shape[:2]
        px, py = pos[0] + vel[0], pos[1] + vel[1]
        r = max(40, 1.6 * span + 1.5 * math.hypot(*vel))
        x0, y0, x1, y1 = int(max(0, px - r)), int(max(0, py - r)), int(min(w, px + r)), int(min(h, py + r))
        if x1 - x0 < 4 or y1 - y0 < 4:
            break
        roi = im[y0:y1, x0:x1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        moving = cv2.absdiff(roi, bg[y0:y1, x0:x1]).max(axis=2) > 18

        def best(lo, hi):
            m = (cv2.inRange(hsv, lo, hi) > 0) & moving
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            k, lab, st, cen = cv2.connectedComponentsWithStats(m)
            cand = [(st[j, 4] / (1 + math.hypot(cen[j][0] + x0 - px, cen[j][1] + y0 - py) / max(span, 8)), j)
                    for j in range(1, k) if st[j, 4] >= 2]
            if not cand:
                return None
            ys, xs = np.nonzero(lab == max(cand)[1])
            return np.stack([xs + x0, ys + y0], 1).astype(float)

        left, right = best(*pink), best(*green)
        rec = {"frame": n, "kind": "none"}
        new = None
        if left is not None and right is not None and np.linalg.norm(left.mean(0) - right.mean(0)) < 2.5 * span + 15:
            a, b = left.mean(0), right.mean(0)
            d = b - a
            u = d / (np.linalg.norm(d) + 1e-9)
            proj = np.vstack([left, right]) @ u
            sp = proj.max() - proj.min() + 1
            c = (a + b) / 2
            rec.update(x=c[0] * scale, y=c[1] * scale, span=sp * scale, kind="pair",
                       roll=math.degrees(math.atan2(d[1], d[0])))
            new, span = tuple(c), 0.6 * span + 0.4 * sp
        elif left is not None or right is not None:
            c = (left if left is not None else right).mean(0)
            rec.update(x=c[0] * scale, y=c[1] * scale, kind="pink" if left is not None else "green")
            new = tuple(c)
        if new is not None:
            nv = (new[0] - pos[0], new[1] - pos[1])
            vel = nv if n == seed else (0.5 * vel[0] + 0.5 * nv[0], 0.5 * vel[1] + 0.5 * nv[1])
            pos, miss = new, 0
        else:
            pos, miss = (px, py), miss + 1
            if miss > 4:
                break
        out.append(rec)
    return out


# ---- flight ----

def load_flight(stem, detector_cfg, cache=None):
    """Per-frame rows (commands from the logged volts + wing track), first and last (floor) tracked frame."""
    stem = Path(stem)
    log = list(csv.DictReader(open(stem.with_suffix(".csv"))))
    cached = Path(cache) / f"wings_{stem.name}.json" if cache else None
    if cached and cached.exists():
        wings = json.loads(cached.read_text())
    else:
        wings = track_wings(stem.with_suffix(".mp4"), log, detector_cfg)
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(wings))
    by = {w["frame"]: w for w in wings}
    rows = []
    for n, r in enumerate(log):
        thr = min(max((3.3 - float(r["v_throttle"])) / 3.3, 0.0), 1.0)
        rows.append(dict(by.get(n, {}), frame=n, phase=r["phase"], thr=thr, steer=float(r["steering"])))
    first = min(by)
    last = next((n for n in sorted(by) if by[n].get("y") is not None and by[n]["y"] >= FLOOR_Y), max(by))
    last = min(last, len(rows) - 2)
    return rows, first, last


def bank_series(rows, a, b):
    """Measured bank per frame, interpolated where only one wing (or none) was seen."""
    pts = [(n, rows[n]["roll"]) for n in range(a, b + 1) if rows[n].get("kind") == "pair"]
    return np.interp(np.arange(len(rows)), [n for n, _ in pts], [v for _, v in pts])


def replay(rows, k, a, b, start, bank=None, model_from=None, throw_roll_rate=0.0, extra=0):
    """Simulated (position, bank) per frame from frame a. start: (speed, heading, climb, range scale).

    bank: measured bank per frame (imposed until model_from, the frame from
    which the model's own bank takes over; None = imposed throughout)."""
    span = [rows[n]["span"] for n in range(a, a + 3) if rows[n].get("kind") == "pair"]
    r0 = FOCAL * SPAN_M / float(np.median(span)) * start[3]
    pl = FittedPlane(k, unproject(rows[a]["x"], rows[a]["y"], r0, FOCAL, CX, k["horizon_y"]),
                     speed=start[0], heading_deg=start[1], climb_mps=start[2], bank_deg=bank[a])
    out = {}
    for n in range(a, min(b + extra, len(rows) - 2) + 1):
        out[n] = (list(pl.p), pl.phi)
        if n == model_from:
            pl.p_cmd, pl.p_throw = 0.0, throw_roll_rate
        imposed = model_from is None or n + 1 <= model_from
        pl.step(rows[n]["thr"], rows[n]["steer"], 1 / FPS, bank_deg=bank[n + 1] if imposed else None)
    return out


def errors(rows, k, out, a, b):
    """Image (x, y) errors in px and bank errors in deg, frame by frame."""
    ex, ey, eb = [], [], []
    for n in range(a, b + 1):
        r = rows[n]
        if n not in out or r.get("x") is None:
            continue
        x, y = project(out[n][0], FOCAL, CX, k["horizon_y"])
        ex.append(x - r["x"])
        ey.append(y - r["y"])
        if r.get("kind") == "pair" and abs(r["roll"]) < 130:
            eb.append(out[n][1] - r["roll"])
    return ex, ey, eb


def nelder_mead(f, x0, step, iters=2000):
    """Minimise f from x0 (small, dependency-free)."""
    pts = [np.array(x0, float)] + [np.array(x0, float) + np.eye(len(x0))[i] * step[i] for i in range(len(x0))]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if vals[-1] - vals[0] < 1e-6 * (1 + abs(vals[0])):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = 2 * c - pts[-1]
        fr = f(xr)
        if fr < vals[0]:
            xe = 3 * c - 2 * pts[-1]
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = (c + pts[-1]) / 2
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [(p + pts[0]) / 2 for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    return pts[int(np.argmin(vals))]


def fit_start(rows, k, a, g, bank):
    """Speed, heading, climb and range scale at frame a that best match frames a..g."""
    def cost(x):
        if x[0] < 0.3 or not 0.6 < x[3] < 1.5:
            return 1e9
        out = replay(rows, k, a, g, x, bank)
        ex, ey, _ = errors(rows, k, out, a, g)
        c = sum(v * v for v in ex + ey) / 15.0 ** 2
        for n in range(a, g + 1):
            r = rows[n]
            if r.get("kind") == "pair" and abs(r["roll"]) < 25:
                c += (math.log(math.dist(out[n][0], (0, 0, 0)) / (FOCAL * SPAN_M / r["span"])) / 0.15) ** 2
        # weak priors: range as measured, speed near the 2-4 m/s the throws had (fitted jointly)
        return c + ((x[3] - 1) / 0.1) ** 2 + ((x[0] - 3.0) / 1.0) ** 2
    best = None
    for x0 in ([3.0, 10.0, 0.0, 1.0], [2.0, 0.0, 1.0, 1.0], [4.0, 20.0, -1.0, 1.0]):
        x = nelder_mead(cost, x0, [1.0, 8.0, 0.8, 0.1])
        x = nelder_mead(cost, x, [0.5, 4.0, 0.4, 0.05])
        if best is None or cost(x) < cost(best):
            best = x
    return best


def rms(v):
    return math.sqrt(sum(e * e for e in v) / len(v)) if v else float("nan")


def validate(stem, k, detector_cfg, cache=None, verbose=False):
    rows, first, last = load_flight(stem, detector_cfg, cache)
    g = next(n for n in range(first, last) if rows[n]["phase"] == "guide")
    a = max(n for n in range(first, g - 5) if rows[n].get("kind") == "pair")    # ~0.2 s before guidance
    bank = bank_series(rows, first, last)
    start = fit_start(rows, k, a, g + int(round(k["roll_delay_s"] * FPS)), bank)
    print(f"{Path(stem).name}: settle from frame {a}, guidance from {g}, floor at {last}; start fitted up to "
          f"{g + int(round(k['roll_delay_s'] * FPS))}: {start[0]:.1f} m/s, heading {start[1]:+.0f} deg, climb {start[2]:+.1f} m/s, range x{start[3]:.2f}")
    runs = [("bank from video", dict(bank=bank))]
    runs.append(("bank from model", dict(bank=bank, model_from=g)))
    best_rate = min(range(-80, 81, 10), key=lambda q: sum(
        e * e for e in errors(rows, k, replay(rows, k, a, last, start, bank, g, q), a, last)[2]))
    runs.append((f"bank from model, throw roll {best_rate:+d} deg/s", dict(bank=bank, model_from=g, throw_roll_rate=best_rate)))
    res = {}
    for name, kw in runs:
        out = replay(rows, k, a, last, start, extra=30, **kw)
        ex, ey, eb = errors(rows, k, out, g, last)
        floor = next((n for n in sorted(out) if out[n][0][2] <= k["floor_z"] + 1e-9), None)
        print(f"  {name:40s} guided part: rms x {rms(ex):4.0f} px, y {rms(ey):4.0f} px, bank "
              f"{rms(eb) if 'model' in name else 0:3.0f} deg; floor: real frame {last}, sim "
              f"{'not within 1 s' if floor is None else floor}")
        res[name] = {"x": rms(ex), "y": rms(ey), "bank": rms(eb), "floor": floor, "real_floor": last}
        if verbose and "throw roll" in name:
            for n in range(g, last + 1, 3):
                r = rows[n]
                x, y = project(out[n][0], FOCAL, CX, k["horizon_y"])
                real = f"{r['x']:5.0f} {r['y']:4.0f}" if r.get("x") is not None else "    -    -"
                rb = f"{r['roll']:5.0f}" if r.get("kind") == "pair" else "    -"
                print(f"    {n} steer {r['steer']:+.2f} thr {r['thr']:.2f} | real {real} bank {rb} | "
                      f"sim {x:5.0f} {y:4.0f} bank {out[n][1]:5.0f}")
    return res


def main():
    p = argparse.ArgumentParser(description="Replay guided flights through the fitted plane model.")
    p.add_argument("flights", nargs="+", help="fly_* paths without extension (.mp4 + .csv)")
    p.add_argument("--plane", default=REPO / "config" / "sim_plane2.json")
    p.add_argument("--detector", default=REPO / "config" / "detector_artificial.json", help="wing colours")
    p.add_argument("--cache", default=None, help="folder to keep the wing tracks in")
    p.add_argument("-v", "--verbose", action="store_true", help="print the path every 3rd frame")
    a = p.parse_args()
    k = load_plane_params(a.plane)
    det = json.loads(Path(a.detector).read_text())
    for f in a.flights:
        validate(str(Path(f).with_suffix("")), k, det, a.cache, a.verbose)


if __name__ == "__main__":
    main()
