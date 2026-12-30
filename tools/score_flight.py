"""Score a flight from pi/fly.py: where it landed, how far from the target, how it was tracked.

    python3 tools/score_flight.py ~/recordings/fly_182709.csv
    python3 tools/score_flight.py data/venue_16nov/flights/fly_182709 --target-px 1148,646 --horizon-y 680
    python3 tools/score_flight.py --all data/venue_16nov/flights --json scores.json

Reads fly_<time>.csv (the log) and, when there, fly_<time>.json (fly.py's note:
target, horizon, max steering, colour file; older notes lack these, then give
--horizon-y / --max-steering; the target is also in the log's target_x/y).

Landing: the tracker often loses the plane on its way down, so after the last
frame it measured, the plane is followed on the saved pictures
(fly_<time>_frames/, full size, with --save-frames) or else the video: a
small search for green/magenta that differs from the scene's median picture,
near where the plane is heading. Touchdown = the first point at or below the
floor line (--horizon-y) after which it stops dropping (the plane is on the
floor); rest = where it was last seen. A plane that left the picture is not
followed.

Miss: touchdown minus target, in full-size pixels and as an angle (focal
1770 px); in metres with --target-range (the target's distance), else at the
plane's own range from its width (focal * span / width, an estimate).

Also: flight time (launch to touchdown), time tracked by colour / motion /
coasting, steering held at the cap (--max-steering, the note's, else the
largest steering held for 3+ frames: "inferred"), and whether the tracker lost
the plane before it landed. One line per flight; --all makes a table.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent

LAUNCH_PHASES = ("roll", "settle", "guide")   # the plane is flying (or rolling) from the first of these
FLOOR_TOL = 10          # px: "at or below the floor line" allows this much above it
STOP_DROP = 35          # px per 3 frames: dropping less than this = on the floor (a plane nosing in, then
                        # lying flat, drops its centre ~30 px; falling it drops 60-80)
EDGE = 40               # px from the picture's edge with "left the picture" in the log: not followed


def _f(v):
    return float(v) if v not in ("", None) else None


def load_log(path):
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append({"frame": int(r["frame"]), "t": float(r["t_s"]), "phase": r["phase"], "note": r["note"],
                     "steering": float(r["steering"]), "status": r["status"], "cue": r.get("cue", ""),
                     "x": _f(r.get("x")), "y": _f(r.get("y")), "width": _f(r.get("width")),
                     "range": _f(r.get("range_m")), "tx": _f(r.get("target_x")), "ty": _f(r.get("target_y"))})
    return rows


def flight_files(path):
    """fly_<time>.csv / .mp4 / .json / _frames from any of them (or the bare stem)."""
    p = Path(path)
    if p.name.endswith("_frames"):
        stem = p.parent / p.name[:-len("_frames")]
    elif p.suffix in (".csv", ".mp4", ".json"):
        stem = p.with_suffix("")
    else:
        stem = p
    return {"csv": stem.with_suffix(".csv"), "json": stem.with_suffix(".json"), "mp4": stem.with_suffix(".mp4"),
            "frames": stem.parent / f"{stem.name}_frames", "name": stem.name}


# ---- following the plane on the saved pictures -------------------------------------------------

def saved_frames(files, every=1):
    """(frame number, full-size BGR) from fly_<time>_frames/ (full size) or the video (half size)."""
    if files["frames"].is_dir() and any(files["frames"].glob("*.jpg")):
        for p in sorted(files["frames"].glob("*.jpg")):
            n = int(p.stem)
            if n % every == 0:
                yield n, cv2.imread(str(p))
        return
    if not files["mp4"].exists():
        return
    note = json.loads(files["json"].read_text()) if files["json"].exists() else {}
    up = 1.0 / note.get("scale_from_camera", 1.0)
    cap, n = cv2.VideoCapture(str(files["mp4"])), 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if n % every == 0:
            yield n, (img if up == 1.0 else cv2.resize(img, None, fx=up, fy=up))
        n += 1
    cap.release()


def plane_mask(small, bg, diff=25, sat=50):
    """Pixels unlike the scene's median picture, saturated, green or magenta (the wings)."""
    d = cv2.absdiff(small, bg).max(axis=2)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0]
    m = (d > diff) & (hsv[..., 1] > sat) & (((h >= 35) & (h <= 95)) | (h >= 135))
    return cv2.dilate(m.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))


class Follower:
    """Follows the plane from a known track (frame, x, y) across pictures, full-size px."""

    def __init__(self, bg, scale, track, gate=150.0, gate_grow=50.0, min_area=4, give_up=12):
        self.bg, self.s = bg, scale
        self.pts = list(track)
        self.gate, self.gate_grow, self.min_area, self.give_up = gate, gate_grow, min_area, give_up

    def predict(self, f):
        f1, x1, y1 = self.pts[-1]
        old = [p for p in self.pts[:-1] if f1 - p[0] <= 9]
        if old:
            f0, x0, y0 = old[0]
            vx, vy = (x1 - x0) / (f1 - f0), (y1 - y0) / (f1 - f0)
        else:
            vx = vy = 0.0
        k = f - f1
        return x1 + vx * k, y1 + vy * k, k

    def step(self, f, small):
        """One picture (already shrunk by scale). Returns (x, y) or None; .lost when it's given up."""
        px, py, k = self.predict(f)
        n, _, st, cen = cv2.connectedComponentsWithStats(plane_mask(small, self.bg))
        r = self.gate + self.gate_grow * k / 3
        best = None
        for i in range(1, n):
            if st[i, 4] < self.min_area:
                continue
            cx, cy = cen[i] / self.s
            d = math.hypot(cx - px, cy - py)
            cost = d / (1 + math.log(st[i, 4] / self.min_area))   # near, and big: the wings, not a shoe
            if d < r and (best is None or cost < best[0]):
                best = (cost, float(cx), float(cy))
        if best is None:
            return None
        self.pts.append((f, best[1], best[2]))
        return best[1], best[2]

    @property
    def last_frame(self):
        return self.pts[-1][0]


def follow_on_pictures(files, track, scale=0.5, bg_frames=40):
    """Points (frame, x, y) found after the track's last frame."""
    pics = _frame_numbers(files)
    if not pics:
        return [], "no saved pictures"
    step = max(1, len(pics) // bg_frames)
    want = set(pics[::step])

    def small(img):
        return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bg = np.median(np.stack([small(img) for n, img in saved_frames(files) if n in want]), axis=0).astype(np.uint8)
    fol = Follower(bg, scale, track)
    start, found = track[-1][0], []
    for n, img in saved_frames(files):
        if n <= start:
            continue
        if n - fol.last_frame > fol.give_up:
            break
        p = fol.step(n, small(img))
        if p:
            found.append((n, *p))
    src = "pictures" if files["frames"].is_dir() else "video"
    return found, src


def _frame_numbers(files):
    if files["frames"].is_dir() and any(files["frames"].glob("*.jpg")):
        return sorted(int(p.stem) for p in files["frames"].glob("*.jpg"))
    if files["mp4"].exists():
        cap = cv2.VideoCapture(str(files["mp4"]))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return list(range(n))
    return []


# ---- scoring ----------------------------------------------------------------------------------

def touchdown(points, horizon_y):
    """First point at/below the floor line after which the plane stops dropping; None if none."""
    for i, (f, x, y) in enumerate(points):
        if horizon_y is not None and y < horizon_y - FLOOR_TOL:
            continue
        nxt = points[i + 1] if i + 1 < len(points) else None
        if nxt is None or nxt[2] - y < STOP_DROP * max(1, (nxt[0] - f) / 3):
            return f, x, y
    return None


def inferred_cap(steers):
    """Largest |steering| held for 3+ frames in a row (the cap when it isn't logged)."""
    best, run, prev = 0.0, 0, None
    for s in steers:
        a = round(abs(s), 3)
        run = run + 1 if a == prev else 1
        prev = a
        if run >= 3 and a > best:
            best = a
    return best or None


def score(files, target=None, horizon_y=None, target_range=None, max_steering=None, focal=1770.0,
          span=0.30, search=True):
    rows = load_log(files["csv"])
    note = json.loads(files["json"].read_text()) if files["json"].exists() else {}
    fl = note.get("flight", {})
    by = {r["frame"]: r for r in rows}
    out = {"flight": files["name"], "config": fl.get("config"), "light": fl.get("light")}

    # target / horizon / cap: arguments, else fly.py's note, else the log
    if target is None and fl.get("target_px"):
        target = tuple(fl["target_px"])
    if target is None:
        t = next((r for r in rows if r["tx"] is not None), None)
        target = (t["tx"], t["ty"]) if t else None
    horizon_from = "given" if horizon_y is not None else "note"
    if horizon_y is None:
        horizon_y = fl.get("horizon_y")
    if horizon_y is None:       # an older log: the control file's floor line (pass --horizon-y if it was moved)
        horizon_y = json.loads((REPO / "config" / "control.json").read_text())["camera"].get("horizon_y")
        horizon_from = "config/control.json"
    cap_src = "given" if max_steering is not None else ("note" if fl.get("max_steering") is not None else None)
    if max_steering is None:
        max_steering = fl.get("max_steering")
    out.update(target_px=target, horizon_y=horizon_y, horizon_from=horizon_from)

    launch = next((r for r in rows if r["phase"] in LAUNCH_PHASES), None)
    dts = np.diff([r["t"] for r in rows])
    dt = float(np.median(dts)) if len(dts) else 1 / 30
    out["launch_t"] = launch["t"] if launch else None
    if launch is None:
        out.update(verdict="no launch in the log", landed=None)
        return out
    fly = [r for r in rows if r["frame"] >= launch["frame"]]
    seen = [r for r in fly if r["status"] == "tracking" and r["x"] is not None]
    out["tracked_s"] = {"colour": round(sum(r["cue"] == "colour" for r in seen) * dt, 2),
                        "motion": round(sum(r["cue"] == "motion" for r in seen) * dt, 2),
                        "coasting": round(sum(r["status"] == "coasting" for r in fly) * dt, 2)}

    guide = [r["steering"] for r in fly if r["phase"] == "guide"]
    if max_steering is None:
        max_steering, cap_src = inferred_cap(guide), "inferred"
    held = max((abs(s) for s in guide), default=0.0)
    sat = sum(abs(s) >= max_steering - 1e-3 for s in guide) * dt if max_steering else 0.0
    out.update(guide_s=round(len(guide) * dt, 2), max_steering_held=round(held, 3),
               steering_cap=max_steering, steering_cap_from=cap_src, saturated_s=round(sat, 2))

    # the track up to the last measured frame, then the search on the pictures
    if not seen:
        out.update(verdict="never tracked after launch", landed=None, lost_before_landing=True)
        return out
    last = seen[-1]
    out["last_tracked"] = {"frame": last["frame"], "t": last["t"], "x": last["x"], "y": last["y"]}
    track = [(r["frame"], r["x"], r["y"]) for r in seen]
    end_note = next((r["note"] for r in reversed(fly) if r["note"]), "")
    W, H = 2304, 1296
    left = ("left the picture" in " ".join(r["note"] for r in fly if r["frame"] > last["frame"] - 3)
            and (last["x"] < EDGE or last["x"] > W - EDGE or last["y"] < EDGE or last["y"] > H - EDGE))
    found, src = ([], "not followed")
    if search and not left:
        found, src = follow_on_pictures(files, track)
    out["followed"] = {"source": src, "points": [[f, round(x), round(y)] for f, x, y in found]}
    points = track + found
    td = touchdown([p for p in points if p[0] >= launch["frame"]], horizon_y)
    if td is None and "landed" in end_note and horizon_y is not None:
        td = next(((r["frame"], r["x"], r["y"]) for r in fly if r["y"] is not None and r["y"] >= horizon_y), None)

    def t_of(f):
        return by[f]["t"] if f in by else rows[-1]["t"] + (f - rows[-1]["frame"]) * dt
    rest = points[-1]
    out["rest_px"] = [round(rest[1]), round(rest[2])]
    out["rest_frame"] = rest[0]
    if left:
        edge = ("top" if last["y"] < EDGE else "bottom" if last["y"] > H - EDGE else
                "left" if last["x"] < EDGE else "right")
        out.update(landed=None, verdict=f"left the picture ({edge}) at {last['t']:.1f} s",
                   lost_before_landing=True, flight_s=round(last["t"] - launch["t"], 2))
        return out
    if td is None:
        out.update(landed=None, lost_before_landing=True, flight_s=round(t_of(rest[0]) - launch["t"], 2),
                   verdict=f"no touchdown seen; last seen at {rest[1]:.0f},{rest[2]:.0f} (frame {rest[0]})")
        return out
    f, x, y = td
    out["landed"] = {"frame": f, "t": round(t_of(f), 2), "x": round(x), "y": round(y), "from": "log" if f <= last["frame"] else src}
    out["flight_s"] = round(t_of(f) - launch["t"], 2)
    out["lost_before_landing"] = f > last["frame"]
    out["lost_s_before_landing"] = round(max(0.0, t_of(f) - last["t"]), 2)
    if target is not None:
        dx, dy = x - target[0], y - target[1]
        widths = [r["width"] for r in seen if r["width"] and r["cue"] == "colour"][-5:]
        rng, rng_from = (target_range, "target") if target_range else (
            (focal * span / float(np.median(widths)), "plane width") if widths else (None, None))
        out["miss"] = {"dx_px": round(dx), "dy_px": round(dy), "px": round(math.hypot(dx, dy)),
                       "angle_deg": round(math.degrees(math.atan2(dx, focal)), 2),
                       "range_m": None if rng is None else round(rng, 1), "range_from": rng_from,
                       "lateral_m": None if rng is None else round(rng * dx / focal, 2)}
    out["verdict"] = "landed" + (" (tracker lost it first)" if out["lost_before_landing"] else "")
    return out


def line(s):
    """One-line summary."""
    parts = [s["flight"]]
    if s.get("landed"):
        L = s["landed"]
        parts.append(f"landed {L['x']},{L['y']} at {L['t']:.1f} s (frame {L['frame']}, {L['from']})")
        if s.get("miss"):
            m = s["miss"]
            parts.append(f"miss {m['dx_px']:+d} px across ({m['angle_deg']:+.1f} deg"
                         + (f", {m['lateral_m']:+.2f} m at {m['range_m']} m from {m['range_from']}" if m["range_m"] else "")
                         + f"), {m['px']} px total")
        parts.append(f"rest {s['rest_px'][0]},{s['rest_px'][1]}")
    else:
        parts.append(s.get("verdict", ""))
    if "tracked_s" in s:
        tr = s["tracked_s"]
        parts.append(f"flight {s.get('flight_s', 0):.1f} s; tracked colour {tr['colour']:.1f} / motion "
                     f"{tr['motion']:.1f} / coasting {tr['coasting']:.1f} s")
        if s.get("lost_before_landing"):
            parts.append("lost before landing" + (f" by {s['lost_s_before_landing']:.1f} s"
                                                  if s.get("lost_s_before_landing") else ""))
        if "max_steering_held" in s:
            parts.append(f"steering max {s['max_steering_held']:.2f}, at the cap "
                         f"({s['steering_cap']} {s['steering_cap_from']}) {s['saturated_s']:.1f} s")
    return "; ".join(parts)


def table(scores):
    head = ["flight", "landed x,y", "t s", "miss px", "deg", "m", "flight s", "colour/motion/coast s",
            "lost first", "steer max", "at cap s", "verdict"]
    rows = []
    for s in scores:
        L, m, tr = s.get("landed") or {}, s.get("miss") or {}, s.get("tracked_s") or {}
        rows.append([s["flight"], f"{L['x']},{L['y']}" if L else "-", f"{L['t']:.1f}" if L else "-",
                     f"{m['dx_px']:+d}" if m else "-", f"{m['angle_deg']:+.1f}" if m else "-",
                     f"{m['lateral_m']:+.2f}" if m.get("lateral_m") is not None else "-",
                     f"{s.get('flight_s', 0):.1f}",
                     "/".join(f"{tr[k]:.1f}" for k in ("colour", "motion", "coasting")) if tr else "-",
                     "yes" if s.get("lost_before_landing") else "no",
                     f"{s['max_steering_held']:.2f}" if "max_steering_held" in s else "-",
                     f"{s['saturated_s']:.1f}" if "saturated_s" in s else "-", s.get("verdict", "")])
    w = [max(len(str(r[i])) for r in rows + [head]) for i in range(len(head))]
    return "\n".join("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) for r in [head] + rows)


def main():
    p = argparse.ArgumentParser(description="Score pi/fly.py flights: landing, miss, tracking, steering.")
    p.add_argument("flights", nargs="*", help="fly_<time>.csv (or .mp4/.json, or the stem)")
    p.add_argument("--all", metavar="FOLDER", help="every fly_*.csv in this folder, as a table")
    p.add_argument("--target-px", help="target x,y (full-size px; default the note's, else the log's)")
    p.add_argument("--horizon-y", type=float, help="floor line row (default the note's)")
    p.add_argument("--target-range", type=float, metavar="M", help="target's distance from the camera, m")
    p.add_argument("--max-steering", type=float, help="steering cap flown with (default the note's, else inferred)")
    p.add_argument("--focal", type=float, default=1770.0, help="focal length, full-size px")
    p.add_argument("--span", type=float, default=0.30, help="plane's span, m (plane 2: 0.30)")
    p.add_argument("--no-search", action="store_true", help="the log only: don't follow the plane on the pictures")
    p.add_argument("--json", help="also write the scores here")
    a = p.parse_args()
    paths = list(a.flights)
    if a.all:
        paths += sorted(str(c) for c in Path(a.all).glob("fly_*.csv"))
    if not paths:
        p.error("give a flight or --all FOLDER")
    target = tuple(float(v) for v in a.target_px.split(",")) if a.target_px else None
    scores = []
    for path in paths:
        s = score(flight_files(path), target, a.horizon_y, a.target_range, a.max_steering, a.focal, a.span,
                  not a.no_search)
        scores.append(s)
        if not a.all:
            print(line(s))
    if a.all:
        print(table(scores))
    if a.json:
        Path(a.json).write_text(json.dumps(scores if len(scores) > 1 else scores[0], indent=2))


if __name__ == "__main__":
    main()
