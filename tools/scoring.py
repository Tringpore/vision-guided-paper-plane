"""Score frame-by-frame detections against hand labels.

A detection counts as a hit when it is within the "gate" distance of your
label: half the labelled box size, but at least MIN_GATE_PX pixels.
"""

import math
import statistics

MIN_GATE_PX = 10.0

# Buckets by the labelled plane width (bigger = closer to the camera).
SIZE_BUCKETS = [(40, math.inf, ">=40 px"), (20, 40, "20-40 px"),
                (10, 20, "10-20 px"), (0, 10, "<10 px")]


def gate(truth):
    size = max(truth.get("w") or 0, truth.get("h") or 0)
    return max(MIN_GATE_PX, size / 2)


def score(dets, truth):
    """dets:  frame -> (cx, cy) or None, for one cue. A frame can also map to
           a list of (cx, cy) candidates; the one nearest the label is used
           (i.e. "was the plane anywhere among the candidates?").
    truth: frame -> {"cx", "cy", "w", "h"} for frames where the plane is
           visible, or "hidden" for frames you marked not visible.
    Unlabelled frames are ignored.
    """
    visible = {f: t for f, t in truth.items() if t != "hidden"}
    hidden = [f for f, t in truth.items() if t == "hidden"]

    hits, wrong, errors = 0, 0, []
    by_size = {name: [0, 0] for *_, name in SIZE_BUCKETS}   # name -> [hits, total]
    by_size["no size"] = [0, 0]
    for f, t in visible.items():
        d = dets.get(f)
        if isinstance(d, list):
            d = min(d, key=lambda p: math.dist(p, (t["cx"], t["cy"])), default=None)
        err = math.dist(d, (t["cx"], t["cy"])) if d else None
        hit = err is not None and err <= gate(t)
        if hit:
            hits += 1
            errors.append(err)
        elif d is not None:
            wrong += 1
        w = t.get("w")
        bucket = "no size" if not w else next(n for lo, hi, n in SIZE_BUCKETS if lo <= w < hi)
        by_size[bucket][1] += 1
        by_size[bucket][0] += hit

    n = len(visible)
    return {
        "frames": n,
        "hit_rate": hits / n if n else None,
        "wrong_place": wrong,                       # found something, but not the plane
        "on_hidden": sum(bool(dets.get(f)) for f in hidden),
        "mean_err": statistics.fmean(errors) if errors else None,
        "median_err": statistics.median(errors) if errors else None,
        "by_size": {k: v for k, v in by_size.items() if v[1]},
    }


def wrap_deg(d):
    """Angle difference folded into -90..90 (axis tilts repeat every 180 degrees)."""
    return (d + 90) % 180 - 90


def score_roll(poses, truth):
    """Roll error on frames where the plane's position was found correctly.

    poses: frame -> (cx, cy, roll) or None.  truth: as from wing_truth_from_label_csv.
    """
    errs = []
    for f, t in truth.items():
        p = poses.get(f)
        if t == "hidden" or p is None or "roll" not in t:
            continue
        if math.dist(p[:2], (t["cx"], t["cy"])) <= gate(t):
            errs.append(abs(wrap_deg(p[2] - t["roll"])))
    return {
        "frames": len(errs),
        "mean_err": statistics.fmean(errs) if errs else None,
        "median_err": statistics.median(errs) if errs else None,
        "max_err": max(errs) if errs else None,
    }


def truth_from_label_csv(rows, cls="plane"):
    """Convert label tool CSV rows into the truth dict that score() expects."""
    truth = {}
    for row in rows:
        f = int(row["frame"])
        if row.get(f"{cls}_src") == "hidden":
            truth[f] = "hidden"
        elif row.get(f"{cls}_cx"):
            t = {"cx": float(row[f"{cls}_cx"]), "cy": float(row[f"{cls}_cy"])}
            if row[f"{cls}_w"]:
                t["w"], t["h"] = float(row[f"{cls}_w"]), float(row[f"{cls}_h"])
            truth[f] = t
    return truth


def wing_truth_from_label_csv(rows):
    """Plane truth from the two wing labels: their midpoint, plus roll.

    If both wings have boxes, the truth box is the box around both (so the
    hit gate scales with the plane's size). Hidden if either wing is hidden.
    """
    left = truth_from_label_csv(rows, "wing_left")
    right = truth_from_label_csv(rows, "wing_right")
    truth = {}
    for f in sorted(set(left) & set(right)):
        L, R = left[f], right[f]
        if L == "hidden" or R == "hidden":
            truth[f] = "hidden"
            continue
        t = {"cx": (L["cx"] + R["cx"]) / 2, "cy": (L["cy"] + R["cy"]) / 2,
             "roll": math.degrees(math.atan2(R["cy"] - L["cy"], R["cx"] - L["cx"]))}
        if "w" in L and "w" in R:
            x0 = min(L["cx"] - L["w"] / 2, R["cx"] - R["w"] / 2)
            x1 = max(L["cx"] + L["w"] / 2, R["cx"] + R["w"] / 2)
            y0 = min(L["cy"] - L["h"] / 2, R["cy"] - R["h"] / 2)
            y1 = max(L["cy"] + L["h"] / 2, R["cy"] + R["h"] / 2)
            t["w"], t["h"] = x1 - x0, y1 - y0
        truth[f] = t
    return truth


def format_roll_report(name, s):
    if not s["frames"]:
        return f"{name:<12} no frames to compare"
    return (f"{name:<12} {s['frames']} frames   error mean {s['mean_err']:.1f} deg, "
            f"median {s['median_err']:.1f} deg, worst {s['max_err']:.1f} deg")


def format_report(name, s):
    if not s["frames"]:
        return f"{name:<12} no labelled frames"
    pct = lambda x: f"{100 * x:5.1f}%"
    err = (f"err mean {s['mean_err']:.1f} px, median {s['median_err']:.1f} px"
           if s["mean_err"] is not None else "err -")
    sizes = "  ".join(f"{k}: {h}/{n}" for k, (h, n) in s["by_size"].items())
    return (f"{name:<12} found {pct(s['hit_rate'])} of {s['frames']} frames   "
            f"wrong place {s['wrong_place']}   on hidden frames {s['on_hidden']}   {err}\n"
            f"{'':<12} by size: {sizes}")
