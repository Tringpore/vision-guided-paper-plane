"""Scenery that looks like the plane: find it before the flight, save it, load it in fly.py.

The tracker's scenery guard (vision/tracker.py, static_guard) stops the tracker
JUMPING onto a spot of the picture that only looks like the plane, such as the
red barrier rope next to the teal glass of a door (22 Nov 2026, fly_170303,
fly_170643, fly_172529). The tracker learns those spots while it waits for the
throw, but it needs two full sweeps of the picture (~2 s) and a launch that
comes early or a slow Pi (power dips) can cut that short (fly_173219).

This module does the same sweep on frames of the empty scene before the
flight (pi/pick_config.py does it for the colour file it recommends,
pi/scene_check.py on its own) and saves the result next to camera.json:

    <recordings>/scenery.json   {"cells": [[cx, cy], ...], "pairs": [...], "camera": {...}, ...}

fly.py loads it at the start, so the guard knows those spots from the first
frame. The file is only used with the same colour file and the same locked
camera settings (white balance, shutter, focus) - a new `record.py check`
makes it stale, and fly.py says so.
"""

import json
import math
import time
from pathlib import Path

from vision.detector import Detector

FILE = "scenery.json"
SAME_CAMERA = ("awb_gains", "shutter_us", "lens_position")       # what changes where the false pairs are


def tiles(width, height, tile=400, cell=48):
    """The same overlapping tiles the tracker sweeps (Tracker._scenery_tiles)."""
    step = max(tile - 2 * cell, 1)
    xs = sorted({min(x, max(width - tile, 0)) for x in range(0, width, step)})
    ys = sorted({min(y, max(height - tile, 0)) for y in range(0, height, step)})
    return [(x, y, x + tile, y + tile) for y in ys for x in xs]


def track_colours(cfg, relax_tracking):
    """The colour limits the tracker uses around the plane: the relaxed ones with
    --relax-tracking (tracker.track_colours in the colour file), else the file's own."""
    tr = cfg.get("tracker", {})
    return (tr.get("track_colours") or None) if relax_tracking else None


def scan(frames, cfg, relax_tracking=False, checker=None, hits=2, cell=48, tile=400):
    """Sweep every frame of an empty scene in full-size tiles with the tracking colours.

    Returns (cells, pairs): cells = sorted [cx, cy] grid cells (cell px) where a
    wing pair turned up in at least `hits` frames; pairs = one example pair per
    such cell: {"x", "y", "w", "frames", "p"} (p = the plane checker's score,
    None without a checker; >= 0.5 means the checker would take it for the plane).
    """
    det = Detector(cfg)
    colours = track_colours(cfg, relax_tracking)
    seen, example = {}, {}
    for i, img in enumerate(frames):
        H, W = img.shape[:2]
        for roi in tiles(W, H, tile, cell):
            res = det.detect(img, roi=roi, find_target=False, learn=False, scale=1.0, motion=False,
                             colours=colours)
            for d in res.plane_colour:
                c = (int(d.cx // cell), int(d.cy // cell))
                seen.setdefault(c, set()).add(i)
                example.setdefault(c, (img, d))
    cells = sorted(c for c, f in seen.items() if len(f) >= hits)
    pairs = []
    for c in cells:
        img, d = example[c]
        p = None
        if checker is not None:
            p = round(float(checker.prob(img, d.cx, d.cy, d.w)), 2)
        pairs.append({"x": round(d.cx), "y": round(d.cy), "w": round(d.w), "frames": len(seen[c]), "p": p})
    return [list(c) for c in cells], pairs


def save(recordings, cells, pairs, settings, config_name, relax_tracking, n_frames, cell=48):
    path = Path(recordings) / FILE
    note = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "made_by": "vision/scenery.py",
            "config": Path(config_name).name, "relax_tracking": bool(relax_tracking),
            "cell_px": cell, "frames": n_frames, "cells": cells, "pairs": pairs,
            "camera": {k: (settings or {}).get(k) for k in SAME_CAMERA}}
    path.write_text(json.dumps(note, indent=1))
    return path


def load(recordings, settings, config_name, relax_tracking, cell=48):
    """(cells, message). cells is None when the file is missing or doesn't match the
    flight (another colour file, other camera settings, other tracking colours)."""
    path = Path(recordings) / FILE
    if not path.exists():
        return None, f"no {path}: the guard learns scenery while waiting (run pi/pick_config.py to have it ready)"
    note = json.loads(path.read_text())
    why = []
    if note.get("config") != Path(config_name).name:
        why.append(f"made for {note.get('config')}, not {Path(config_name).name}")
    if bool(note.get("relax_tracking")) != bool(relax_tracking):
        why.append("made " + ("with" if note.get("relax_tracking") else "without") + " --relax-tracking")
    cam = note.get("camera", {})
    for k in SAME_CAMERA:
        if settings and cam.get(k) is not None and cam.get(k) != settings.get(k):
            why.append(f"camera {k} was {cam.get(k)}, now {settings.get(k)}")
    if note.get("cell_px", cell) != cell:
        why.append("other cell size")
    if why:
        return None, f"{path} not used ({'; '.join(why)}): run pi/pick_config.py again"
    return [tuple(c) for c in note.get("cells", [])], (
        f"{len(note.get('cells', []))} scenery spot(s) from {path.name} ({note.get('made')})")


def report(cells, pairs, target_px=None, near_px=150):
    """Lines saying what was found, for the person at the venue. The first line is the verdict."""
    if not cells:
        return ["SCENE CHECK: OK - nothing in the empty scene looks like the plane (full-size check)."]
    passing = [q for q in pairs if q["p"] is not None and q["p"] >= 0.5]
    near = [q for q in passing if target_px is not None
            and math.hypot(q["x"] - target_px[0], q["y"] - target_px[1]) < near_px]
    if near:
        verdict = (f"SCENE CHECK: CAUTION - {len(near)} spot(s) that pass the plane checker are near the target. "
                   "The guard will keep the tracker from jumping there; if the colour gains just changed "
                   "(record.py check), the old ones were safer.")
    elif passing or len(cells) >= 5:
        verdict = (f"SCENE CHECK: CAUTION - {len(cells)} spot(s) look like a wing pair"
                   + (f", {len(passing)} pass the plane checker" if passing else "")
                   + ". The guard will keep the tracker from jumping there.")
    else:
        verdict = f"SCENE CHECK: OK - {len(cells)} harmless spot(s) (the plane checker rejects them)."
    lines = [verdict, f"Scenery: {len(cells)} spot(s) in the empty scene look like a wing pair at full size:"]
    for q in pairs:
        risky = q["p"] is not None and q["p"] >= 0.5
        near = target_px is not None and math.hypot(q["x"] - target_px[0], q["y"] - target_px[1]) < near_px
        lines.append(f"  ({q['x']}, {q['y']}) {q['w']} px wide, in {q['frames']} frames"
                     + (f", checker {q['p']:.2f}" + (" - PASSES the checker" if risky else "") if q["p"] is not None else "")
                     + (" - NEAR THE TARGET" if near else ""))
    lines.append("  With the scenery file, fly.py will not let the tracker jump onto these spots (only reach them"
                 " from the plane's own predicted path).")
    if any(q["p"] is not None and q["p"] >= 0.5 for q in pairs):
        lines.append("  Spots that pass the checker are the dangerous ones (e.g. the red rope by the glass door"
                     " under a blue white balance).")
    return lines
