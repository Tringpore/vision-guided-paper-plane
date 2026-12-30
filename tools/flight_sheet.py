"""Frame sheet of a flight: the saved frames in a grid, each labelled with what the
tracker and the controller were doing at that moment.

    python tools/flight_sheet.py ~/recordings/fly_143738            # -> ~/recordings/fly_143738_sheet.jpg
    python tools/flight_sheet.py fly_143738 --zoom                  # crop around the plane's path
    python tools/flight_sheet.py fly_143738 --from -0.5 --to 4      # seconds from the release
    python tools/flight_sheet.py fly_143738 --tiles 24 --cols 4 -o sheet.jpg

A bare name (fly_143738) is looked for in ~/recordings, then in the current folder.
Runs on the Pi (.venv-cam) and the laptop: only OpenCV and NumPy.

Each tile shows:
  - time from the release (s), the phase (arm / spinup / wait / settle / guide / done),
  - the tracker: TRACKING (red circle), COASTING (yellow circle = the filter's guess,
    no fix this frame) or LOST, and the cue that found it (colour / motion / learned),
  - the commanded throttle (bar) and steering (arrow, L/R and value),
  - the plane's width in pixels and the range estimate, the roll reading,
  - the controller's note when it says something (lost grace, bank limit, ...),
  - the target (green cross) and the plane's recent path (dots).
The sheet's top lines give the run's settings and a summary (frames tracked, closest
approach to the target in the picture, when the plane was last seen).

Frames come from <run>_frames/NNNNNN.jpg (fly.py --save-frames N), which are numbered
by log row, so the labels match the picture exactly. Without them the .mp4 is used,
which can be a few frames off the log (the video has frames the log doesn't).
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

# colours (BGR)
RED, YELLOW, GREEN, WHITE = (40, 40, 230), (0, 210, 255), (60, 220, 60), (245, 245, 245)
GREY, DARK, PANEL = (170, 170, 170), (25, 25, 25), (38, 38, 38)
BLUE, ORANGE = (230, 160, 40), (0, 140, 255)
STATUS = {"tracking": ("TRACKING", RED), "coasting": ("COASTING (guess)", YELLOW),
          "searching": ("LOST", GREY)}
PHASE_COL = {"guide": GREEN, "settle": (120, 220, 120), "spinup": ORANGE, "wait": ORANGE,
             "roll": ORANGE, "arm": GREY, "connect": GREY, "done": GREY}
FONT, BOLD = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX
RELEASED = ("settle", "guide", "roll")       # the first row in one of these = the release


def num(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def find_run(arg):
    """'fly_143738', '.../fly_143738', '.../fly_143738.csv' -> Path stem (no suffix)."""
    p = Path(arg).expanduser()
    if p.suffix in (".csv", ".json", ".mp4"):
        p = p.with_suffix("")
    for cand in (p, Path.home() / "recordings" / p.name, Path.cwd() / p.name):
        if cand.with_suffix(".csv").exists():
            return cand
    raise SystemExit(f"No log {p.name}.csv (looked in {p.parent}, ~/recordings and here).")


def load(stem):
    rows = list(csv.DictReader(open(stem.with_suffix(".csv"))))
    if not rows:
        raise SystemExit(f"{stem}.csv is empty.")
    for r in rows:
        r["i"] = int(r["frame"])
        r["t"] = num(r["t_s"]) or 0.0
    meta = {}
    if stem.with_suffix(".json").exists():
        meta = json.loads(stem.with_suffix(".json").read_text())
    return rows, meta


class Frames:
    """Log frame number -> image, from <stem>_frames/ or the video."""

    def __init__(self, stem):
        self.dir = Path(f"{stem}_frames")
        self.saved = {}
        if self.dir.is_dir():
            for f in self.dir.glob("*.jpg"):
                if f.stem.isdigit():
                    self.saved[int(f.stem)] = f
        self.video = None
        if not self.saved and stem.with_suffix(".mp4").exists():
            self.video = cv2.VideoCapture(str(stem.with_suffix(".mp4")))
            self.count = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"No {self.dir.name}/: using the video (labels may be a few frames off).", file=sys.stderr)
        if not self.saved and self.video is None:
            raise SystemExit(f"No {self.dir.name}/ and no {stem.name}.mp4 to take pictures from.")

    def available(self, lo, hi):
        if self.saved:
            return sorted(i for i in self.saved if lo <= i <= hi)
        return list(range(max(lo, 0), min(hi, self.count - 1) + 1))

    def get(self, i):
        if self.saved:
            return cv2.imread(str(self.saved[i]))
        self.video.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = self.video.read()
        return img if ok else None


def text(img, s, org, scale, col=WHITE, thick=1, font=FONT):
    cv2.putText(img, s, org, font, scale, col, thick, cv2.LINE_AA)
    return org[0] + cv2.getTextSize(s, font, scale, thick)[0][0]


def chip(img, s, org, scale, fg, bg, thick=1, font=BOLD):
    """Text on a filled box; returns the x after it."""
    (w, h), base = cv2.getTextSize(s, font, scale, thick)
    x, y = org
    pad = max(3, int(h * 0.3))
    cv2.rectangle(img, (x, y - h - pad), (x + w + 2 * pad, y + base), bg, -1)
    cv2.putText(img, s, (x + pad, y), font, scale, fg, thick, cv2.LINE_AA)
    return x + w + 2 * pad


def throttle_bar(img, x, y, w, h, thr, scale):
    cv2.rectangle(img, (x, y), (x + w, y + h), (90, 90, 90), 1)
    if thr is not None:
        f = min(max(thr, 0.0), 1.0)
        col = GREEN if f > 0 else GREY
        cv2.rectangle(img, (x + 1, y + 1), (x + 1 + int((w - 2) * f), y + h - 1), col, -1)
    return text(img, f"{thr:.2f}" if thr is not None else "-", (x + w + 6, y + h - 2), scale)


def steer_gauge(img, x, y, w, h, st, scale):
    """A horizontal gauge, centre = straight; filled towards the side it steers."""
    cv2.rectangle(img, (x, y), (x + w, y + h), (90, 90, 90), 1)
    cx = x + w // 2
    cv2.line(img, (cx, y - 2), (cx, y + h + 2), WHITE, 1)
    if st is not None and abs(st) > 1e-3:
        f = max(-1.0, min(1.0, st))
        end = cx + int((w // 2 - 1) * f)
        cv2.rectangle(img, (min(cx, end), y + 2), (max(cx, end), y + h - 2), BLUE, -1)
    side = "" if st is None or abs(st) < 1e-3 else (" R" if st > 0 else " L")
    return text(img, ("-" if st is None else f"{st:+.2f}") + side, (x + w + 6, y + h - 2), scale)


def pick(rows, frames, a, release_i):
    """Which log frames to show."""
    by_t = [(r["t"], r["i"]) for r in rows]
    t_rel = next((r["t"] for r in rows if r["i"] == release_i), None) if release_i is not None else None
    seen = [r for r in rows if r["status"] == "tracking" and num(r["x"]) is not None]
    if a.all:
        lo_t, hi_t = rows[0]["t"], rows[-1]["t"]
    elif t_rel is not None:
        after = [r["t"] for r in seen if r["t"] >= t_rel]
        # default start: just before the release, or before the first fix if that comes later
        # (a rail launch: the plane only appears once the latch has opened)
        lo_t = t_rel + a.t_from if a.t_from is not None else max(t_rel, min(after, default=t_rel)) - 0.3
        last = max(after, default=t_rel + 2.5)
        hi_t = t_rel + a.t_to if a.t_to is not None else last + 0.5
    else:                       # never released (e.g. a dry run that stopped early): the whole run
        lo_t, hi_t = rows[0]["t"], rows[-1]["t"]
    lo = min((i for t, i in by_t if t >= lo_t), default=rows[0]["i"])
    hi = max((i for t, i in by_t if t <= hi_t), default=rows[-1]["i"])
    cand = frames.available(lo, hi)
    if not cand:
        raise SystemExit(f"No saved frames between log frames {lo} and {hi}.")
    if len(cand) <= a.tiles:
        return cand
    idx = np.linspace(0, len(cand) - 1, a.tiles).round().astype(int)
    return [cand[k] for k in sorted(set(idx))]


def zoom_box(rows, chosen, tgt, full_w, full_h):
    """One crop (full-size px) around the plane's path in the shown frames, and the target."""
    lo, hi = chosen[0], chosen[-1]
    pts = [(num(r["x"]), num(r["y"]), num(r["width"]) or 40) for r in rows
           if lo <= r["i"] <= hi and r["status"] in ("tracking", "coasting") and num(r["x"]) is not None]
    if not pts:
        return None
    use_tgt = tgt and not (abs(tgt[0]) < 1 and abs(tgt[1]) < 1)      # 0,0 = no real target
    xs = [p[0] for p in pts] + ([tgt[0]] if use_tgt else [])
    ys = [p[1] for p in pts] + ([tgt[1]] if use_tgt else [])
    pad = max(150, max(p[2] for p in pts))
    x0, x1 = min(xs) - pad, max(xs) + pad
    y0, y1 = min(ys) - pad, max(ys) + pad
    w = max(x1 - x0, 640.0)
    h = max(y1 - y0, w * 9 / 16)
    w = max(w, h * 16 / 9)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = min(w, full_w), min(h, full_h)
    x0 = int(min(max(cx - w / 2, 0), full_w - w))
    y0 = int(min(max(cy - h / 2, 0), full_h - h))
    return x0, y0, int(w), int(h)


def tile(img, r, rows_by_i, t_rel, tgt, crop, full_w, tile_w, path_s):
    """One labelled tile: the picture with the overlay, and a panel of numbers above it."""
    s_img = img.shape[1] / full_w                  # saved frame px per full-size px
    if crop:
        x0, y0, cw, ch = crop
        img = img[int(y0 * s_img):int((y0 + ch) * s_img), int(x0 * s_img):int((x0 + cw) * s_img)]
    else:
        x0 = y0 = 0
    k = tile_w / img.shape[1]                      # tile px per saved-frame px
    pic = cv2.resize(img, (tile_w, int(round(img.shape[0] * k))), interpolation=cv2.INTER_AREA)

    def to_px(x, y):
        return int(round((x - x0) * s_img * k)), int(round((y - y0) * s_img * k))

    z = tile_w / 640.0                             # text and line scale
    lw = max(1, int(round(2 * z)))
    # recent path: the tracked / coasting positions over the last path_s seconds
    for q in rows_by_i.values():
        if r["t"] - path_s <= q["t"] < r["t"] and q["status"] in ("tracking", "coasting") \
                and num(q["x"]) is not None:
            cv2.circle(pic, to_px(num(q["x"]), num(q["y"])), max(2, int(3 * z)),
                       RED if q["status"] == "tracking" else YELLOW, -1, cv2.LINE_AA)
    if tgt:
        tx, ty = to_px(*tgt)
        cv2.drawMarker(pic, (tx, ty), (0, 0, 0), cv2.MARKER_CROSS, int(34 * z), lw + 2, cv2.LINE_AA)
        cv2.drawMarker(pic, (tx, ty), GREEN, cv2.MARKER_CROSS, int(30 * z), lw, cv2.LINE_AA)
    st_name, st_col = STATUS.get(r["status"], (r["status"].upper(), GREY))
    if num(r["x"]) is not None and r["status"] in ("tracking", "coasting"):
        px, py = to_px(num(r["x"]), num(r["y"]))
        rad = max(int(14 * z), int((num(r["width"]) or 30) * s_img * k * 0.6))
        cv2.circle(pic, (px, py), rad, (0, 0, 0), lw + 2, cv2.LINE_AA)
        cv2.circle(pic, (px, py), rad, st_col, lw, cv2.LINE_AA)
        if r["cue"] and r["status"] == "tracking":
            chip(pic, r["cue"], (px + rad + int(4 * z), py + int(6 * z)), 0.5 * z, DARK, st_col, 1, FONT)

    # panel above the picture
    fs, fb = 0.52 * z, 0.62 * z
    lh = int(26 * z)
    panel = np.full((int(lh * 3.4), tile_w, 3), PANEL, np.uint8)
    y = lh - int(4 * z)
    tr = r["t"] - t_rel if t_rel is not None else r["t"]
    x = text(panel, f"{'+' if tr >= 0 else ''}{tr:.2f} s", (int(8 * z), y), fb, WHITE, max(1, int(z * 1.5)), BOLD)
    x = chip(panel, r["phase"].upper(), (x + int(10 * z), y), fs, DARK, PHASE_COL.get(r["phase"], GREY))
    label = st_name + (f"  {r['cue']}" if r["status"] == "tracking" and r["cue"] else "")
    x = chip(panel, label, (x + int(8 * z), y), fs, DARK, st_col)
    text(panel, f"f{r['i']}", (tile_w - int(58 * z), y), fs, GREY)
    # line 2: throttle and steering
    y2 = y + lh
    bh, bw = int(13 * z), int(110 * z)
    x = text(panel, "thr", (int(8 * z), y2), fs, GREY)
    x = throttle_bar(panel, x + int(6 * z), y2 - bh + int(2 * z), bw, bh, num(r["throttle"]), fs)
    x = text(panel, "steer", (x + int(16 * z), y2), fs, GREY)
    steer_gauge(panel, x + int(6 * z), y2 - bh + int(2 * z), bw, bh, num(r["steering"]), fs)
    # line 3: width, range, roll, note
    y3 = y2 + lh
    bits = []
    if num(r["width"]) is not None and r["status"] != "searching":
        bits.append(f"w {num(r['width']):.0f}px")
    if num(r["range_m"]) is not None:
        bits.append(f"range {num(r['range_m']):.1f}m")
    if num(r["roll"]) is not None and r["status"] == "tracking":
        bits.append(f"roll {num(r['roll']):+.0f}")
    i_st, i_th = num(r.get("i_steer")), num(r.get("i_throttle"))     # integral terms (logs from 24 Nov)
    if (i_st or 0) != 0 or (i_th or 0) != 0:
        bits.append(f"I st {i_st or 0:+.2f} thr {i_th or 0:+.2f}")
    x = text(panel, "  ".join(bits), (int(8 * z), y3), fs, WHITE)
    note = (r.get("note") or "").strip()
    if note == (r.get("cue") or "").strip():
        note = ""                                  # just the cue again
    if note:
        room = tile_w - x - int(16 * z)
        while note and cv2.getTextSize(note, FONT, fs * 0.9, 1)[0][0] > room:
            note = note[:-2]
        text(panel, note, (x + int(12 * z), y3), fs * 0.9, (150, 200, 255))
    return np.vstack([panel, pic])


def summary(rows, meta, release_i, tgt):
    fl = meta.get("flight", {})
    t_rel = next((r["t"] for r in rows if r["i"] == release_i), None) if release_i is not None else None
    after = [r for r in rows if t_rel is None or r["t"] >= t_rel]
    fixes = [r for r in after if r["status"] == "tracking" and num(r["x"]) is not None]
    cues = {}
    for r in fixes:
        cues[r["cue"] or "-"] = cues.get(r["cue"] or "-", 0) + 1
    lines = []
    cam = f"shutter {meta.get('shutter_us', '?')}us gain {meta.get('gain', '?')} " \
          f"awb {meta.get('awb_gains', '?')} brightness {meta.get('brightness', '?')}"
    lines.append(f"{fl.get('launch', '?')} launch | colours {fl.get('config', '?')} | "
                 f"control {fl.get('control', '?')} | {cam}")
    g = fl.get("guidance", {})
    lines.append(f"target {tgt[0]:.0f},{tgt[1]:.0f}" if tgt else "no target")
    lines[-1] += (f" | kp_y {g.get('kp_y')} kd_y {g.get('kd_y')}"
                  + (f" ki_y {g.get('ki_y')}" if g.get("ki_y") else "")
                  + f" | kp_z {g.get('kp_z')} kd_z {g.get('kd_z')}"
                  + (f" ki_z {g.get('ki_z')}" if g.get("ki_z") else "")
                  + f" | max steer {fl.get('max_steering')} | throttle {g.get('min_throttle')}-{g.get('max_throttle')}"
                  if g else "")
    if fixes:
        last = fixes[-1]["t"] - (t_rel or 0)
        s = (f"after release: {len(fixes)}/{len(after)} frames tracked ("
             + ", ".join(f"{k} {v}" for k, v in sorted(cues.items(), key=lambda kv: -kv[1]))
             + f"), last seen {'+' if last >= 0 else ''}{last:.2f} s")
        if tgt:
            best = min(fixes, key=lambda r: math.hypot(num(r["x"]) - tgt[0], num(r["y"]) - tgt[1]))
            d = math.hypot(num(best["x"]) - tgt[0], num(best["y"]) - tgt[1])
            s += (f" | closest to target in the picture {d:.0f}px at +{best['t'] - (t_rel or 0):.2f} s"
                  f" (width {num(best['width']) or 0:.0f}px; same pixel is not a hit unless at the target's range)")
        lines.append(s)
    else:
        lines.append(f"after release: the plane was never tracked ({len(after)} frames)")
    lc = fl.get("light_check", {})
    if lc.get("warning"):
        w = lc["warning"].replace("WARNING:", "").strip().split(":")[0]
        lines.append(f"light check: {w}")
    if tgt and abs(tgt[0]) < 1 and abs(tgt[1]) < 1:
        lines.append("WARNING: target 0,0 = the top-left corner (was --target-px set?)")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description="Labelled frame sheet of a flight (frames + tracker + commands).")
    p.add_argument("run", help="fly_HHMMSS, or a path to it (with or without .csv)")
    p.add_argument("-o", "--out", help="output .jpg (default: <run>_sheet.jpg next to the run)")
    p.add_argument("--zoom", action="store_true", help="crop around the plane's path (and the target)")
    p.add_argument("--from", dest="t_from", type=float, metavar="S",
                   help="start, s from the release (default: 0.3 s before the release or the first fix after it)")
    p.add_argument("--to", dest="t_to", type=float, metavar="S",
                   help="end, s from the release (default: 0.5 s after the last fix)")
    p.add_argument("--all", action="store_true", help="the whole run, arm to the end")
    p.add_argument("--tiles", type=int, default=16, help="most frames to show (default 16)")
    p.add_argument("--cols", type=int, default=4, help="tiles per row (default 4)")
    p.add_argument("--tile-width", type=int, default=640, help="tile width in px (default 640)")
    p.add_argument("--path", type=float, default=1.0, metavar="S", help="dots for the last S s of the path")
    a = p.parse_args(argv)

    stem = find_run(a.run)
    rows, meta = load(stem)
    frames = Frames(stem)
    # the log's x, y are full camera pixels; the note's width/height are the video's
    # (half size when scale_from_camera = 0.5)
    sc = float(meta.get("scale_from_camera") or 1.0)
    full_w = float(meta.get("width") or 1152) / sc if meta.get("width") else 2304.0
    full_h = float(meta.get("height") or 648) / sc if meta.get("height") else 1296.0
    fl = meta.get("flight", {})
    tgt = fl.get("target_px")
    if not tgt:
        tx, ty = num(rows[-1].get("target_x")), num(rows[-1].get("target_y"))
        tgt = [tx, ty] if tx is not None and ty is not None else None
    release_i = next((r["i"] for r in rows if r["phase"] in RELEASED), None)
    t_rel = next((r["t"] for r in rows if r["i"] == release_i), None) if release_i is not None else None

    chosen = pick(rows, frames, a, release_i)
    crop = zoom_box(rows, chosen, tgt, full_w, full_h) if a.zoom else None
    if a.zoom and crop is None:
        print("--zoom: the plane wasn't tracked in these frames; showing the whole picture.", file=sys.stderr)
    by_i = {r["i"]: r for r in rows}
    tiles = []
    for i in chosen:
        img = frames.get(i)
        if img is None or i not in by_i:
            continue
        tiles.append(tile(img, by_i[i], by_i, t_rel, tgt, crop, full_w, a.tile_width, a.path))
    if not tiles:
        raise SystemExit("No frames could be read.")
    gap = 6
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0] + gap, 0, gap, cv2.BORDER_CONSTANT, value=DARK)
             for t in tiles]
    while len(tiles) % a.cols:
        tiles.append(np.full_like(tiles[0], DARK))
    grid = np.vstack([np.hstack(tiles[k:k + a.cols]) for k in range(0, len(tiles), a.cols)])

    # header: title, settings, summary, legend
    z = a.tile_width / 640.0
    info = summary(rows, meta, release_i, tgt)
    lh = int(30 * z)
    head = np.full((int(lh * (len(info) + 2.6)), grid.shape[1], 3), DARK, np.uint8)
    y = int(lh * 1.1)
    x = text(head, stem.name, (int(12 * z), y), 0.95 * z, WHITE, max(1, int(2 * z)), BOLD)
    sub = f"{len(chosen)} frames" + (", zoomed" if crop else "") + \
          (f", times from the release (log frame {release_i})" if t_rel is not None else ", never released")
    text(head, sub, (x + int(16 * z), y), 0.6 * z, GREY)
    for k, line in enumerate(info):
        col = (80, 80, 255) if line.startswith("WARNING") else ((150, 200, 255) if line.startswith("light")
                                                                  else WHITE)
        text(head, line, (int(12 * z), y + lh * (k + 1)), 0.55 * z, col)
    yl = y + lh * (len(info) + 1)
    x = int(12 * z)
    cv2.circle(head, (x + int(8 * z), yl - int(6 * z)), int(8 * z), RED, max(1, int(2 * z)))
    x = text(head, "tracking (cue: colour / motion / learned)", (x + int(22 * z), yl), 0.55 * z)
    cv2.circle(head, (x + int(22 * z), yl - int(6 * z)), int(8 * z), YELLOW, max(1, int(2 * z)))
    x = text(head, "coasting = the filter's guess, no fix", (x + int(36 * z), yl), 0.55 * z)
    cv2.drawMarker(head, (x + int(24 * z), yl - int(6 * z)), GREEN, cv2.MARKER_CROSS, int(18 * z), 2)
    x = text(head, "target", (x + int(38 * z), yl), 0.55 * z)
    cv2.circle(head, (x + int(20 * z), yl - int(6 * z)), int(3 * z), RED, -1)
    x = text(head, f"path, last {a.path:g} s", (x + int(30 * z), yl), 0.55 * z)
    text(head, "| thr = throttle commanded, steer = steering commanded (L/R)", (x + int(16 * z), yl), 0.55 * z,
         GREY)

    sheet = np.vstack([head, grid])
    out = Path(a.out) if a.out else Path(f"{stem}_{'zoom_' if crop else ''}sheet.jpg")
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{out} ({sheet.shape[1]}x{sheet.shape[0]}, {len(chosen)} frames)")
    return out


if __name__ == "__main__":
    main()
