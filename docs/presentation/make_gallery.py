"""Labelled flight stories (successes and failures) and labelled explainer
pictures for docs/presentation/README.md section 13 and the slides.

    python3 docs/presentation/make_gallery.py            # everything
    python3 docs/presentation/make_gallery.py stories    # or: videos, explainers

Every mark on a story frame is the Pi's own decision in that flight (drawn by
tools/flight_replay.py from the flight's log); the captions under each frame
add what happened, with the logged numbers. Needs the flights in
data/venue_1{6..9}nov and data/venue_20nov (not in git). Use the system python3
(its OpenCV writes H.264).
"""

import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "pi"))

import flight_replay  # noqa: E402

IMG, VID = HERE / "img", HERE / "video"
FONT_DIR = Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf"
INK, INK2, GOOD, BAD = (19, 35, 58), (82, 81, 78), (0, 120, 60), (190, 40, 40)


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def wrap(draw, text, fnt, width):
    lines, line = [], ""
    for word in text.split():
        t = (line + " " + word).strip()
        if draw.textlength(t, font=fnt) <= width:
            line = t
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


def rows_of(video):
    return list(csv.DictReader(open(Path(video).with_suffix(".csv"))))


def numbers(r):
    """One line of what the log says on this frame."""
    out = [f"t {float(r['t_s']):.2f} s", r["phase"].upper(), {"tracking": "seen", "coasting": "predicted",
                                                             "searching": "searching"}.get(r["status"], r["status"])]
    if r["ye_m"]:
        out.append(f"{abs(float(r['ye_m'])):.2f} m {'right' if float(r['ye_m']) > 0 else 'left'}, "
                   f"{abs(float(r['ze_m'])):.2f} m {'above' if float(r['ze_m']) > 0 else 'below'}")
    st = float(r["steering"])
    out.append(f"throttle {float(r['throttle']):.2f}, steering {st:+.2f}"
               + (" (turn left)" if st > 0 else " (turn right)" if st < 0 else ""))
    return " · ".join(out)


# ---- flight stories ----

STORIES = [
    dict(fly="fly_172753", day="19nov", verdict=True, slug="success_through_target_fly_172753",
         title="Success: steered down through the target (19 Nov)",
         segment=(4.2, 7.8),
         frames=[(131, "Thrown in. Colour finds the wing pair: SEEN (green ring, 175 px wide).", []),
                 (159, "GUIDE. 0.8 m left of the aim line and 1.3 m above: steer right, throttle at trim.", []),
                 (187, "Coming down onto the target. The bank limit trims the steering (+0.30 to +0.12).", []),
                 (201, "At the target: 33 px away, 0.10 m right and 0.16 m below. Far plane: 23-29 px wide.", [])]),
    dict(fly="fly_172523", day="18nov", verdict=True, slug="success_motion_carries_fly_172523",
         title="Success: motion carries the far plane to the target (18 Nov)",
         segment=(5.0, 7.3),
         frames=[(163, "SETTLE after the throw: straight, fixed power. Seen by colour.", []),
                 (171, "GUIDE: 0.57 m right, 0.54 m above. Steering at its cap (-0.30), full throttle.", []),
                 (180, "Colour lost in the bank: MOTION holds the track. 0.03 m right, 0.06 m above.", []),
                 (215, "Passed the target, then landed: 2 seen frames at the floor line, motors off.", [])]),
    dict(fly="fly_182024", day="16nov", verdict=False, slug="failure_roll_into_floor_fly_182024",
         title="Failure: full steering held, the plane rolled into the floor (16 Nov)",
         segment=(4.6, 7.2),
         frames=[(150, "SETTLE: seen by colour, close (191 px wide). Full power.", []),
                 (162, "GUIDE asks for +0.40 steering (turn left) and holds it.", []),
                 (174, "Banking hard. The wing pair breaks the rules: motion only, no roll measured.", []),
                 (186, "Banked past -80 deg (measured later in the saved pictures). The tracker only predicts (orange); the plane goes down.", [])]),
    dict(fly="fly_133413", day="17nov", verdict=False, slug="failure_red_shirt_fly_133413",
         title="Failure: locked onto a red shirt behind the glass door (17 Nov)",
         segment=(1.4, 3.6),
         frames=[(51, "WAIT: the tracker locks onto a red shirt behind the door: pink shirt + teal glass = a 'wing pair'.",
                  [((316, 312), "shirt", (0, 0, 255))]),
                 (64, "GUIDE steers toward the shirt: 2.9 m left. Checker v4 accepted it.",
                  [((316, 312), "shirt", (0, 0, 255))]),
                 (84, "The real plane flies in at the top. Ignored: the track is already on the shirt.",
                  [((316, 312), "shirt", (0, 0, 255)), ((500, 40), "real plane", (0, 255, 0))]),
                 (97, "Still steering at the shirt while the plane banks away.",
                  [((316, 312), "shirt", (0, 0, 255)), ((555, 90), "real plane", (0, 255, 0))])]),
    dict(fly="fly_145612", day="20nov", verdict=False, slug="failure_climb_out_fly_145612",
         title="Failure: full settle power, the plane climbed out of the picture (20 Nov)",
         segment=(4.8, 7.8),
         frames=[(155, "SETTLE at full power (1.00) right after the throw. Seen, 261 px wide.", []),
                 (161, "Still climbing: 48 px from the top edge.", []),
                 (175, "Left the top of the picture. Only predictions now; lost grace keeps the motors on.", []),
                 (228, "Never seen again: grace over, motors off. Fix: settle at 0.35, trim 0.3.", [])]),
]

TILE_W = 640


def story(spec):
    video = REPO / "data" / f"venue_{spec['day']}" / "flights" / f"{spec['fly']}.mp4"
    rows = rows_of(video)
    want = [f for f, _, _ in spec["frames"]]
    saved = flight_replay.render(video, None, frames_out=set(want), zoom=3)
    k = TILE_W / 1152
    cap_f, num_f, head_f = font(19, True), font(15), font(30, True)
    tiles = []
    for f, text, marks in spec["frames"]:
        img = saved[f][:648].copy()
        for (x, y), lab, col in marks:
            cv2.circle(img, (x, y), 30, col, 3)
            cv2.arrowedLine(img, (x + 120, y + 60 if y < 300 else y - 70), (x + 28, y + (14 if y < 300 else -14)),
                            col, 3, tipLength=0.2)
            ty = y + 82 if y < 300 else y - 82
            cv2.putText(img, lab, (x + 124, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, lab, (x + 124, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
        img = cv2.resize(img, (TILE_W, int(648 * k)), interpolation=cv2.INTER_AREA)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d0 = ImageDraw.Draw(pil)
        lines = wrap(d0, text, cap_f, TILE_W - 24)
        nlines = wrap(d0, f"frame {f} · " + numbers(rows[f]), num_f, TILE_W - 24)
        cap_h = 16 + 26 * len(lines) + 20 * len(nlines) + 10
        tile = Image.new("RGB", (TILE_W, pil.height + cap_h), (247, 246, 242))
        tile.paste(pil, (0, 0))
        d = ImageDraw.Draw(tile)
        y = pil.height + 10
        for ln in lines:
            d.text((12, y), ln, font=cap_f, fill=INK)
            y += 26
        for ln in nlines:
            d.text((12, y + 4), ln, font=num_f, fill=INK2)
            y += 20
        tiles.append(tile)
    h = max(t.height for t in tiles)
    gap = 12
    W = len(tiles) * TILE_W + (len(tiles) - 1) * gap
    out = Image.new("RGB", (W, h + 70), (255, 255, 255))
    d = ImageDraw.Draw(out)
    col = GOOD if spec["verdict"] else BAD
    d.rectangle([0, 0, 14, 56], fill=col)
    d.text((26, 10), spec["title"], font=head_f, fill=col)
    for i, t in enumerate(tiles):
        d.rectangle([i * (TILE_W + gap), 70, i * (TILE_W + gap) + TILE_W - 1, 70 + h], fill=(247, 246, 242))
        out.paste(t, (i * (TILE_W + gap), 70))
    path = IMG / f"story_{spec['slug']}.jpg"
    out.save(path, quality=84)
    return path


def story_video(spec, gif_width=400):
    video = REPO / "data" / f"venue_{spec['day']}" / "flights" / f"{spec['fly']}.mp4"
    t0, t1 = spec["segment"]
    out = VID / f"{spec['slug']}_slow2x.mp4"
    gif = VID / f"{spec['slug']}_slow2x.gif"
    flight_replay.render(video, out, start=t0, end=t1, slow=2, title=spec["title"] + ", 2x slow",
                         gif=gif, gif_width=gif_width, gif_step=3)
    return out, gif


# ---- explainers ----

def anatomy():
    """One tracked frame with every element the tracker draws, labelled: the whole
    picture on the left, a 3x zoom around the plane on the right."""
    from vision.detector import Detector
    from vision.tracker import Tracker
    import pi_view
    video = REPO / "data/venue_20nov/flights/fly_164340.mp4"
    rows = rows_of(video)
    # a guided frame tracked by colour, the plane clear of the target
    def good(r):
        return (r["phase"] == "guide" and r["cue"] == "colour" and r["width"] and float(r["width"]) >= 30
                and 55 <= math.hypot(float(r["x"]) - float(r["target_x"]),
                                      float(r["y"]) - float(r["target_y"])) <= 320)
    cfg, _ = pi_view.tracker_config(pi_view.build_parser().parse_args(
        ["--track", str(REPO / "config/detector_pinkblue_evening.json")]))
    tr = Tracker(Detector(cfg), cfg)
    cap = cv2.VideoCapture(str(video))
    kept, want = None, None
    for i in range(len(rows)):
        ok, img = cap.read()
        if not ok:
            break
        big = cv2.resize(img, (2304, 1296), interpolation=cv2.INTER_LINEAR)
        s = tr.step(big, float(rows[i]["t_s"]))
        res = tr.last.get("result")
        if good(rows[i]) and tr.kf is not None and res is not None and res.plane_colour and tr.last.get("window"):
            kept, want = (big, s, dict(tr.last), tr.kf.x.copy(), tr.kf.P.copy()), i
            break
    big, s, last, x, P = kept
    r = rows[want]
    tx, ty = float(r["target_x"]), float(r["target_y"])
    hor = 700
    img = big.copy()
    marks = []      # (point, text, BGR)
    cv2.line(img, (0, hor), (2304, hor), (0, 220, 255), 3)
    cv2.drawMarker(img, (int(tx), int(ty)), (0, 0, 255), cv2.MARKER_CROSS, 50, 5)
    marks.append(((int(tx), int(ty)), "Target: the pixel guidance steers the plane to", (0, 0, 255)))
    if last.get("window"):
        x0, y0, x1, y1 = (int(v) for v in last["window"])
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 3)
        marks.append(((x1, y0), "Search window: only this square is searched; its size grows with the "
                                 "filter's uncertainty and the plane's width", (0, 255, 255)))
    res = last.get("result")
    if res is not None and res.plane_colour:
        dd = min(res.plane_colour, key=lambda d: (d.cx - x[0]) ** 2 + (d.cy - x[2]) ** 2)
        cv2.rectangle(img, (int(dd.cx - dd.w / 2), int(dd.cy - dd.h / 2)),
                      (int(dd.cx + dd.w / 2), int(dd.cy + dd.h / 2)), (0, 200, 0), 3)
        marks.append(((int(dd.cx - dd.w / 2), int(dd.cy + dd.h / 2)),
                      "Colour wing pair (green box): pink + cyan blobs that passed the pair rule and the plane checker",
                      (0, 200, 0)))
    ex, ey = x[0], x[2]
    sx, sy = math.sqrt(P[0, 0]), math.sqrt(P[2, 2])
    cv2.ellipse(img, (int(ex), int(ey)), (int(3 * sx + 4), int(3 * sy + 4)), 0, 0, 360, (255, 0, 255), 2)
    cv2.drawMarker(img, (int(ex), int(ey)), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 22, 3)
    marks.append(((int(ex + 3 * sx + 4), int(ey)), "Kalman estimate (white x) with its 3-sigma ellipse",
                  (255, 0, 255)))
    vx, vy = int(ex + x[1] * 0.2), int(ey + x[3] * 0.2)
    cv2.arrowedLine(img, (int(ex), int(ey)), (vx, vy), (255, 255, 0), 4, tipLength=0.2)
    marks.append(((vx, vy), "Velocity from the filter: where the plane will be in 0.2 s", (255, 255, 0)))
    cv2.line(img, (int(ex), int(ey)), (int(tx), int(ty)), (255, 255, 255), 2, cv2.LINE_AA)
    marks.append((((int(ex) + int(tx)) // 2, (int(ey) + int(ty)) // 2),
                  f"Error to correct: {abs(float(r['ye_m'])):.2f} m {'right' if float(r['ye_m']) > 0 else 'left'}, "
                  f"{abs(float(r['ze_m'])):.2f} m {'above' if float(r['ze_m']) > 0 else 'below'}", (230, 230, 230)))
    # zoom box around the plane and the target
    cx, cy = (ex + tx) / 2, (ey + ty) / 2
    half_w = max(abs(ex - tx) / 2 + 160, 300)
    half_h = half_w * 0.62
    zx0, zy0 = int(max(cx - half_w, 0)), int(max(cy - half_h, 0))
    zx1, zy1 = int(min(cx + half_w, 2304)), int(min(cy + half_h, 1296))
    zoom = img[zy0:zy1, zx0:zx1]
    ZW = 1100
    kz = ZW / zoom.shape[1]
    zoom = cv2.resize(zoom, (ZW, int(zoom.shape[0] * kz)), interpolation=cv2.INTER_CUBIC)
    full = img.copy()
    cv2.rectangle(full, (zx0, zy0), (zx1, zy1), (255, 255, 255), 6)
    FW = 760
    kf = FW / 2304
    full = cv2.resize(full, (FW, int(1296 * kf)), interpolation=cv2.INTER_AREA)
    W = FW + 20 + ZW + 560
    H = max(zoom.shape[0], full.shape[0] + 260) + 90
    out = Image.new("RGB", (W, H), (247, 246, 242))
    out.paste(Image.fromarray(cv2.cvtColor(full, cv2.COLOR_BGR2RGB)), (0, 90))
    out.paste(Image.fromarray(cv2.cvtColor(zoom, cv2.COLOR_BGR2RGB)), (FW + 20, 90))
    d = ImageDraw.Draw(out)
    d.text((12, 14), "Anatomy of one tracked frame", font=font(32, True), fill=INK)
    d.text((12, 56), f"fly_164340 (the second-best flight), frame {want}, t = {float(r['t_s']):.2f} s. "
                     "Left: the whole picture. Middle: zoom on the white box. Numbers: the flight's log.", font=font(19), fill=INK2)
    f2 = font(19)
    yy = full.shape[0] + 110
    for t in (f"Floor line (yellow): 2 SEEN frames at or below it = landed, motors off.",
              f"Range from the logged width: 1770 px x 0.4 m / {float(r['width']):.0f} px = {1770 * 0.4 / float(r['width']):.1f} m.",
              f"Sent to the DAC this frame: throttle {float(r['throttle']):.2f}, steering {float(r['steering']):+.2f}."):
        for ln in wrap(d, t, f2, FW - 20):
            d.text((12, yy), ln, font=f2, fill=INK)
            yy += 26
        yy += 10
    # callouts from the zoom to the right column
    colx = FW + 20 + ZW + 24
    yy = 110
    for (px, py), text, col in sorted(marks, key=lambda m: m[0][1]):
        zx = FW + 20 + (min(max(px, zx0), zx1 - 1) - zx0) * kz
        zy = 90 + (min(max(py, zy0), zy1 - 1) - zy0) * kz
        rgb = (col[2], col[1], col[0])
        lines = wrap(d, text, f2, 520)
        d.line([(zx, zy), (colx - 12, yy + 12)], fill=(40, 40, 40), width=5)
        d.line([(zx, zy), (colx - 12, yy + 12)], fill=rgb, width=2)
        d.ellipse([colx - 18, yy + 6, colx - 6, yy + 18], fill=rgb, outline=(40, 40, 40))
        for ln in lines:
            d.text((colx, yy), ln, font=f2, fill=INK)
            yy += 26
        yy += 18
    path = IMG / "anatomy_tracked_frame.jpg"
    out.save(path, quality=86)
    return path, want, s.status


def colour_vs_distance():
    """The plane at five sizes from the full-size flight pictures, raw and as the colour
    detector sees it, with the range its width gives."""
    from vision.detector import Detector, load_config
    det = Detector(load_config(REPO / "config/detector_pinkblue_evening.json"))
    picks = []
    targets = [150, 80, 45, 30, None]
    cands = []
    for csvf in sorted((REPO / "data/venue_20nov/flights").glob("fly_16*.csv")):
        fr_dir = csvf.with_name(csvf.stem + "_frames")
        if not fr_dir.exists():
            continue
        for r in csv.DictReader(open(csvf)):
            if r["status"] == "tracking" and r["x"] and r["width"] and (fr_dir / f"{int(r['frame']):06d}.jpg").exists():
                cands.append((float(r["width"]), csvf.stem, int(r["frame"]), float(r["x"]), float(r["y"]), r["cue"]))
    for t in targets:
        if t is None:       # far, colour lost: a motion-tracked frame (its logged width is only held)
            pool = [c for c in cands if c[5] == "motion" and c[0] <= 30]
            best = min(pool, key=lambda c: c[0])
        else:
            best = min([c for c in cands if c[5] == "colour"], key=lambda c: abs(c[0] - t) / t)
        picks.append(best)
    tiles = []
    for w, fly, f, x, y, cue in picks:
        img = cv2.imread(str(REPO / f"data/venue_20nov/flights/{fly}_frames/{f:06d}.jpg"))
        half = int(max(w * 0.9, 40))
        x0, y0 = int(max(x - half, 0)), int(max(y - half, 0))
        crop = img[y0:y0 + 2 * half, x0:x0 + 2 * half]
        res = det.detect(img, roi=(x0, y0, x0 + 2 * half, y0 + 2 * half), find_target=False, want_masks=True,
                         scale=1.0, motion=False)
        mask_img = (crop * 0.35).astype(np.uint8)
        for key, colr in (("wing_left", (255, 0, 255)), ("wing_right", (255, 255, 0))):
            m = res.masks.get(key)
            if m is not None:
                m = cv2.resize(m, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0 \
                    if m.shape[:2] != crop.shape[:2] else m > 0
                mask_img[m] = colr
        near = [p for p in res.plane_colour if math.hypot(p.cx - x, p.cy - y) < max(w, 30)]
        found = bool(near)
        w = near[0].w if found else None          # the pair box the detector measured here
        a = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_NEAREST if half < 60 else cv2.INTER_AREA)
        b = cv2.resize(mask_img, (300, 300), interpolation=cv2.INTER_NEAREST)
        tiles.append((a, b, 2 * half, found, fly, f, cue))
    cols = []
    f1, f2 = font(22, True), font(18)
    for a, b, w, found, fly, f, cue in tiles:
        col = Image.new("RGB", (300, 300 * 2 + 150), (247, 246, 242))
        col.paste(Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)), (0, 0))
        col.paste(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)), (0, 306))
        d = ImageDraw.Draw(col)
        d.text((10, 618), f"{w} x {w} camera px", font=f1, fill=INK)
        d.text((10, 646), "both wings' colours found" if found else "the flight held it by motion", font=f2, fill=INK2)
        d.text((10, 672), "wing pair FOUND" if found else "no pair: colour lost", font=f1,
               fill=GOOD if found else BAD)
        d.text((10, 702), f"{fly} f{f}, {cue}", font=font(14), fill=INK2)
        cols.append(col)
    W = len(cols) * 300 + (len(cols) - 1) * 14 + 200
    out = Image.new("RGB", (W, cols[0].height + 70), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((10, 12), "What colour sees as the plane gets smaller (full-size flight pictures)", font=font(30, True), fill=INK)
    d.text((10, 70 + 130), "camera\npicture", font=font(22, True), fill=INK2)
    d.text((10, 70 + 430), "what colour\nsees", font=font(22, True), fill=INK2)
    d.text((10, 70 + 470 + 40), "magenta = pink wing\ncyan = cyan wing", font=font(16), fill=INK2)
    for i, c in enumerate(cols):
        out.paste(c, (200 + i * 314, 70))
    path = IMG / "colour_vs_distance.jpg"
    out.save(path, quality=86)
    return path, [(t[2] and round(t[2]), t[3], t[4], t[5]) for t in tiles]


def run_colour():
    print(colour_vs_distance())


def checker_decisions():
    """What the plane checker is shown, and its answer, on crops it never saw (held-out model)."""
    from vision.verifier import PlaneVerifier
    ver = PlaneVerifier(str(REPO / "results/verifier/models/held7.onnx"), 96)
    base = REPO / "results/verifier/ds_held7/test_new"
    rng = np.random.default_rng(3)
    rows = []
    for cls in ("plane", "not_plane"):
        files = sorted((base / cls).rglob("*.jpg")) + sorted((base / cls).rglob("*.png"))
        scored = [(cv2.imread(str(p)), ver.prob(cv2.imread(str(p)), 48, 48, 48 / 1.3), cls) for p in files]
        typical = [scored[i] for i in rng.choice(len(scored), size=4, replace=False)]
        # the hardest: real planes with the lowest score, not-planes with the highest
        hard = sorted(scored, key=lambda t: t[1] if cls == "plane" else -t[1])[:4]
        stats = (sum((t[1] >= 0.5) == (cls == "plane") for t in scored), len(scored))
        rows.append((typical + hard, stats))
    T = 170
    W = 8 * (T + 10) + 220
    out = Image.new("RGB", (max(W, 1500), 2 * (T + 70) + 80), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((10, 12), "What the plane checker sees: 96 px crops of colour's candidates, and its answer "
                     "(held-out model, crops it never saw)", font=font(24, True), fill=INK)
    d.text((220 + 0 * (T + 10), 46), "4 picked at random", font=font(18, True), fill=INK2)
    d.text((220 + 4 * (T + 10), 46), "the 4 hardest (closest to fooling it)", font=font(18, True), fill=INK2)
    for ri, (row, (ok_n, n)) in enumerate(rows):
        y = 70 + ri * (T + 70)
        d.text((10, y + 40), "real\nplane" if ri == 0 else "not the\nplane", font=font(24, True), fill=INK2)
        d.text((10, y + 104), f"{ok_n}/{n} right", font=font(18), fill=INK2)
        for ci, (im, p, cls) in enumerate(row):
            x = 220 + ci * (T + 10)
            out.paste(Image.fromarray(cv2.cvtColor(cv2.resize(im, (T, T)), cv2.COLOR_BGR2RGB)), (x, y))
            ok = (p >= 0.5) == (cls == "plane")
            d.text((x + 4, y + T + 6), f"p = {p:.2f}", font=font(20, True), fill=INK)
            d.text((x + 4, y + T + 32), ("plane" if p >= 0.5 else "not plane") + (" (right)" if ok else " (WRONG)"),
                   font=font(16), fill=GOOD if ok else BAD)
    path = IMG / "checker_decisions.jpg"
    out.save(path, quality=86)
    return path


def explainers():
    print(anatomy())
    print(colour_vs_distance())
    print(checker_decisions())


if __name__ == "__main__":
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    IMG.mkdir(exist_ok=True)
    VID.mkdir(exist_ok=True)
    if what in ("all", "stories"):
        for s in STORIES:
            print(story(s))
    if what in ("all", "videos"):
        for s in STORIES:
            print(story_video(s))
    if what in ("all", "explainers"):
        explainers()


def geometry():
    """Side and top view: how a pixel error becomes metres for the controller."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, ink, ink2, red, grey = "#2a78d6", "#13233a", "#52514e", "#e34948", "#a3a29b"
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    for ax in axes:
        ax.axis("off")
        ax.set_xlim(-0.5, 14)
        ax.set_ylim(-2.6, 5.4)

    def view(ax, title, plane_off, err, err_text, floor):
        ax.text(-0.4, 5.1, title, fontsize=16, weight="bold", color=ink, va="top")
        cam, tgt = (0.6, 0.6), (12.2, 2.4)
        if floor:
            ax.plot([-0.4, 13.8], [0.2, 0.2], color=grey, lw=2)
            ax.text(13.8, -0.15, "floor", ha="right", color=ink2, fontsize=12)
        ax.add_patch(plt.Rectangle((cam[0] - 0.3, cam[1] - 0.25), 0.6, 0.5, color=ink))
        ax.text(cam[0], cam[1] - 0.45, "camera" + (" (on the dog)" if floor else ""), ha="left", va="top",
                color=ink, fontsize=12)
        ax.plot([cam[0], tgt[0]], [cam[1], tgt[1]], color=red, lw=2.2, ls="--")
        ax.plot(*tgt, marker="P", color=red, ms=18)
        ax.text(tgt[0], tgt[1] + 0.45, "target", color=red, ha="center", fontsize=13)
        ax.text(9.2, 1.55, "aim line", color=red, fontsize=12, rotation=8.5)
        X = 7.4
        on = (X, cam[1] + (X - cam[0]) * (tgt[1] - cam[1]) / (tgt[0] - cam[0]))
        pl = (X, on[1] + plane_off)
        ax.plot([cam[0], pl[0]], [cam[1], pl[1]], color=blue, lw=1.6)
        ax.plot(*pl, marker=">", color=blue, ms=20)
        ax.text(pl[0] - 0.5, pl[1] + (0.45 if plane_off > 0 else -0.75),
                "plane" if floor else "plane (to the camera's right)", color=blue, fontsize=13)
        ax.annotate("", xy=on, xytext=pl, arrowprops=dict(arrowstyle="<->", color=ink, lw=2.2))
        ax.text(X + 0.35, (on[1] + pl[1]) / 2, err, fontsize=20, weight="bold", color=ink, va="center")
        ax.text(-0.4, -1.3, err_text, fontsize=12.5, color=ink, va="top")

    view(axes[0], "Side view: height error ze", 2.0, "ze",
         "ze = range x (plane elevation - target elevation)\n"
         "+ = above the aim line -> less throttle (PD: kp_z 0.2, kd_z 0.15)", True)
    view(axes[1], "Top view: sideways error ye", -2.2, "ye",
         "ye = range x (plane azimuth - target azimuth)\n"
         "+ = right of the aim line -> steer left (PD: kp_y 0.1, kd_y 0.25)", False)
    fig.text(0.012, 0.03, "Pixel -> angle: azimuth = atan((x - cx) / f), elevation = atan(-(y - cy) / f), with f = 1770 px.   "
             "Range from the wingspan in pixels: range = 1770 px x 0.4 m / width.\n"
             "Errors in metres keep the loop gain the same as the plane flies away: 10 px at 20 m is a bigger miss "
             "than 10 px at 5 m.", fontsize=12, color=ink2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path = IMG / "geometry_pixels_to_metres.png"
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path
