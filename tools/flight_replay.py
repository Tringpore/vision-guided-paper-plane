"""Draw a flight's own log onto its video: what the Pi saw, believed and commanded.

    python3 tools/flight_replay.py data/venue_20nov/flights/fly_164853.mp4
    python3 tools/flight_replay.py <fly>.mp4 --start 3.2 --end 4.6 --slow 4 --title "launch, 4x slow"
    python3 tools/flight_replay.py <fly>.mp4 --gif docs/presentation/video/fly_164853.gif --gif-width 480

Reads fly_<time>.mp4 (half size) with its fly_<time>.csv log (one row per video
frame) and fly_<time>.json (target, floor line, scale), as pi/fly.py
--save-video writes them. Nothing is re-run: every mark is the Pi's own
decision on that frame, so this shows the real flight, unlike
tools/view_tracker.py, which runs the tracker again on the video.

Drawn on each frame:
    red cross             the target (--target-px), the point guidance aims at
    yellow dashed line    the floor line (--horizon-y): 2 seen frames at or below it = landed, motors off
    green ring            plane SEEN this frame (colour wing pair or motion blob)
    orange ring           plane PREDICTED only (Kalman filter coasting, no measurement)
    cyan trail            the last second of the tracker's estimates
    top-right inset       3x zoom around the plane (it is only a few pixels wide far away)
    thin white line       from the plane to the target: what guidance tries to shrink
    bottom panel          time, phase, tracker state, range and errors in metres,
                          throttle bar (0..1) and steering bar (-1 left .. +1 right) as sent to the DAC,
                          and a strip of the phases over the whole flight with a cursor

--slow N writes the video N times slower (fps / N); --start / --end cut it
(seconds of flight time, the log's t_s). Writes H.264 when this OpenCV can,
else mp4v. Default output: results/replays/<fly>_replay.mp4.
"""

import argparse
import csv
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent

PHASE_COLOUR = {   # BGR
    "arm": (150, 150, 150), "wait": (200, 160, 60), "settle": (0, 200, 255), "spinup": (0, 200, 255),
    "roll": (0, 200, 255), "guide": (0, 200, 0), "done": (80, 80, 220), "connect": (150, 150, 150),
}
PHASE_TEXT = {
    "arm": "ARM - motors off, receiver arms", "wait": "WAIT - throw the plane in",
    "settle": "SETTLE - straight, fixed power", "guide": "GUIDE - PD control to the target",
    "done": "DONE - motors off", "spinup": "SPIN-UP - motors on, plane held",
    "roll": "ROLL - runway take-off", "connect": "CONNECT - receiver pairing",
}
SEEN, PRED = (0, 220, 0), (0, 165, 255)
PANEL_H = 150


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_flight(video):
    video = Path(video)
    rows = list(csv.DictReader(open(video.with_suffix(".csv"))))
    meta_path = video.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    flight = meta.get("flight", {})
    return rows, meta, flight


def text(img, s, org, scale=0.55, colour=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def dashed_hline(img, y, colour, dash=14):
    for x in range(0, img.shape[1], dash * 2):
        cv2.line(img, (x, y), (min(x + dash, img.shape[1] - 1), y), colour, 2)


def bar(img, x0, y0, w, h, value, lo, hi, colour, label, centre=None):
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (90, 90, 90), 1)
    if value is not None:
        v = min(max(value, lo), hi)
        zero = centre if centre is not None else lo
        xa = x0 + int(w * (zero - lo) / (hi - lo))
        xb = x0 + int(w * (v - lo) / (hi - lo))
        cv2.rectangle(img, (min(xa, xb), y0 + 2), (max(xa, xb), y0 + h - 2), colour, -1)
    if centre is not None:
        xc = x0 + int(w * (centre - lo) / (hi - lo))
        cv2.line(img, (xc, y0 - 3), (xc, y0 + h + 3), (255, 255, 255), 1)
    text(img, label, (x0, y0 - 6), 0.45)


def panel(rows, i, width, flight):
    r = rows[i]
    p = np.full((PANEL_H, width, 3), 25, np.uint8)
    phase = r["phase"]
    col = PHASE_COLOUR.get(phase, (200, 200, 200))
    text(p, f"t = {float(r['t_s']):5.2f} s   frame {r['frame']}", (10, 24), 0.6)
    text(p, PHASE_TEXT.get(phase, phase.upper()), (10, 52), 0.62, col, 2)
    st, cue = r["status"], r["cue"]
    if st == "tracking":
        state, scol = f"tracker: SEEN by {cue or 'colour'}", SEEN
    elif st == "coasting":
        state, scol = "tracker: PREDICTED (Kalman, no measurement)", PRED
    else:
        state, scol = "tracker: SEARCHING (no track)", (120, 120, 255)
    text(p, state, (10, 80), 0.55, scol)
    rng, ye, ze = fnum(r.get("range_m")), fnum(r.get("ye_m")), fnum(r.get("ze_m"))
    if ye is not None and ze is not None:
        side = "right" if ye > 0 else "left"
        hl = "above" if ze > 0 else "below"
        text(p, f"range {rng:.1f} m   off the aim line: {abs(ye):.2f} m {side}, {abs(ze):.2f} m {hl}",
             (10, 106), 0.5)
    note = r.get("note", "")
    if note and note not in ("colour", "motion", "none"):
        text(p, f"controller: {note}", (10, 130), 0.48, (200, 200, 200))
    # command bars (what went to the DAC)
    x0 = width - 330
    thr, ste = fnum(r["throttle"]), fnum(r["steering"])
    bar(p, x0, 34, 300, 22, thr, 0.0, 1.0, (0, 200, 255), f"throttle (power) {thr:.2f}")
    bar(p, x0, 90, 300, 22, ste, -1.0, 1.0, (255, 160, 0), f"steering {ste:+.2f}   (+ = turn left)", centre=0.0)
    # phase strip over the whole flight
    n = len(rows)
    for j in range(n):
        x = int(j * width / n)
        cv2.line(p, (x, PANEL_H - 8), (x, PANEL_H - 1), PHASE_COLOUR.get(rows[j]["phase"], (90, 90, 90)), 1)
    cx = int(i * width / n)
    cv2.line(p, (cx, PANEL_H - 14), (cx, PANEL_H - 1), (255, 255, 255), 2)
    return p


def inset(img, clean, x, y, zoom, colour, half=60):
    """Paste a zoom of the clean picture around (x, y) into a top corner, with a thin ring on the plane."""
    H, W = img.shape[:2]
    half = min(half, W // 4, H // 4)
    if half < 8:
        return
    x0, y0 = min(max(x - half, 0), W - 2 * half), min(max(y - half, 0), H - 2 * half)
    crop = clean[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
    side = min(2 * half * zoom, H // 2, W // 3)       # the inset never covers more than a corner
    zoom = side / (2 * half)
    big = cv2.resize(crop, (side, side), interpolation=cv2.INTER_CUBIC)
    cv2.circle(big, (int((x - x0) * zoom), int((y - y0) * zoom)), int(0.4 * half * zoom), colour, 1, cv2.LINE_AA)
    right = x < W - big.shape[1] - 40 or y > big.shape[0] + 40     # keep clear of the plane itself
    bx, by = (W - big.shape[1] - 8, 8) if right else (8, 40)
    img[by:by + big.shape[0], bx:bx + big.shape[1]] = big
    cv2.rectangle(img, (bx, by), (bx + big.shape[1], by + big.shape[0]), (255, 255, 255), 2)
    text(img, f"{zoom:.0f}x zoom", (bx + 6, by + big.shape[0] - 8), 0.5)


def render(video, out, start=None, end=None, slow=1.0, title=None, gif=None, gif_width=480, gif_step=2,
           frames_out=None, zoom=3):
    rows, meta, flight = load_flight(video)
    k = float(meta.get("scale_from_camera", 0.5))     # full-size px -> video px
    tgt = flight.get("target_px")
    hor = flight.get("horizon_y")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size = (w, h + PANEL_H)
    writer = None
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        for cc in ("avc1", "mp4v"):
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*cc), fps / slow, size)
            if writer.isOpened():
                break
    gif_frames = []
    trail = deque(maxlen=int(fps))
    saved = {}
    i = 0
    while True:
        ok, img = cap.read()
        if not ok or i >= len(rows):
            break
        r = rows[i]
        t = float(r["t_s"])
        x, y = fnum(r["x"]), fnum(r["y"])
        if x is not None and r["status"] in ("tracking", "coasting"):
            trail.append((int(x * k), int(y * k)))
        else:
            trail.clear()
        if (start is None or t >= start) and (end is None or t <= end):
            clean = img.copy()
            if hor is not None:
                dashed_hline(img, int(hor * k), (0, 230, 255))
                text(img, "floor line (landed check)", (8, int(hor * k) - 8), 0.5, (0, 230, 255))
            if tgt:
                tx, ty = int(tgt[0] * k), int(tgt[1] * k)
                cv2.drawMarker(img, (tx, ty), (0, 0, 255), cv2.MARKER_CROSS, 28, 3)
                text(img, "TARGET", (tx + 12, ty - 10), 0.55, (80, 80, 255), 2)
            for a, b in zip(list(trail), list(trail)[1:]):
                cv2.line(img, a, b, (255, 255, 0), 2)
            if x is not None and r["status"] in ("tracking", "coasting"):
                px, py = int(x * k), int(y * k)
                seen = r["status"] == "tracking"
                wid = fnum(r.get("width")) or 40
                rad = max(10, int(wid * k * 0.6))
                cv2.circle(img, (px, py), rad, SEEN if seen else PRED, 3 if seen else 2)
                text(img, "SEEN" if seen else "PREDICTED", (px + rad + 4, py), 0.55, SEEN if seen else PRED, 2)
                if tgt and r["phase"] == "guide":
                    cv2.line(img, (px, py), (tx, ty), (255, 255, 255), 1, cv2.LINE_AA)
            if zoom and x is not None and r["status"] in ("tracking", "coasting"):
                inset(img, clean, int(x * k), int(y * k), zoom, SEEN if r["status"] == "tracking" else PRED)
            if title:
                text(img, title, (10, 28), 0.75, (255, 255, 255), 2)
            frame = np.vstack([img, panel(rows, i, w, flight)])
            if writer is not None:
                writer.write(frame)
            if gif and (i % gif_step == 0):
                gh = int(frame.shape[0] * gif_width / frame.shape[1])
                gif_frames.append(cv2.cvtColor(cv2.resize(frame, (gif_width, gh), interpolation=cv2.INTER_AREA),
                                               cv2.COLOR_BGR2RGB))
            if frames_out is not None and int(r["frame"]) in frames_out:
                saved[int(r["frame"])] = frame
        i += 1
    if writer is not None:
        writer.release()
    if gif and gif_frames:
        from PIL import Image
        ims = [Image.fromarray(f) for f in gif_frames]
        ims[0].save(gif, save_all=True, append_images=ims[1:], loop=0, optimize=True,
                    duration=int(1000 * gif_step * slow / fps))
    return saved


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("video", help="fly_<time>.mp4 with its .csv (and .json) next to it")
    p.add_argument("--out", help="output video (default results/replays/<fly>_replay.mp4); 'none' = no video")
    p.add_argument("--start", type=float, help="first second (flight time t_s) to include")
    p.add_argument("--end", type=float, help="last second to include")
    p.add_argument("--slow", type=float, default=1.0, help="N times slower (e.g. 4 = quarter speed)")
    p.add_argument("--title", help="caption at the top left")
    p.add_argument("--gif", help="also write an animated GIF here (for web pages)")
    p.add_argument("--gif-width", type=int, default=480)
    p.add_argument("--gif-step", type=int, default=2, help="every N-th frame in the GIF")
    p.add_argument("--zoom", type=int, default=3, help="zoom of the inset around the plane (0 = no inset)")
    a = p.parse_args()
    video = Path(a.video)
    if not video.with_suffix(".csv").exists():
        sys.exit(f"no log next to the video: {video.with_suffix('.csv')}")
    out = None if a.out == "none" else (a.out or REPO / "results" / "replays" / f"{video.stem}_replay.mp4")
    render(video, out, a.start, a.end, a.slow, a.title, a.gif, a.gif_width, a.gif_step, zoom=a.zoom)
    print("wrote", out or "", a.gif or "")


if __name__ == "__main__":
    main()
