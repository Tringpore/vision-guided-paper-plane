"""Watch the tracker work: plays a video with its decisions drawn on, and
saves the result as a video you can share or step through.

Usage:
    python tools/view_tracker.py data/flight13.mp4 [--no-show] [--scale 0.5]
    python3 tools/view_tracker.py data/venue_20nov/flights/fly_164853.mp4 --flight \
        --config config/detector_pinkblue_evening.json --slow 2 --start 3 --end 9

--flight runs the tracker with the flight settings (plane checker v7 .onnx,
search-scale 0.25, relax-tracking, motion-leash 60, verify-motion,
colour-rescue, bank-pairs, width-hold, full-size-below 120, static-mask 1 -
the same list as tools/pi_view.py --track). A fly_<time>.mp4 saved by
pi/fly.py is half size; its .json says so and the frames are scaled back up
to the camera's size first, as pi/fly.py --video does (the tracker's pixel
settings are for full size). --slow N plays (and saves) N times slower;
--start / --end (seconds) only show and save that part, but the tracker
still runs from the first frame (it needs the frames before, e.g. for the
scenery mask).

Writes results/<video>_tracked.mp4. With the window open:
    space  pause / resume        any other key: next frame (while paused)
    q/Esc  stop (the video saved so far is kept)

Drawn on each frame:
    yellow box        search window (where the detector was allowed to look)
    green / magenta   the measurement used this frame: colour / motion
    thin grey boxes   other motion blobs that looked plane-like
    white cross+ring  tracker's estimate; ring = 2 std of its position uncertainty
    white line        roll (through the estimate, as wide as the plane)
    cyan arrow        velocity (where it'll be in 0.2 s)
    cyan trail        last second of estimates
    small white x     your label (if labels/<video>.csv exists)
"""

import argparse
import csv
import math
import sys
from collections import deque
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import screen  # noqa: E402
from labels import load_timestamps  # noqa: E402
from vision.detector import Detector, load_config  # noqa: E402
from vision.tracker import COASTING, SEARCHING, Tracker  # noqa: E402

STATUS_COLOUR = {"tracking": (0, 220, 0), "coasting": (0, 200, 255), "searching": (0, 0, 255)}


def load_truth(path):
    """frame -> (x, y) of the labelled plane (single marker, or wing midpoint)."""
    pts = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            if r.get("plane_cx"):
                pts[int(r["frame"])] = (float(r["plane_cx"]), float(r["plane_cy"]))
            elif r.get("wing_left_cx") and r.get("wing_right_cx"):
                pts[int(r["frame"])] = ((float(r["wing_left_cx"]) + float(r["wing_right_cx"])) / 2,
                                        (float(r["wing_left_cy"]) + float(r["wing_right_cy"])) / 2)
    return pts


def draw(img, s, last, trail, truth, f, t_ms, k, ui):
    """Annotate a frame (already scaled by k) with the tracker's state."""
    P = lambda x, y: (int(round(x * k)), int(round(y * k)))
    T = lambda n: max(1, int(round(n * ui)))

    def box(d, colour, thick):
        cv2.rectangle(img, P(d.cx - d.w / 2, d.cy - d.h / 2), P(d.cx + d.w / 2, d.cy + d.h / 2),
                      colour, T(thick))

    if last["window"]:
        x0, y0, x1, y1 = last["window"]
        cv2.rectangle(img, P(x0, y0), P(x1, y1), (0, 230, 230), T(1))
    for d in last["motion"]:
        if d is not last["used"]:
            box(d, (160, 160, 160), 1)
    used = last["used"]
    if used is not None:
        if used.source == "wings":
            pair = next((p for p in last["result"].wing_pairs if p.cx == used.cx and p.cy == used.cy), None)
            if pair:
                box(pair.left, (0, 220, 0), 1)
                box(pair.right, (0, 220, 0), 1)
        box(used, (0, 220, 0) if used.source in ("colour", "wings")
            else (0, 0, 255) if used.source == "silhouette" else (255, 0, 255), 2)

    if len(trail) > 1:
        for a, b in zip(trail, list(trail)[1:]):
            cv2.line(img, P(*a), P(*b), (255, 255, 0), T(1))
    if s.status != SEARCHING:
        c = P(s.x, s.y)
        cv2.drawMarker(img, c, (255, 255, 255), cv2.MARKER_CROSS, T(16), T(2))
        cv2.circle(img, c, max(T(3), int(2 * s.pos_std * k)), (255, 255, 255), T(1))
        cv2.arrowedLine(img, c, P(s.x + 0.2 * s.vx, s.y + 0.2 * s.vy), (255, 255, 0), T(2), tipLength=0.25)
        if s.roll is not None:
            half = max(s.width, 20) / 2
            dx, dy = half * math.cos(math.radians(s.roll)), half * math.sin(math.radians(s.roll))
            cv2.line(img, P(s.x - dx, s.y - dy), P(s.x + dx, s.y + dy), (255, 255, 255), T(2))
    if f in truth:
        cv2.drawMarker(img, P(*truth[f]), (255, 255, 255), cv2.MARKER_TILTED_CROSS, T(10), T(1))

    roll = f"{s.roll:+.0f} deg" if s.roll is not None else "-"
    extra = (f"   x {s.x:.0f} y {s.y:.0f}   width {s.width:.0f} px   roll {roll}   "
             f"+-{s.pos_std:.1f} px   misses {s.misses}" if s.status != SEARCHING else "")
    text = f"frame {f}  t={t_ms:.0f} ms   {s.status.upper()}   cue {s.cue or '-'}{extra}"
    cv2.rectangle(img, (0, 0), (img.shape[1], T(30)), (0, 0, 0), -1)
    cv2.putText(img, text, (T(8), T(21)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * ui,
                STATUS_COLOUR.get(s.status, (255, 255, 255)), T(1), cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser(description="Play a video with the tracker's decisions drawn on.")
    p.add_argument("video")
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    p.add_argument("--scale", type=float, default=0.5, help="size of the saved video (default 0.5)")
    p.add_argument("--no-show", action="store_true", help="just save the video, no window")
    p.add_argument("--out", default=REPO / "results")
    p.add_argument("--flight", action="store_true",
                   help="the flight's tracker settings and plane checker (as tools/pi_view.py --track)")
    p.add_argument("--slow", type=float, default=1.0, help="play and save N times slower (e.g. 4)")
    p.add_argument("--start", type=float, help="first second to show / save")
    p.add_argument("--end", type=float, help="last second to show / save")
    a = p.parse_args()

    video = Path(a.video)
    if a.flight:
        import pi_view
        cfg, line = pi_view.tracker_config(pi_view.build_parser().parse_args(["--track", str(a.config)]))
        print(line)
    else:
        cfg = load_config(a.config)
    tracker = Tracker(Detector(cfg), cfg)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    up = 1.0          # a half-size fly.py video: scale back up to the camera's size
    meta = video.with_suffix(".json")
    if meta.exists():
        import json
        sc = float(json.loads(meta.read_text()).get("scale_from_camera", 1.0) or 1.0)
        if sc < 1.0:
            up = 1.0 / sc
            W, H = int(round(W * up)), int(round(H * up))
            print(f"{video.name} is {sc:g} of the camera's size: frames scaled up to {W}x{H}")
    pts = video.with_name(f"{video.stem}_pts.txt")
    times = load_timestamps(pts) if pts.exists() else None
    truth = load_truth(REPO / "labels" / f"{video.stem}.csv")

    k = a.scale
    size = (int(W * k), int(H * k))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out_path = Path(a.out) / f"{video.stem}_tracked.mp4"
    writer = None
    for cc in ("avc1", "mp4v"):     # H.264 plays in browsers; not every OpenCV build has it
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*cc), fps / a.slow, size)
        if writer.isOpened():
            break

    show = not a.no_show
    ui = k * 2          # text/line size for the saved video (scale 0.5 -> normal size)
    view_k = 1.0
    if show:
        # The window shows the saved frames, scaled to fill the screen.
        scr = screen.setup()
        view_k = min((scr.width - scr.px(20)) / size[0], (scr.height - scr.px(60)) / size[1])
        cv2.namedWindow("tracker", cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow("tracker", 0, 0)

    trail = deque(maxlen=int(fps))
    paused, f = False, 0
    print(f"Writing {out_path} ...")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_ms = times[f] if times and f < len(times) else f * 1000 / fps
        if up != 1.0:
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_LINEAR)
        s = tracker.step(frame, t_ms / 1000)
        if s.status == SEARCHING:
            trail.clear()
        else:
            trail.append((s.x, s.y))
        if (a.start is not None and t_ms / 1000 < a.start) or (a.end is not None and t_ms / 1000 > a.end):
            f += 1
            if a.end is not None and t_ms / 1000 > a.end:
                break
            continue
        img = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        draw(img, s, tracker.last, trail, truth, f, t_ms, k, ui)
        writer.write(img)

        if show:
            view = img if view_k == 1 else cv2.resize(
                img, None, fx=view_k, fy=view_k,
                interpolation=cv2.INTER_AREA if view_k < 1 else cv2.INTER_LINEAR)
            cv2.imshow("tracker", view)
            key = cv2.waitKey(0 if paused else max(1, int(1000 * (a.slow - 1) / fps) if a.slow > 1 else 1)) & 0xFF
            if key == ord(" "):
                paused = not paused
            elif key in (ord("q"), 27) or cv2.getWindowProperty("tracker", cv2.WND_PROP_VISIBLE) < 1:
                break
        f += 1

    writer.release()
    if show:
        cv2.destroyAllWindows()
    print(f"Saved {f} frames to {out_path}")


if __name__ == "__main__":
    main()
