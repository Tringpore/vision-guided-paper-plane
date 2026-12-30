"""Make the pictures and videos in docs/presentation/ from the 20 Nov 2026 flights.

    python3 docs/presentation/make_media.py            # everything
    python3 docs/presentation/make_media.py figures    # or: videos, clips

Needs the flights in data/venue_20nov/flights/ (not in git) and, for the
checker figure, results/verifier/ (models and held-out crops). Use the
system python3 on the laptop: its OpenCV writes H.264, which browsers and
GitHub play; the venvs' OpenCV can only write mp4v.
"""

import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "pi"))

FLIGHTS = REPO / "data" / "venue_20nov" / "flights"
DAY = REPO / "data" / "venue_20nov"
IMG, VID, CLIPS = HERE / "img", HERE / "video", HERE / "clips"
EVENING = REPO / "config" / "detector_pinkblue_evening.json"
V6 = REPO / "results/verifier/models/plane_checker_v6.onnx"
V7 = REPO / "results/verifier/models/plane_checker_v7.onnx"
BEST = "fly_164853"


def save_jpg(path, img, width=None, q=82):
    if width and img.shape[1] > width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, q])
    print("wrote", path.relative_to(REPO))


def label(img, s, org, scale=1.0, colour=(255, 255, 255), thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def rows_of(fly):
    return list(csv.DictReader(open(FLIGHTS / f"{fly}.csv")))


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


# ---------------------------------------------------------------- figures

def fig_copies():
    save_jpg(IMG / "target_horizon.jpg", cv2.imread(str(DAY / "target_625_20nov.jpg")), 1600)
    save_jpg(IMG / "false_landing_fly_152956.jpg", cv2.imread(str(DAY / "fly_152956_power_frames.jpg")), 1800)
    save_jpg(IMG / "checker_v6_vs_v7_lock.jpg", cv2.imread(str(DAY / "v7_early_lock.jpg")), 2000)


def fig_detection():
    """Frames through the colour detector: masks, wing pair, the checker's crop and score.
    Close (fly_164340, just after the launch), mid-range and far + banked (fly_164853)."""
    from vision.detector import Detector, load_config, colour_mask
    from vision.verifier import PlaneVerifier, candidate_crop
    cfg = load_config(EVENING)
    det = Detector(cfg)
    ver = PlaneVerifier(str(V7))
    panels = []
    S = 300
    for fly, fr, what in (("fly_164340", 126, "close, just after the launch"),
                          (BEST, 156, "mid-range, wings level"),
                          (BEST, 171, "far, banked, near the target")):
        rows = {int(r["frame"]): r for r in rows_of(fly)}
        frame = cv2.imread(str(FLIGHTS / f"{fly}_frames" / f"{fr:06d}.jpg"))
        r = rows[fr]
        x, y, w = f(r["x"]), f(r["y"]), f(r["width"]) or 60
        half = int(max(90, 1.6 * w))
        x0, y0 = int(max(0, x - half)), int(max(0, y - half))
        x1, y1 = int(min(frame.shape[1], x + half)), int(min(frame.shape[0], y + half))
        res = det.detect(frame, roi=(x0, y0, x1, y1), find_target=False, learn=False)
        crop = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mp = colour_mask(hsv, cfg["wing_left"]["colour"])
        mc = colour_mask(hsv, cfg["wing_right"]["colour"])
        pink, cyan, found = crop // 3, crop // 3, crop.copy()
        pink[mp > 0] = (255, 0, 255)
        cyan[mc > 0] = (255, 255, 0)
        p = res.wing_pairs[0]
        for d, col in ((p.left, (255, 0, 255)), (p.right, (255, 255, 0))):
            cv2.rectangle(found, (int(d.cx - d.w / 2 - x0), int(d.cy - d.h / 2 - y0)),
                          (int(d.cx + d.w / 2 - x0), int(d.cy + d.h / 2 - y0)), col, 1)
        cv2.line(found, (int(p.left.cx - x0), int(p.left.cy - y0)), (int(p.right.cx - x0), int(p.right.cy - y0)),
                 (255, 255, 255), 1)
        dd = p.as_detection()
        prob = ver.prob(frame, dd.cx, dd.cy, dd.w)
        chk = candidate_crop(frame, dd.cx, dd.cy, dd.w)
        tiles = []
        for im, title, nearest in ((crop, f"{fly} frame {fr}", False), (pink, "1. pink pixels = left wing", True),
                                   (cyan, "2. cyan pixels = right wing", True),
                                   (found, f"3. pair: roll {p.roll:+.0f} deg", True),
                                   (chk, f"4. checker v7: P(plane) {prob:.2f}", True)):
            t = cv2.resize(im, (S, S), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
            t = cv2.copyMakeBorder(t, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
            label(t, title, (6, 21), 0.5, (255, 255, 255), 1)
            tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        row = np.hstack(tiles)
        row = cv2.copyMakeBorder(row, 0, 28, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        label(row, f"{what}: plane {dd.w:.0f} px wide; search window {x1 - x0} x {y1 - y0} px around the "
                   f"tracker's prediction (not the whole picture)", (8, row.shape[0] - 9), 0.5, (255, 255, 255), 1)
        panels.append(row)
    save_jpg(IMG / "detection_steps.jpg", np.vstack(panels))


def fig_checker():
    """Plane / not-plane crops, and close-up launch crops scored by v6 and v7."""
    def score(net, img):
        net.setInput(cv2.dnn.blobFromImage(cv2.resize(img, (96, 96)), 1 / 255.0, (96, 96), swapRB=True))
        return float(np.ravel(net.forward())[1])
    # v7* = v7 trained WITHOUT these two flights (held7): a fair test. The final v7 was trained on them.
    n6 = cv2.dnn.readNetFromONNX(str(V6))
    n7 = cv2.dnn.readNetFromONNX(str(REPO / "results/verifier/models/held7.onnx"))
    base = REPO / "results/verifier/ds_held7/test_new"
    rng = np.random.default_rng(0)
    rows = []
    for cls, title in (("plane", "plane: fly_160112, fly_161838"), ("not_plane", "not plane (people, posters, lights)")):
        files = sorted((base / cls).glob("*.jpg"))
        pick = [files[i] for i in rng.choice(len(files), 10, replace=False)]
        tiles = []
        for p in pick:
            im = cv2.resize(cv2.imread(str(p)), (128, 128), interpolation=cv2.INTER_NEAREST)
            s6, s7 = score(n6, im), score(n7, im)
            im = cv2.copyMakeBorder(im, 0, 36, 2, 2, cv2.BORDER_CONSTANT, value=(30, 30, 30))
            label(im, f"v6 {s6:.2f}", (4, 145), 0.42, (0, 200, 255) if (s6 >= 0.5) == (cls == "plane") else (80, 80, 255), 1)
            label(im, f"v7* {s7:.2f}", (4, 160), 0.42, (0, 255, 0) if (s7 >= 0.5) == (cls == "plane") else (80, 80, 255), 1)
            tiles.append(im)
        row = np.hstack(tiles)
        head = np.full((34, row.shape[1], 3), 30, np.uint8)
        label(head, title + "   score = P(plane), accepted if >= 0.5; red = wrong", (6, 24), 0.6, (255, 255, 255), 1)
        rows.append(np.vstack([head, row]))
    save_jpg(IMG / "checker_crops.jpg", np.vstack(rows))


def replay_track_log(fly, out_csv):
    """Run the tracker (flight settings, checker v7 .onnx) on the saved video, scaled back to full
    size, and log every TrackState incl. the Kalman position uncertainty (pos_std)."""
    if out_csv.exists():
        return
    import pi_view
    from live_track import LiveTracker, VideoSource
    cfg, line = pi_view.tracker_config(pi_view.build_parser().parse_args(["--track", str(EVENING)]))
    print(line)
    LiveTracker(cfg).run(VideoSource(FLIGHTS / f"{fly}.mp4", size=(2304, 1296)), log_path=str(out_csv), quiet=True)


def phase_spans(rows):
    spans, start = [], 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i]["phase"] != rows[start]["phase"]:
            spans.append((rows[start]["phase"], f(rows[start]["t_s"]), f(rows[i - 1]["t_s"])))
            start = i
    return spans


PHASE_FILL = {"arm": "#dddddd", "wait": "#d6e4f5", "settle": "#ffe7b3", "guide": "#d9f2d9", "done": "#f5d6d6"}


def shade(ax, spans, labels=False):
    for ph, a, b in spans:
        ax.axvspan(a, b + 0.033, color=PHASE_FILL.get(ph, "#eeeeee"), lw=0, zorder=0)
        if labels:
            ax.text((a + b) / 2, 1.02, ph.upper(), transform=ax.get_xaxis_transform(), ha="center", fontsize=8)


def fig_control():
    """The best flight: where the plane was vs the target, the errors in metres, and the commands."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fly in (BEST, "fly_164340"):
        rows = rows_of(fly)
        meta = json.loads((FLIGHTS / f"{fly}.json").read_text())["flight"]
        tx, ty = meta["target_px"]
        t = np.array([f(r["t_s"]) for r in rows])
        x, y = np.array([f(r["x"]) for r in rows]), np.array([f(r["y"]) for r in rows])
        seen = np.array([r["status"] == "tracking" for r in rows])
        pred = np.array([r["status"] == "coasting" for r in rows])
        ye, ze = np.array([f(r["ye_m"]) for r in rows]), np.array([f(r["ze_m"]) for r in rows])
        thr, ste = np.array([f(r["throttle"]) for r in rows]), np.array([f(r["steering"]) for r in rows])
        spans = phase_spans(rows)
        fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
        a = ax[0]
        shade(a, spans, labels=True)
        a.plot(t, x - tx, color="0.6", lw=1)
        a.plot(t, y - ty, color="0.6", lw=1)
        a.scatter(t[seen], (x - tx)[seen], s=9, c="tab:blue", label="x - target x (seen)")
        a.scatter(t[seen], (y - ty)[seen], s=9, c="tab:red", label="y - target y (seen, + = below)")
        a.scatter(t[pred], (x - tx)[pred], s=9, facecolors="none", edgecolors="tab:blue", label="predicted (coasting)")
        a.scatter(t[pred], (y - ty)[pred], s=9, facecolors="none", edgecolors="tab:red")
        a.axhline(0, color="k", lw=0.8)
        a.set_ylabel("pixels from target")
        a.set_ylim(-500, 500)
        a.legend(loc="lower right", fontsize=8)
        a.set_title(f"{fly}: tracker output (full-size pixels)", fontsize=10, loc="left")
        a = ax[1]
        shade(a, spans)
        a.plot(t, ye, "-", color="tab:blue", label="ye: sideways off the aim line (+ = right)")
        a.plot(t, ze, "-", color="tab:red", label="ze: height off the aim line (+ = above)")
        a.axhline(0, color="k", lw=0.8)
        a.set_ylabel("metres")
        a.legend(loc="lower right", fontsize=8)
        a.set_title("errors the controller sees: range x angle off the camera-target line", fontsize=10, loc="left")
        a = ax[2]
        shade(a, spans)
        a.step(t, thr, where="post", color="tab:orange", label="throttle (0 = motors off)")
        a.axhline(0.3, color="tab:orange", ls=":", lw=1, label="trim 0.3")
        a.set_ylabel("throttle")
        a.set_ylim(-0.05, 1.05)
        a.legend(loc="upper right", fontsize=8)
        a.set_title("throttle = trim - (kp_z ze + kd_z ze')  within [min, max]", fontsize=10, loc="left")
        a = ax[3]
        shade(a, spans)
        a.step(t, ste, where="post", color="tab:purple", label="steering (+ = right motor faster, turn left)")
        for v in (0.2, -0.2):
            a.axhline(v, color="tab:purple", ls=":", lw=1)
        a.set_ylabel("steering")
        a.set_ylim(-0.3, 0.3)
        a.set_xlabel("time since start (s)")
        a.legend(loc="upper right", fontsize=8)
        a.set_title("steering = kp_y ye + kd_y ye'  within +-0.2 (dotted)", fontsize=10, loc="left")
        fig.tight_layout()
        out = IMG / f"control_{fly}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print("wrote", out.relative_to(REPO))


def fig_kalman():
    """Kalman filter on the best flight (replayed): estimate, +-2 sigma, which cue updated it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    log = HERE / "tracker_logs" / f"{BEST}_track_replay.csv"
    log.parent.mkdir(exist_ok=True)
    replay_track_log(BEST, log)
    rows = [r for r in csv.DictReader(open(log))]
    t = np.array([f(r["t_ms"]) / 1000 for r in rows])
    x, y, sd = (np.array([f(r[k]) for r in rows]) for k in ("x", "y", "pos_std"))
    st = np.array([r["status"] for r in rows])
    cue = np.array([r["cue"] for r in rows])
    on = st != "searching"
    if not on.any():
        print("kalman: replay never tracked")
        return
    lo, hi = t[on].min() - 0.2, t[on].max() + 0.2
    fig, ax = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for a, v, name in ((ax[0], x, "x (px)"), (ax[1], y, "y (px, down)")):
        a.fill_between(t, v - 2 * sd, v + 2 * sd, where=on, color="tab:blue", alpha=0.2, label="+-2 sigma (filter's own uncertainty)")
        a.plot(t, np.where(on, v, np.nan), color="tab:blue", lw=1, label="estimate")
        for c, col, lab in (("colour", "tab:green", "updated by colour (wing pair)"),
                            ("motion", "tab:purple", "updated by motion blob"),
                            ("none", "tab:orange", "no measurement: predicted only")):
            m = on & (cue == c)
            a.scatter(t[m], v[m], s=10, c=col, label=lab, zorder=3)
        a.set_ylabel(name)
        a.set_xlim(lo, hi)
    ax[1].invert_yaxis()
    ax[0].legend(fontsize=8, loc="upper left", ncol=2)
    ax[0].set_title(f"{BEST} replayed with the flight tracker settings: constant-velocity Kalman filter",
                    fontsize=10, loc="left")
    a = ax[2]
    a.plot(t, np.where(on, sd, np.nan), color="k", lw=1)
    m = on & (cue == "none")
    a.scatter(t[m], sd[m], s=10, c="tab:orange", label="coasting: uncertainty grows (P = F P F' + Q)")
    m = on & (cue != "none")
    a.scatter(t[m], sd[m], s=8, c="tab:green", label="measurement: uncertainty shrinks (Kalman update)")
    a.axhline(60, color="tab:red", ls=":", lw=1, label="60 px: track declared lost")
    a.set_ylabel("position std (px)")
    a.set_xlabel("time (s)")
    a.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out = IMG / "kalman_fly_164853.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("wrote", out.relative_to(REPO))


def fig_sheet():
    """Frames of the best flight with the Pi's marks and commands, every ~0.4 s from the launch."""
    from flight_replay import render
    rows = rows_of(BEST)
    first = next(i for i, r in enumerate(rows) if r["status"] == "tracking")
    pick = list(range(first - 6, min(len(rows), first + 132), 12))[:12]
    saved = render(FLIGHTS / f"{BEST}.mp4", None, frames_out=set(pick))
    tiles = [cv2.resize(saved[k], (576, 399)) for k in pick if k in saved]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    head = np.full((44, grid.shape[1], 3), 30, np.uint8)
    label(head, f"{BEST}, best flight of 20 Nov: green = seen, orange = predicted, red + = target, "
                "yellow = floor line; bars = throttle and steering sent", (8, 30), 0.75, (255, 255, 255), 1)
    save_jpg(IMG / f"frames_{BEST}.jpg", np.vstack([head, grid]), 2304)


def figures():
    fig_copies()
    fig_detection()
    fig_checker()
    fig_control()
    fig_kalman()
    fig_sheet()


# ---------------------------------------------------------------- videos

VIDEOS = [
    # (fly, out name, start, end, slow, title)
    (BEST, "best_flight_fly_164853", None, None, 1, "fly_164853: best flight, 6 px from the target"),
    (BEST, "launch_handover_fly_164853_slow4x", 3.6, 5.2, 4, "launch -> settle -> guide, 4x slow"),
    (BEST, "guidance_fly_164853_slow2x", 5.0, 8.0, 2, "guidance near the target, 2x slow"),
    ("fly_164340", "second_best_fly_164340", None, None, 1, "fly_164340: 15 px from the target"),
    ("fly_152956", "false_landing_fly_152956_slow2x", 4.6, 6.6, 2,
     "OLD landed check: a prediction at the floor line cut the motors"),
    ("fly_161838", "no_lock_v6_fly_161838", None, None, 1, "fly_161838: checker v6 never locked on"),
]


# GIF previews (they show inline on GitHub; the .mp4s are the real thing): short and small
GIFS = [
    # (fly, name, start, end, slow, title, every n-th frame)
    (BEST, "best_flight_fly_164853", 3.8, 8.4, 1, "fly_164853: best flight", 2),
    (BEST, "launch_handover_fly_164853_slow4x", 3.9, 5.0, 4, "launch -> settle -> guide, 4x slow", 1),
    ("fly_152956", "false_landing_fly_152956_slow2x", 5.2, 6.3, 2, "OLD landed check cut the motors", 1),
]


def videos():
    from flight_replay import render
    VID.mkdir(parents=True, exist_ok=True)
    for fly, name, a, b, slow, title in VIDEOS:
        render(FLIGHTS / f"{fly}.mp4", VID / f"{name}.mp4", a, b, slow, title)
        print("wrote", (VID / f"{name}.mp4").relative_to(REPO))
    for fly, name, a, b, slow, title, step in GIFS:
        render(FLIGHTS / f"{fly}.mp4", None, a, b, slow, title, gif=VID / f"{name}.gif", gif_width=400,
               gif_step=step)
        print("wrote", (VID / f"{name}.gif").relative_to(REPO))


CLIP_FLIGHTS = [BEST, "fly_164340", "fly_161838"]


def clips():
    """The raw flights (video, log, settings, frame times) for tools/view_tracker.py and flight_replay.py."""
    CLIPS.mkdir(parents=True, exist_ok=True)
    for fly in CLIP_FLIGHTS:
        for ext in (".mp4", ".csv", ".json", "_pts.txt"):
            src = FLIGHTS / f"{fly}{ext}"
            shutil.copy2(src, CLIPS / src.name)
        print("copied", fly)


if __name__ == "__main__":
    what = sys.argv[1:] or ["figures", "videos", "clips"]
    for w in what:
        {"figures": figures, "videos": videos, "clips": clips}[w]()
