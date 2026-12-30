"""Make the before/after pictures for section 12 ("Challenges and what we
changed") of docs/presentation/README.md and the slides.

    python3 docs/presentation/make_changes.py

Charts from the venue flight logs (data/venue_1{6..9}nov, data/venue_20nov,
not in git) and from the measured numbers in docs/TUNING_LOG.md (each bar
says which section). Photos from data/venue_18nov/crowd0102.mp4 and
data/venue_16nov/flights/fly_182024_frames/. Use the system python3.
"""

import csv
import glob
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "pi"))
IMG = HERE / "img"

BEFORE, AFTER = "#a3a29b", "#2a78d6"          # muted grey = before, blue = after
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# (day folder, label, first and last flight time HHMMSS). 20 Nov is split at 16:00:
# before it the gains, settle power and floor line were still being tuned; from
# fly_160112 on it is the final setup (evening colour file, settle <= 0.35,
# steering cap 0.15-0.2, gentle gains).
DAYS = [("16nov", "16 Nov", 0, 999999), ("17nov", "17 Nov", 0, 999999), ("18nov", "18 Nov", 0, 999999),
        ("19nov", "19 Nov", 0, 999999), ("20nov", "20 Nov\nbefore 16:00", 0, 155959),
        ("20nov", "20 Nov\nfrom 16:00", 160000, 999999)]
FINAL = DAYS[-1]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlecolor": INK, "figure.facecolor": "white",
})


def day_dir(day):
    return REPO / "data" / f"venue_{day}" / "flights"


def flight_rows(day, t0=0, t1=999999):
    """Per guided flight: closest seen distance to the target, frames within 100 px,
    and the commands while the plane was seen."""
    out = []
    for f in sorted(glob.glob(str(day_dir(day) / "fly_*.csv"))):
        if not t0 <= int(Path(f).stem[4:]) <= t1:
            continue
        rows = list(csv.DictReader(open(f)))
        g = [r for r in rows if r["phase"] == "guide"]
        if len(g) < 10:
            continue
        j = f[:-4] + ".json"
        fl = json.load(open(j)).get("flight", {}) if os.path.exists(j) else {}
        seen = [r for r in g if r["status"] == "tracking" and r["x"]]
        d = [math.hypot(float(r["x"]) - float(r["target_x"]), float(r["y"]) - float(r["target_y"])) for r in seen]
        out.append({"name": Path(f).stem, "guided": len(g), "seen": seen, "closest": min(d) if d else None,
                    "within100": sum(x < 100 for x in d), "max_steering": fl.get("max_steering")})
    return out


def bar_pair(ax, labels, before, after, fmt="{:g}", unit="", better="higher", notes=None, xmax=None):
    """Horizontal before/after bars, one pair per row, values written at the bar ends."""
    y = np.arange(len(labels))[::-1] * 1.0
    h = 0.36
    ax.barh(y + h / 2 + 0.01, before, h, color=BEFORE, label="before")
    ax.barh(y - h / 2 - 0.01, after, h, color=AFTER, label="after")
    top = xmax or max(max(before), max(after)) * 1.18
    for yi, b, a in zip(y, before, after):
        ax.text(b + top * 0.01, yi + h / 2, fmt.format(b) + unit, va="center", fontsize=10, color=INK2)
        ax.text(a + top * 0.01, yi - h / 2, fmt.format(a) + unit, va="center", fontsize=10, color=INK, weight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.5, color=INK)
    if notes:
        for yi, n in zip(y, notes):
            ax.text(top * 0.995, yi - 0.47, n, ha="right", va="center", fontsize=8.5, color=INK2, style="italic")
    ax.set_xlim(0, top)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=10, ncol=2)


# ---- charts ----

def fig_flight_days():
    """The headline: how close the plane came to the target, day by day."""
    med, share, labels, n = [], [], [], []
    for day, lab, t0, t1 in DAYS:
        fl = flight_rows(day, t0, t1)
        cl = [f["closest"] for f in fl if f["closest"] is not None]
        med.append(st.median(cl))
        share.append(100 * sum(c < 100 for c in cl) / len(fl))
        n.append((sum(c < 100 for c in cl), len(fl)))
        labels.append(lab)
    changed = ["first venue\nflights", "pink-cyan plane,\nsteer cap 0.25",
               "lamp colours,\nchecker v5", "40 cm plane,\nchecker v6",
               "tuning gains,\nsettle, floor", "final setup,\ngentle gains"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    x = np.arange(len(DAYS))
    cols = [BEFORE] * 5 + [AFTER]
    ax = axes[0]
    ax.bar(x, med, 0.6, color=cols)
    for xi, v in zip(x, med):
        ax.text(xi, v + 8, f"{v:.0f} px", ha="center", fontsize=10.5, color=INK)
    ax.set_title("Median closest approach to the target (lower is better)", loc="left")
    ax.set_ylabel("pixels, seen frames while guiding")
    ax2 = axes[1]
    ax2.bar(x, share, 0.6, color=cols)
    for xi, v, (k, m) in zip(x, share, n):
        ax2.text(xi, v + 1.5, f"{k}/{m}", ha="center", fontsize=10.5, color=INK)
    ax2.set_title("Guided flights that passed within 100 px", loc="left")
    ax2.set_ylabel("% of guided flights")
    ax2.set_ylim(0, 100)
    for a in axes:
        a.set_xticks(x)
        a.set_xticklabels([f"{lab}\n{c}" for (_, lab, _, _), c in zip(DAYS, changed)], fontsize=8.6)
        a.yaxis.grid(True, color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(axis="x", length=0)
    fig.suptitle("Flight results by day at the venue (every guided flight's log)", x=0.01, ha="left",
                 fontsize=15, weight="bold", color=INK)
    fig.text(0.01, 0.005, "100 px = 0.057 m per metre of range (focal length 1770 px): 0.3 m at 5 m. The target and floor line moved between "
             "days, so read this as a trend, not a controlled test.", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(IMG / "changes_flight_days.png", dpi=130)
    plt.close(fig)
    return list(zip(labels, med, n))


def fig_detection():
    rows = [  # label, before, after, where it was measured
        ("Tracker on the plane, flight02\n(motion size filter + Kalman tuning)", 62.9, 97.9, "TUNING_LOG 3.3-3.4"),
        ("Tracker on the plane, flight08\n(shadow: looser wing saturation)", 38.9, 99.1, "3.5-3.6"),
        ("Plane found at ~15 m in daylight\n(new daylight colour file)", 0, 100, "3.15, spot03 0/30 -> 30/30"),
        ("Plane found on the floor under lamps\n(lamp colour file: floor was 'cyan')", 0, 100, "3.18, crowd0102 0/199 -> 199/199"),
        ("Plane kept through turns\n(colour rescue + motion leash)", 46, 56, "3.13, 57 videos"),
        ("Checker accepts the plane at the venue\n(v2 -> v3, our own crops)", 57.7, 99.3, "3.15, held out"),
        ("Checker accepts the evening plane\n(v3 recipe -> v4)", 69.5, 94.7, "3.17, held out"),
        ("Checker accepts the close plane\n(v6 -> v7, launcher close pass)", 57, 94, "20 Nov, held out"),
    ]
    fig, ax = plt.subplots(figsize=(12.5, 8.2))
    bar_pair(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], unit="%",
             notes=[r[3] for r in rows], xmax=118)
    ax.set_xlabel("% (higher is better)")
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_title("Detection: before vs after each fix", loc="left", fontsize=13.5, pad=26)
    ax.text(0, 1.012, "held out = measured on recordings the model never saw", transform=ax.transAxes,
            fontsize=9.5, color=INK2)
    fig.tight_layout()
    fig.savefig(IMG / "changes_detection.png", dpi=130)
    plt.close(fig)


def fig_mistakes():
    rows = [
        ("Frames on the wrong thing, flight02\n(followed a person)", 35, 3, "3.3-3.4"),
        ("Wrong follows in daylight, 'CAMPUS CENTRE'\nlettering, doors (per-light colour file)", 28, 0, "3.11, 10 flights"),
        ("Motion runs on glare, walls, shirts\n(motion leash 8 frames)", 18, 3, "3.13, 57 videos"),
    ]
    fig, ax = plt.subplots(figsize=(12.5, 4.2))
    bar_pair(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
             notes=[r[3] for r in rows], better="lower", xmax=42)
    ax.set_title("Tracking mistakes (lower is better)", loc="left", pad=22)
    ax.set_xlabel("count")
    fig.tight_layout()
    fig.savefig(IMG / "changes_mistakes.png", dpi=130)
    plt.close(fig)


def fig_speed():
    rows = [
        ("Picture -> DAC command, waiting\n(colour files + quarter-size search)", 67, 15.6, "3.11: 62-72 -> 20.1 -> 15.6 ms"),
        ("Tracker per frame while searching\n(motion step at quarter size)", 43, 21.3,
         "3.7: motion step alone was 43 ms; 3.8: whole tracker 21.3 ms"),
        ("YOLO per call\n(Pi CPU -> Hailo-8 AI hat)", 30.6, 4.5, "3.10b, 3.10g"),
    ]
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    bar_pair(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], unit=" ms", fmt="{:g}",
             notes=[r[3] for r in rows], better="lower", xmax=80)
    ax.axvline(33.3, color="#e34948", lw=1.5, ls="--")
    ax.text(34.2, 2.42, "33 ms = one frame at 30 fps", color="#b8302f", fontsize=9.5)
    ax.set_xlabel("milliseconds on the Pi 5 (lower is better)")
    ax.set_title("Speed: everything has to fit in one camera frame", loc="left", pad=22)
    fig.tight_layout()
    fig.savefig(IMG / "changes_speed.png", dpi=130)
    plt.close(fig)


def control_stats(day, t0=0, t1=999999):
    """While the plane is seen and guided, motors on: steering at its cap, throttle
    pinned at the lowest or highest value it used, and the height error."""
    cap = pin = tot = 0
    ze = []
    for f in flight_rows(day, t0, t1):
        s = [r for r in f["seen"] if float(r["throttle"]) > 0]
        if not s:
            continue
        ms = f["max_steering"] or max(abs(float(r["steering"])) for r in s)
        t = [float(r["throttle"]) for r in s]
        lo, hi = min(t), max(t)
        cap += sum(abs(float(r["steering"])) >= ms - 0.005 for r in s)
        pin += sum(x <= lo + 1e-3 or x >= hi - 1e-3 for x in t) if hi - lo > 0.01 else len(t)
        tot += len(s)
        ze += [abs(float(r["ze_m"])) for r in s if r["ze_m"]]
    return 100 * cap / tot, 100 * pin / tot, st.median(ze), tot


def fig_control():
    b, a = control_stats("19nov"), control_stats(FINAL[0], FINAL[2], FINAL[3])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    bar_pair(axes[0], ["Throttle stuck at a limit", "Steering stuck at its cap"], [b[1], b[0]], [a[1], a[0]],
             fmt="{:.0f}", unit="%", better="lower", xmax=118)
    axes[0].set_xlabel("% of guided frames with the plane seen (lower is better)")
    axes[0].set_title("Saturation: 19 Nov (default gains) vs 20 Nov from 16:00 (gentle gains)", loc="left", fontsize=12,
                      pad=22)
    x = np.arange(2)
    axes[1].bar(x, [b[2], a[2]], 0.55, color=[BEFORE, AFTER])
    for xi, v in zip(x, [b[2], a[2]]):
        axes[1].text(xi, v + 0.02, f"{v:.2f} m", ha="center", fontsize=11, color=INK)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["19 Nov\nkp_z 3, kd_y 2", "20 Nov from 16:00\nkp_z 0.2, kd_y 0.25"], fontsize=10)
    axes[1].set_title("Median height error", loc="left", fontsize=12)
    axes[1].set_ylabel("|ze| metres (lower is better)")
    axes[1].yaxis.grid(True, color=GRID, lw=0.8)
    axes[1].set_axisbelow(True)
    fig.text(0.01, 0.01, f"From the flight logs: {b[3]} seen frames on 19 Nov, {a[3]} on 20 Nov from 16:00 (motors on). "
             "Settle power, trim and steering cap changed too: this compares whole setups.",
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(IMG / "changes_control.png", dpi=130)
    plt.close(fig)
    return b, a


def fig_kalman_check():
    """How the filter was tuned and checked (TUNING_LOG 3.4 and 3.14)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
    # (a) tuning: the 36-run sweep on flight02, checked on held-out flights
    ax = axes[0]
    fl = ["flight02\n(tuned on)", "flight07\n(held out)", "flight06\n(held out)"]
    before, after = [6.2, 3.6, 2.2], [2.1, 1.4, 2.2]          # 100 - % on the plane
    x = np.arange(3)
    ax.bar(x - 0.19, before, 0.36, color=BEFORE, label="before: a 600, motion 6 px")
    ax.bar(x + 0.19, after, 0.36, color=AFTER, label="after: a 1200, motion 4 px")
    for xi, b, a in zip(x, before, after):
        ax.text(xi - 0.19, b + 0.1, f"{b:g}%", ha="center", fontsize=9.5, color=INK2)
        ax.text(xi + 0.19, a + 0.1, f"{a:g}%", ha="center", fontsize=9.5, color=INK, weight="bold")
    ax.set_ylim(0, 7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(fl, fontsize=9.5)
    ax.set_ylabel("% of frames NOT on the plane (lower is better)")
    ax.set_title("1. Tuned by a 36-run sweep", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=8.8, loc="upper right")
    # (b) error against 779 hand-labelled frames
    ax = axes[1]
    cats = ["measured", "predicted\n(1 frame ahead)", "estimate\n(after update)"]
    med = [2.7, 3.4, 2.9]
    p95 = [6.5, 8.0, 7.3]
    x = np.arange(3)
    ax.bar(x - 0.19, med, 0.36, color=AFTER, label="median")
    ax.bar(x + 0.19, p95, 0.36, color="#9cc0ea", label="95% of frames")
    for xi, m, p in zip(x, med, p95):
        ax.text(xi - 0.19, m + 0.12, f"{m:g}", ha="center", fontsize=9.5, color=INK)
        ax.text(xi + 0.19, p + 0.12, f"{p:g}", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylabel("px from the hand label")
    ax.set_title("2. Error vs hand labels (motion frames)", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    # (c) does it know how unsure it is?
    ax = axes[2]
    lab = ["within 1 sigma", "within 2 sigma"]
    ideal, got = [68, 95], [68, 98]
    x = np.arange(2)
    ax.bar(x - 0.19, ideal, 0.36, color=BEFORE, label="ideal (Gaussian)")
    ax.bar(x + 0.19, got, 0.36, color=AFTER, label="our filter's predictions")
    for xi, i, g in zip(x, ideal, got):
        ax.text(xi - 0.19, i + 1, f"{i}%", ha="center", fontsize=9.5, color=INK2)
        ax.text(xi + 0.19, g + 1, f"{g}%", ha="center", fontsize=9.5, color=INK, weight="bold")
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(lab, fontsize=10)
    ax.set_ylabel("% of prediction errors")
    ax.set_title("3. Its own sigma is honest", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    for a in axes:
        a.yaxis.grid(True, color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(axis="x", length=0)
    fig.text(0.01, 0.01, "TUNING_LOG 3.4 (sweep) and 3.14 (779 tracked frames of 4 hand-labelled flights, plane 1). "
             "Colour frames: the estimate equals the measurement (median 7.8 px),\nalmost all of it a fixed offset "
             "between the labels' centre and the colour patches' centre.", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(IMG / "changes_kalman_check.png", dpi=130)
    plt.close(fig)


CHECKERS = [  # version, plane crops, not-plane crops (training sets), what it fixed, before, after
    ("v1", 705, 4032, "first: colour candidates\non 57 videos", None, None),
    ("v2", 1578, 4032, "plane on the runway", 63.0, 99.4),
    ("v3", 2589, 4903, "venue, plane parked\n(daylight)", 57.7, 99.3),
    ("v4", 3386, 5173, "evening, plane flying", 69.5, 94.7),
    ("v5", 8372, 21627, "pink-cyan plane +\nmotion blobs rejected", 86.5, 99.0),
    ("v6", 9746, 22617, "40 cm plane,\nclose and banked", 70.0, 95.0),
    ("v7", 11955, 24059, "close pass at\nthe launch", 57.0, 94.0),
]


def fig_checker_versions():
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    x = np.arange(len(CHECKERS))
    pl = [c[1] / 1000 for c in CHECKERS]
    npl = [c[2] / 1000 for c in CHECKERS]
    ax.bar(x - 0.19, pl, 0.36, color=AFTER, label="plane crops")
    ax.bar(x + 0.19, npl, 0.36, color="#eb6834", label="not-plane crops")
    for xi, p, n in zip(x, pl, npl):
        ax.text(xi - 0.19, p + 0.3, f"{p:.1f}k", ha="center", fontsize=8.5, color=INK)
        ax.text(xi + 0.19, n + 0.3, f"{n:.1f}k", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in CHECKERS])
    ax.set_ylabel("thousands of 96 px crops")
    ax.set_title("Training set per version (13-20 Nov)", loc="left", fontsize=12.5)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    rows = [c for c in CHECKERS if c[4] is not None]
    bar_pair(axes[1], [f"{c[0]}: {c[3]}" for c in rows], [c[4] for c in rows], [c[5] for c in rows],
             fmt="{:g}", unit="%", xmax=118,
             notes=["3.11 runway crops accepted", "3.15 venue plane accepted", "3.17 evening flying plane",
                    "17 Nov motion crops rejected", "19 Nov close plane >100 px", "20 Nov close plane"])
    axes[1].set_title("What each new version fixed (held out: previous -> new)", loc="left", fontsize=12.5, pad=22)
    axes[1].set_xticks([0, 20, 40, 60, 80, 100])
    fig.tight_layout()
    fig.savefig(IMG / "changes_checker_versions.png", dpi=130)
    plt.close(fig)


# ---- labelled photos ----

def put(img, s, org, scale=1.0, colour=(255, 255, 255), thick=2, bg=(0, 0, 0)):
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 6, y - h - 8), (x + w + 6, y + 8), bg, -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def fig_lamp_floor():
    from vision.detector import Detector, load_config
    cap = cv2.VideoCapture(str(REPO / "data/venue_18nov/crowd0102.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
    ok, fr = cap.read()
    assert ok
    panels = []
    for cfg, title, good in (("detector_pinkblue.json", "BEFORE: daylight file (cyan s >= 40)", False),
                             ("detector_pinkblue_lamps.json", "AFTER: lamp file (cyan s >= 70)", True)):
        r = Detector(load_config(REPO / "config" / cfg)).detect(fr, find_target=False, want_masks=True)
        m = cv2.resize(r.masks["wing_right"], (fr.shape[1], fr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        pl = cv2.resize(r.masks["wing_left"], (fr.shape[1], fr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        img = (fr * 0.55).astype(np.uint8)
        img[m] = (255, 255, 0)
        img[pl] = (255, 0, 255)
        frac = 100 * m.mean()
        for d in r.plane_colour:
            x0, y0 = int(d.cx - d.w / 2), int(d.cy - d.h / 2)
            cv2.rectangle(img, (x0 - 10, y0 - 10), (int(x0 + d.w + 10), int(y0 + d.h + 10)), (0, 255, 0), 6)
        put(img, title, (30, 70), 1.7, (255, 255, 255), 4)
        put(img, f"cyan pixels: {frac:.1f}% of the picture", (30, 150), 1.3, (255, 255, 0), 3)
        put(img, "PLANE FOUND (green box)" if r.plane_colour else "NO PLANE: floor merged with the cyan wing",
            (30, 1240), 1.5, (0, 255, 0) if good else (80, 80, 255), 4)
        panels.append(cv2.resize(img, (1152, 648), interpolation=cv2.INTER_AREA))
    out = np.vstack([panels[0], np.full((12, 1152, 3), 255, np.uint8), panels[1]])
    cv2.imwrite(str(IMG / "changes_lamp_floor.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    wide = np.hstack([panels[0], np.full((648, 12, 3), 255, np.uint8), panels[1]])     # for the slides
    cv2.imwrite(str(IMG / "changes_lamp_floor_wide.jpg"), wide, [cv2.IMWRITE_JPEG_QUALITY, 85])


def fig_bank_pairs():
    """fly_182024's banking turn on the full-size saved pictures, the tracker as flown
    vs with --bank-pairs --width-hold (TUNING_LOG 3.16)."""
    import pi_view
    from vision.detector import Detector
    from vision.tracker import Tracker
    frames = sorted(glob.glob(str(REPO / "data/venue_16nov/flights/fly_182024_frames/*.jpg")))
    show = [174, 180, 186, 192]
    res = {}
    for key, extra in (("before", []), ("after", ["--bank-pairs", "--width-hold"])):
        p = pi_view.build_parser()
        a = p.parse_args(["--track", str(REPO / "config/detector_artificial.json"), "--raw-track",
                          "--verify", str(REPO / "results/verifier/models/plane_checker.onnx"),
                          "--search-scale", "0.25", "--motion-leash", "8", "--colour-rescue",
                          "--full-size-below", "120"] + extra)
        cfg, _ = pi_view.tracker_config(a, p)
        tr = Tracker(Detector(cfg), cfg)
        for f in frames:
            i = int(Path(f).stem)
            s = tr.step(cv2.imread(f), i / 30)
            if i in show:
                res[key, i] = (str(s.status), getattr(s, "cue", None), getattr(s, "roll", None),
                               None if s.x is None else (s.x, s.y))
    tiles = {"before": [], "after": []}
    half = 170
    for i in show:
        img = cv2.imread(str(REPO / f"data/venue_16nov/flights/fly_182024_frames/{i:06d}.jpg"))
        cx, cy = res["after", i][3]
        cx, cy = int(cx), int(cy)
        for key in ("before", "after"):
            status, cue, roll, pos = res[key, i]
            t = img.copy()
            if pos is not None:
                px, py = int(pos[0]), int(pos[1])
                if status == "tracking" and cue == "colour":
                    cv2.circle(t, (px, py), 26, (0, 255, 0), 3)
                    if roll is not None:
                        r = math.radians(roll)
                        dx, dy = int(70 * math.cos(r)), int(70 * math.sin(r))
                        cv2.line(t, (px - dx, py - dy), (px + dx, py + dy), (0, 255, 0), 3)
                else:
                    cv2.circle(t, (px, py), 26, (0, 165, 255), 3)
            x0, y0 = max(cx - half, 0), max(cy - half, 0)
            crop = cv2.resize(t[y0:y0 + 2 * half, x0:x0 + 2 * half], (340, 340))
            if key == "before":
                txt = {"tracking": f"{cue}, no roll" if roll is None else f"{cue}, roll {roll:.0f}",
                       "coasting": "guessing (coasting)", "searching": "LOST"}[status]
            else:
                txt = f"wing pair, roll {roll:.0f} deg" if roll is not None else status
            put(crop, f"frame {i}", (8, 26), 0.6, (255, 255, 255), 1)
            put(crop, txt, (8, 326), 0.62, (0, 255, 0) if (key == "after" or "colour" in txt) else (0, 165, 255), 2)
            tiles[key].append(crop)
    gap = np.full((340, 8, 3), 255, np.uint8)
    rows = []
    for key, title in (("before", "BEFORE (16 Nov flight settings)"), ("after", "AFTER: --bank-pairs --width-hold")):
        row = tiles[key][0]
        for tl in tiles[key][1:]:
            row = np.hstack([row, gap, tl])
        band = np.full((44, row.shape[1], 3), 255, np.uint8)
        cv2.putText(band, title, (6, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
        rows += [band, row]
    cv2.imwrite(str(IMG / "changes_bank_pairs.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return res


if __name__ == "__main__":
    IMG.mkdir(exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    print("days", fig_flight_days())
    fig_detection()
    fig_mistakes()
    fig_speed()
    print("control 19 vs 20 Nov (steer cap %, throttle pinned %, median |ze| m, frames)", fig_control())
    fig_kalman_check()
    fig_checker_versions()
    fig_lamp_floor()
    print("bank", fig_bank_pairs())
