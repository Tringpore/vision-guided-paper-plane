"""Tune the detector's settings with sliders while watching a recorded video.

Usage:
    python tools/tune_detector.py data/flight01.mp4 [--config config/detector.json]

Windows: the video with detections drawn on it, the mask for the settings
you're editing (white = pixels that pass), and a slider panel.

Keys:
    m             switch plane marking: single marker <-> two wings
    1             sliders for the single marker / the left wing
    2             sliders for the right wing (wings mode)
    3             sliders for the target
    4             sliders for motion
    5             wing pairing rules (wings mode)
    space         play / pause          a / d    back / forward 1 frame
    A / D         back / forward 10 frames
    click video   read the colour (HSV) under the cursor
    c             centre the current colour range on the last clicked colour
    s             save settings to the config file
    Esc           quit (press twice if there are unsaved changes)

Drawn on the video: green = plane colour candidates (thick = best), magenta =
motion candidates, orange = target, white cross = your label for the plane
(if labels/<video>.csv exists). In wings mode: pink / lime = left / right
wing candidates, white line = best pair, with its roll.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import screen  # noqa: E402
from frames import FrameReader  # noqa: E402
from vision.detector import Detector, load_config, save_config  # noqa: E402

WIN, MASK_WIN, CTRL_WIN = "detector", "mask", "settings"
WARMUP = 30     # frames fed to the motion model after a jump

LEFT_COLOUR, RIGHT_COLOUR = (180, 105, 255), (60, 255, 170)   # BGR, as in the label tool

# Slider panels: (label, path into the config, slider max, unit).
# Stored value = slider position x unit.
def _colour_sliders(obj):
    return [
        ("H lo", (obj, "colour", "h_lo"), 179, 1),
        ("H hi", (obj, "colour", "h_hi"), 179, 1),
        ("S lo", (obj, "colour", "s_lo"), 255, 1),
        ("S hi", (obj, "colour", "s_hi"), 255, 1),
        ("V lo", (obj, "colour", "v_lo"), 255, 1),
        ("V hi", (obj, "colour", "v_hi"), 255, 1),
    ]

def _shape_sliders(obj):
    return [
        ("open px", (obj, "open_px"), 10, 1),
        ("close px", (obj, "close_px"), 15, 1),
        ("min area", (obj, "blob", "min_area"), 500, 1),
        ("max area x100", (obj, "blob", "max_area"), 5000, 100),
        ("max aspect x0.1", (obj, "blob", "max_aspect"), 500, 0.1),
        ("min fill %", (obj, "blob", "min_fill"), 100, 0.01),
    ]

SCALE_SLIDER = ("scale %", ("process_scale",), 100, 0.01)

# Panels are named after the config section they edit.
PANELS = {
    "plane": _colour_sliders("plane") + _shape_sliders("plane") + [SCALE_SLIDER],
    "wing_left": _colour_sliders("wing_left") + _shape_sliders("wing_left") + [SCALE_SLIDER],
    "wing_right": _colour_sliders("wing_right") + _shape_sliders("wing_right") + [SCALE_SLIDER],
    "target": _colour_sliders("target") + _shape_sliders("target") + [SCALE_SLIDER],
    "motion": [
        ("on/off", ("motion", "enabled"), 1, 1),
        ("threshold", ("motion", "var_threshold"), 200, 1),
        ("history", ("motion", "history"), 1000, 1),
    ] + _shape_sliders("motion") + [SCALE_SLIDER],
    "wings": [
        ("max area ratio x0.1", ("wings", "max_area_ratio"), 200, 0.1),
        ("sep ratio lo x0.1", ("wings", "sep_ratio_lo"), 100, 0.1),
        ("sep ratio hi x0.1", ("wings", "sep_ratio_hi"), 200, 0.1),
        ("max roll deg", ("wings", "max_roll_deg"), 90, 1),
    ],
}
PANEL_KEYS = {
    "single": {"1": "plane", "3": "target", "4": "motion"},
    "wings": {"1": "wing_left", "2": "wing_right", "3": "target", "4": "motion", "5": "wings"},
}


def get_path(cfg, path):
    for k in path[:-1]:
        cfg = cfg[k]
    return cfg[path[-1]]


def set_path(cfg, path, value):
    for k in path[:-1]:
        cfg = cfg[k]
    cfg[path[-1]] = value


def load_label_points(csv_path):
    """frame -> (cx, cy) of the plane from a label tool CSV.

    Uses the single-marker label, or else the midpoint of the two wing labels.
    """
    pts = {}
    if not csv_path.exists():
        return pts
    for row in csv.DictReader(open(csv_path)):
        f = int(row["frame"])
        if row.get("plane_cx"):
            pts[f] = (float(row["plane_cx"]), float(row["plane_cy"]))
        elif row.get("wing_left_cx") and row.get("wing_right_cx"):
            pts[f] = ((float(row["wing_left_cx"]) + float(row["wing_right_cx"])) / 2,
                      (float(row["wing_left_cy"]) + float(row["wing_right_cy"])) / 2)
    return pts


class Tuner:
    def __init__(self, video, config_path, max_w=1280, max_h=720, ui=1.0, mask_w=640, panel_w=420):
        """Sizes are screen pixels; ui is the display scaling (text and widgets grow with it)."""
        self.ui = ui
        self.mask_w = mask_w
        self.panel_w = panel_w
        self.panel_pos = None       # where the slider window goes (it's rebuilt per panel)
        self.video = Path(video)
        self.config_path = Path(config_path)
        self.cfg = load_config(self.config_path)
        self.det = Detector(self.cfg)
        self.reader = FrameReader(self.video)
        self.truth = load_label_points(REPO / "labels" / f"{self.video.stem}.csv")

        r = self.reader
        self.scale = min(1.0, max_w / r.width, max_h / r.height)
        self.disp = (int(r.width * self.scale), int(r.height * self.scale))

        self.frame = -1
        self.result = None
        self.playing = False
        self.panel = PANEL_KEYS[self.cfg["plane_mode"]]["1"]
        self.panel_built = False
        self.picked = None          # last clicked HSV
        self.dirty = False          # unsaved changes
        self.quit_armed = False
        self.redetect = False
        self.message = ""

    def px(self, n):
        """A size given for 100 % display scaling, in screen pixels."""
        return max(1, int(round(n * self.ui)))

    # ---- settings ----

    def build_panel(self):
        # Sliders can't be removed one by one, so the window is rebuilt.
        # (destroyWindow raises if the window doesn't exist yet.)
        if self.panel_built:
            cv2.destroyWindow(CTRL_WIN)
        self.panel_built = True
        cv2.namedWindow(CTRL_WIN, cv2.WINDOW_NORMAL)
        sliders = PANELS[self.panel]
        cv2.resizeWindow(CTRL_WIN, self.panel_w, self.px(34) * len(sliders) + self.px(10))
        if self.panel_pos:
            cv2.moveWindow(CTRL_WIN, *self.panel_pos)
        for label, path, top, unit in sliders:
            pos = int(round(float(get_path(self.cfg, path)) / unit))
            cv2.createTrackbar(label, CTRL_WIN, min(max(pos, 0), top), top,
                               lambda v, path=path, unit=unit: self.on_slider(path, v, unit))

    def on_slider(self, path, v, unit):
        if path == ("process_scale",):
            v = max(v, 10)          # 10% minimum
        value = round(v * unit, 4) if unit != 1 else int(v)
        if path == ("motion", "enabled"):
            value = bool(v)
        set_path(self.cfg, path, value)
        if path[0] == "motion":
            self.det.apply_motion_params()
        if path == ("process_scale",):
            self.jump(self.frame)   # motion model was learned at the old size
        self.dirty = True
        self.redetect = True

    def switch_mode(self):
        mode = "wings" if self.cfg["plane_mode"] == "single" else "single"
        self.cfg["plane_mode"] = mode
        self.panel = PANEL_KEYS[mode]["1"]
        self.build_panel()
        self.dirty = self.redetect = True
        self.message = f"plane marking: {mode}"

    def centre_on_picked(self):
        if self.picked is None or "colour" not in self.cfg[self.panel]:
            self.message = "click a colour first, on a colour panel"
            return
        h, s, v = self.picked
        c = self.cfg[self.panel]["colour"]
        c.update(h_lo=(h - 10) % 180, h_hi=(h + 10) % 180,
                 s_lo=max(0, s - 60), s_hi=255, v_lo=max(0, v - 60), v_hi=255)
        self.build_panel()
        self.dirty = self.redetect = True
        self.message = f"range centred on H{h} S{s} V{v}"

    # ---- frames ----

    def jump(self, i):
        """Go to frame i, keeping the motion model sensible."""
        i = max(0, min(self.reader.count - 1, i))
        if i != self.frame + 1:
            # Not the next frame: relearn the background from the frames before it.
            self.det.reset_motion()
            for j in range(max(0, i - WARMUP), i):
                self.det.learn_background(self.reader.get(j))
        self.frame = i
        self.result = self.det.detect(self.reader.get(i), learn=True, want_masks=True)
        self.redetect = False

    # ---- mouse / keys ----

    def on_mouse(self, event, x, y, flags, _):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        img = self.reader.get(self.frame)
        fx, fy = int(x / self.scale), int(y / self.scale)
        patch = img[max(0, fy - 2):fy + 3, max(0, fx - 2):fx + 3]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        self.picked = tuple(int(v) for v in np.median(hsv, axis=0))
        self.message = f"H{self.picked[0]} S{self.picked[1]} V{self.picked[2]} at ({fx}, {fy})"

    def handle_key(self, k):
        if k != "\x1b":
            self.quit_armed = False
        if k == "\x1b":
            if self.dirty and not self.quit_armed:
                self.quit_armed = True
                self.message = "unsaved changes: Esc again to quit, s to save"
                return True
            return False
        keys = PANEL_KEYS[self.cfg["plane_mode"]]
        if k in keys:
            self.panel = keys[k]
            self.build_panel()
        elif k == "m":
            self.switch_mode()
        elif k == " ":
            self.playing = not self.playing
        elif k == "d":
            self.jump(self.frame + 1)
        elif k == "a":
            self.jump(self.frame - 1)
        elif k == "D":
            self.jump(self.frame + 10)
        elif k == "A":
            self.jump(self.frame - 10)
        elif k == "c":
            self.centre_on_picked()
        elif k == "s":
            save_config(self.cfg, self.config_path)
            self.dirty = False
            self.message = f"saved {self.config_path.name}"
        return True

    # ---- drawing ----

    def render(self):
        s = self.scale
        img = cv2.resize(self.reader.get(self.frame), self.disp, interpolation=cv2.INTER_AREA)
        P = lambda x, y: (int(round(x * s)), int(round(y * s)))
        u = self.px

        def box(d, colour, thick):
            cv2.rectangle(img, P(d.cx - d.w / 2, d.cy - d.h / 2),
                          P(d.cx + d.w / 2, d.cy + d.h / 2), colour, u(thick))

        res = self.result
        mode = self.cfg["plane_mode"]
        for d in res.plane_motion:
            box(d, (255, 0, 255), 1)
        found = f"colour candidates {len(res.plane_colour)}"
        if mode == "single":
            for i, d in enumerate(res.plane_colour):
                box(d, (60, 220, 60), 2 if i == 0 else 1)
        else:
            for d in res.wing_left:
                box(d, LEFT_COLOUR, 1)
            for d in res.wing_right:
                box(d, RIGHT_COLOUR, 1)
            for i, p in enumerate(res.wing_pairs):
                thick = 2 if i == 0 else 1
                cv2.line(img, P(p.left.cx, p.left.cy), P(p.right.cx, p.right.cy),
                         (255, 255, 255), u(thick))
                if i == 0:
                    box(p.left, LEFT_COLOUR, 2)
                    box(p.right, RIGHT_COLOUR, 2)
            found = (f"left {len(res.wing_left)}  right {len(res.wing_right)}  "
                     f"pairs {len(res.wing_pairs)}")
            if res.wing_pairs:
                p = res.wing_pairs[0]
                found += f"  roll {p.roll:+.1f} deg (blob tilt {p.blob_roll:+.1f})  sep {p.sep:.0f} px"
        if res.target:
            t = res.target
            cv2.circle(img, P(t.cx, t.cy), max(3, int(max(t.w, t.h) / 2 * s)), (0, 160, 255), u(2))
        if self.frame in self.truth:
            cv2.drawMarker(img, P(*self.truth[self.frame]), (255, 255, 255), cv2.MARKER_CROSS,
                           u(18), u(1))

        keys = " ".join(f"{k}={v}" for k, v in PANEL_KEYS[mode].items())
        lines = [
            f"frame {self.frame + 1}/{self.reader.count}   marking: {mode.upper()} (m)   "
            f"editing: {self.panel.upper()}   [{keys}]"
            f"{'   PLAYING' if self.playing else ''}{'   *unsaved*' if self.dirty else ''}",
            f"{found}   motion {len(res.plane_motion)}   "
            f"target {'found' if res.target else '-'}   {self.message}",
        ]
        cv2.rectangle(img, (0, 0), (self.disp[0], u(46)), (0, 0, 0), -1)
        for i, line in enumerate(lines):
            cv2.putText(img, line, (u(8), u(18) + u(20) * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5 * self.ui, (255, 255, 255), u(1), cv2.LINE_AA)
        cv2.imshow(WIN, img)

        if self.panel == "wings":   # pairing rules: show both wing masks together
            l, r = res.masks.get("wing_left"), res.masks.get("wing_right")
            mask = None if l is None or r is None else cv2.max(l, r)
        else:
            mask = res.masks.get(self.panel)
        if mask is None:
            mask = np.zeros((10, 10), np.uint8)
        mw = self.mask_w
        cv2.imshow(MASK_WIN, cv2.resize(mask, (mw, int(mw * mask.shape[0] / mask.shape[1])),
                                        interpolation=cv2.INTER_NEAREST))

    # ---- main loop ----

    def run(self, layout=False):
        """layout: arrange the windows - video on the left, mask and sliders to its right."""
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(MASK_WIN, cv2.WINDOW_AUTOSIZE)
        if layout:
            x = self.disp[0] + self.px(20)
            mask_h = int(self.mask_w * self.reader.height / self.reader.width)
            cv2.moveWindow(WIN, 0, 0)
            cv2.moveWindow(MASK_WIN, x, 0)
            self.panel_pos = (x, mask_h + self.px(45))     # below the mask (+ its title bar)
        cv2.setMouseCallback(WIN, self.on_mouse)
        self.build_panel()
        self.jump(0)
        frame_ms = max(1, int(1000 / self.reader.fps))

        while True:
            if self.playing:
                if self.frame >= self.reader.count - 1:
                    self.playing = False
                else:
                    self.jump(self.frame + 1)
            elif self.redetect:
                # Same frame, new settings: don't let the motion model learn it again.
                self.result = self.det.detect(self.reader.get(self.frame), learn=False,
                                              want_masks=True)
                self.redetect = False
            self.render()
            key = cv2.waitKey(frame_ms if self.playing else 30)
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key != -1 and not self.handle_key(chr(key & 0xFF)):
                break
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="Tune detector settings on a recorded video.")
    p.add_argument("video")
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    a = p.parse_args()

    # Video on the left; mask and sliders stacked in a column to its right.
    scr = screen.setup()
    col = scr.px(420)
    tuner = Tuner(a.video, a.config,
                  max_w=scr.width - col - scr.px(40), max_h=scr.height - scr.px(50),
                  ui=scr.ui, mask_w=scr.px(360), panel_w=col)
    tuner.run(layout=True)


if __name__ == "__main__":
    main()
