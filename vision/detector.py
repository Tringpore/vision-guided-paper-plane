"""Single-frame detection of the plane and the target.

Every tunable number lives in a config dict (config/detector.json), so the
same code runs offline on the laptop and live on the Pi.

The plane is marked in one of two ways, chosen by "plane_mode":
  single  one colour marker (e.g. a tape strip on the tail)
  wings   each wing in its own colour (e.g. left pink, right green). A pair
          of blobs gives the plane's centre (midpoint), roll (tilt of the
          line between them) and apparent wingspan (their separation).

Plane cues. Each returns a list of candidates:
  colour  pixels whose HSV falls inside the marker's range. For
          retroreflective tape with a light by the lens, open S to 0-255 and
          set V high, so it simply picks the brightest pixels. In wings mode
          the candidates are the plausible left/right pairs.
  motion  pixels that differ from a learned picture of the empty scene. Works
          because the camera is still; it needs a few seconds of frames
          before launch to learn the background.
Target: pixels in the ball's colour range; the biggest round blob wins.

Coordinates in every Detection are full-size video pixels, whatever
process_scale is set to. Angles are in degrees with image y pointing down,
so roll is positive when the right wing is lower (the usual aircraft sign).
"""

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PLANE_MODES = ("single", "wings")

DEFAULT_CONFIG = {
    "plane_mode": "single",
    # Frames are shrunk by this factor before processing (speed vs detail).
    "process_scale": 0.5,
    # Single-marker mode.
    "plane": {
        # Hue 0-179 (OpenCV scale). If h_lo > h_hi the range wraps through 0 (for red).
        "colour": {"h_lo": 5, "h_hi": 25, "s_lo": 120, "s_hi": 255, "v_lo": 120, "v_hi": 255},
        # Areas are in full-size video pixels.
        "blob": {"min_area": 4, "max_area": 20000, "max_aspect": 8.0, "min_fill": 0.0},
        # Noise clean-up, in processed pixels. Opening removes specks (careful:
        # it also removes a far-away plane); closing fills small holes.
        "open_px": 0,
        "close_px": 2,
    },
    # Wings mode: one colour per wing. A wing seen nearly edge-on is a long
    # thin sliver, hence the high max_aspect.
    "wing_left": {
        "colour": {"h_lo": 150, "h_hi": 175, "s_lo": 100, "s_hi": 255, "v_lo": 100, "v_hi": 255},
        "blob": {"min_area": 4, "max_area": 40000, "max_aspect": 40.0, "min_fill": 0.0},
        "open_px": 0,
        "close_px": 2,
    },
    "wing_right": {
        "colour": {"h_lo": 35, "h_hi": 80, "s_lo": 100, "s_hi": 255, "v_lo": 100, "v_hi": 255},
        "blob": {"min_area": 4, "max_area": 40000, "max_aspect": 40.0, "min_fill": 0.0},
        "open_px": 0,
        "close_px": 2,
    },
    # Rules for which left/right blobs can be the same plane.
    "wings": {
        "max_area_ratio": 4.0,   # bigger wing blob / smaller one
        "sep_ratio_lo": 0.3,     # centre separation / average wing blob length
        "sep_ratio_hi": 4.0,
        "max_roll_deg": 75,      # assumes the plane never flies on its side
    },
    "motion": {
        "enabled": True,
        "history": 150,          # frames the background model remembers
        "var_threshold": 25,     # how different a pixel must be to count as moving
        "learn_rate": -1,        # -1 = automatic (from history)
        # Leave out pixels that are just a darker version of the background:
        # the plane's shadow on the floor (it fooled the tracker in flight08).
        "ignore_shadows": False,
        # Motion's own shrink factor (None = same as process_scale). Motion
        # processes the whole frame every time: on the Pi 5 at 2304x1296 it
        # took ~43 ms at 0.5 vs a 33 ms budget per frame, so use ~0.25 live.
        "scale": None,
        "blob": {"min_area": 4, "max_area": 20000, "max_aspect": 8.0, "min_fill": 0.0},
        "open_px": 1,
        "close_px": 3,
    },
    "target": {
        "colour": {"h_lo": 95, "h_hi": 130, "s_lo": 80, "s_hi": 255, "v_lo": 80, "v_hi": 255},
        "blob": {"min_area": 50, "max_area": 500000, "max_aspect": 2.0, "min_fill": 0.5},
        "open_px": 2,
        "close_px": 5,
    },
}

MAX_CANDIDATES = 20


@dataclass
class Detection:
    cx: float
    cy: float
    w: float
    h: float
    area: float      # pixel count, full-size pixels
    fill: float      # area / bounding-box area (circle ~0.79, square 1.0)
    source: str      # "colour", "motion", "wings" or "target"
    angle: float = 0.0    # tilt of the blob's long axis, degrees (-90..90)
    length: float = 0.0   # length along that axis, full-size pixels


@dataclass
class WingPose:
    """A left/right wing pair that could be the plane."""
    cx: float              # midpoint of the two wing blobs
    cy: float
    roll: float            # tilt of the line from left to right wing, degrees
    blob_roll: float       # average tilt of the two blobs themselves (second opinion)
    sep: float             # distance between the wing centres (shrinks with range)
    left: Detection
    right: Detection
    score: float

    def as_detection(self):
        x0 = min(self.left.cx - self.left.w / 2, self.right.cx - self.right.w / 2)
        x1 = max(self.left.cx + self.left.w / 2, self.right.cx + self.right.w / 2)
        y0 = min(self.left.cy - self.left.h / 2, self.right.cy - self.right.h / 2)
        y1 = max(self.left.cy + self.left.h / 2, self.right.cy + self.right.h / 2)
        return Detection(self.cx, self.cy, x1 - x0, y1 - y0,
                         self.left.area + self.right.area,
                         (self.left.fill + self.right.fill) / 2, "wings", self.roll, self.sep)


@dataclass
class FrameResult:
    plane_colour: list          # candidates, best first (wings mode: pair midpoints)
    plane_motion: list
    target: Detection | None
    wing_left: list = field(default_factory=list)    # wings mode only
    wing_right: list = field(default_factory=list)
    wing_pairs: list = field(default_factory=list)   # WingPose, same order as plane_colour
    masks: dict | None = None   # processed-size masks, only if asked for


# ---- config ----

def _merge(base, extra):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path=None):
    """Defaults, overridden by whatever the file contains (if it exists)."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None and Path(path).exists():
        _merge(cfg, json.loads(Path(path).read_text()))
    return cfg


def save_config(cfg, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cfg, indent=2))


# ---- building blocks ----

def colour_mask(hsv, c):
    """Binary mask of pixels inside the HSV range c."""
    lo_sv = (c["s_lo"], c["v_lo"])
    hi_sv = (c["s_hi"], c["v_hi"])
    if c["h_lo"] <= c["h_hi"]:
        return cv2.inRange(hsv, (c["h_lo"], *lo_sv), (c["h_hi"], *hi_sv))
    # Wrapping range, e.g. red = 170..179 plus 0..10
    return (cv2.inRange(hsv, (c["h_lo"], *lo_sv), (179, *hi_sv))
            | cv2.inRange(hsv, (0, *lo_sv), (c["h_hi"], *hi_sv)))


def clean_mask(mask, open_px, close_px):
    if open_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_px + 1,) * 2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    if close_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1,) * 2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def _axis(component):
    """Tilt (degrees) and length of a blob's long axis, from its moments."""
    m = cv2.moments(component, binaryImage=True)
    if m["m00"] == 0:
        return 0.0, 0.0
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    angle = 0.5 * math.degrees(math.atan2(2 * mu11, mu20 - mu02))
    # Largest spread along any direction; a bar of length L has variance L^2/12.
    lam = (mu20 + mu02) / 2 + math.sqrt(((mu20 - mu02) / 2) ** 2 + mu11 ** 2)
    return angle, math.sqrt(12 * lam)


def find_blobs(mask, blob, scale, offset, source):
    """Connected blobs in a processed-size mask that pass the size/shape filter.

    scale: processed pixels per full-size pixel. offset: full-size (x, y) of
    the mask's top-left corner (non-zero when searching a window).
    """
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area_k = 1.0 / (scale * scale)
    out = []
    for i in range(1, n):   # 0 is the background
        x, y, w, h, a = stats[i]
        area = a * area_k
        if not blob["min_area"] <= area <= blob["max_area"]:
            continue
        if max(w, h) / max(1, min(w, h)) > blob["max_aspect"]:
            continue
        fill = a / float(w * h)
        if fill < blob["min_fill"]:
            continue
        cx, cy = cents[i]
        angle, length = _axis((labels[y:y + h, x:x + w] == i).astype(np.uint8))
        out.append(Detection(
            cx=(cx + 0.5) / scale - 0.5 + offset[0],
            cy=(cy + 0.5) / scale - 0.5 + offset[1],
            w=w / scale, h=h / scale, area=area, fill=fill, source=source,
            angle=angle, length=length / scale))
    out.sort(key=lambda d: d.area, reverse=True)
    return out[:MAX_CANDIDATES]


def _angle_mean(a, b):
    """Average of two axis tilts that are only defined up to 180 degrees."""
    d = (b - a + 90) % 180 - 90
    return (a + d / 2 + 90) % 180 - 90


def pair_wings(lefts, rights, rules):
    """All plausible (left wing, right wing) pairs, best first.

    The left wing must be on the left (|roll| < 90), unless max_roll_deg is
    over 90 (the tracker's banked-pair look, tracker.bank_pairs, which only
    trusts such pairs near where it expects the plane)."""
    pairs = []
    for L in lefts:
        for R in rights:
            dx, dy = R.cx - L.cx, R.cy - L.cy
            if dx <= 0 and rules["max_roll_deg"] <= 90:
                continue
            roll = math.degrees(math.atan2(dy, dx))
            if abs(roll) > rules["max_roll_deg"]:
                continue
            ratio = max(L.area, R.area) / max(1e-9, min(L.area, R.area))
            if ratio > rules["max_area_ratio"]:
                continue
            sep = math.hypot(dx, dy)
            r = sep / max(1e-9, (L.length + R.length) / 2)
            if not rules["sep_ratio_lo"] <= r <= rules["sep_ratio_hi"]:
                continue
            pairs.append(WingPose(
                cx=(L.cx + R.cx) / 2, cy=(L.cy + R.cy) / 2, roll=roll,
                # Averaging also cancels dihedral (each wing tilted up by the same amount).
                blob_roll=_angle_mean(L.angle, R.angle),
                sep=sep, left=L, right=R, score=(L.area + R.area) / ratio))
    pairs.sort(key=lambda p: p.score, reverse=True)
    return pairs[:MAX_CANDIDATES]


# ---- detector ----

class Detector:
    def __init__(self, config=None):
        self.cfg = config if config is not None else load_config()
        self.reset_motion()

    def reset_motion(self):
        """Forget the learned background (e.g. after jumping in a video)."""
        m = self.cfg["motion"]
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=int(m["history"]), varThreshold=float(m["var_threshold"]),
            detectShadows=bool(m.get("ignore_shadows", False)))

    def apply_motion_params(self):
        """Push changed motion settings into the model without forgetting it."""
        m = self.cfg["motion"]
        self.bg.setHistory(int(m["history"]))
        self.bg.setVarThreshold(float(m["var_threshold"]))

    def learn_background(self, frame):
        """Feed a frame to the motion model only (e.g. empty scene before launch)."""
        if self.cfg["motion"]["enabled"]:
            self.bg.apply(self._shrink(frame, self.motion_scale()),
                          learningRate=self.cfg["motion"]["learn_rate"])

    def motion_scale(self):
        """Shrink factor for motion detection: its own setting, else process_scale.

        Motion has to process the whole frame every time (its background
        model must stay up to date everywhere), so on the Pi it needs a
        smaller copy than colour, which only looks inside the search window.
        """
        return self.cfg["motion"].get("scale") or self.cfg["process_scale"]

    def _shrink(self, img, s=None):
        s = self.cfg["process_scale"] if s is None else s
        if s >= 1.0:
            return img
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    def _colour_blobs(self, section, hsv, offset, masks, scale=None, colours=None):
        c = self.cfg[section]
        colour = dict(c["colour"], **colours[section]) if colours and section in colours else c["colour"]
        m = clean_mask(colour_mask(hsv, colour), c["open_px"], c["close_px"])
        if masks is not None:
            masks[section] = m
        return find_blobs(m, c["blob"], self.cfg["process_scale"] if scale is None else scale, offset, "colour")

    def detect(self, frame, roi=None, find_target=True, learn=True, want_masks=False, scale=None,
               motion=True, colours=None):
        """Detect in one BGR frame.

        roi: optional (x0, y0, x1, y1) in full-size pixels; the plane is only
             searched for inside it (the tracker's search window).
        learn: update the motion background with this frame. Pass False when
               showing the same frame repeatedly (paused), or it learns the
               plane as background.
        motion: False skips the motion cue (a second colour look at the same
                frame, e.g. the tracker's colour rescue).
        """
        s = self.cfg["process_scale"]
        H, W = frame.shape[:2]
        if roi is None:
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            x0, y0 = max(0, int(roi[0])), max(0, int(roi[1]))
            x1, y1 = min(W, int(np.ceil(roi[2]))), min(H, int(np.ceil(roi[3])))
        masks = {} if want_masks else None
        res = FrameResult([], [], None, masks=masks)
        # A window (almost) entirely off the picture - the predicted plane has
        # left it - has nothing to search; motion still learns the whole frame.
        empty = x1 - x0 < 8 or y1 - y0 < 8

        # Plane, colour cue: only the search window is processed.
        mode = self.cfg["plane_mode"]
        if mode not in PLANE_MODES:
            raise ValueError(f"plane_mode must be one of {PLANE_MODES}, not {mode!r}")
        hsv = None if empty else cv2.cvtColor(self._shrink(frame[y0:y1, x0:x1], scale), cv2.COLOR_BGR2HSV)
        if hsv is None:
            pass
        elif mode == "single":
            res.plane_colour = self._colour_blobs("plane", hsv, (x0, y0), masks, scale, colours)
        elif mode == "wings":
            res.wing_left = self._colour_blobs("wing_left", hsv, (x0, y0), masks, scale, colours)
            res.wing_right = self._colour_blobs("wing_right", hsv, (x0, y0), masks, scale, colours)
            res.wing_pairs = pair_wings(res.wing_left, res.wing_right, self.cfg["wings"])
            res.plane_colour = [p.as_detection() for p in res.wing_pairs]

        # Plane, motion cue: the background model must see the whole frame
        # every time, so the window is cut out of the motion mask afterwards.
        m = self.cfg["motion"]
        if m["enabled"] and motion:
            s = self.motion_scale()
            rate = m["learn_rate"] if learn else 0.0
            mm = self.bg.apply(self._shrink(frame, s), learningRate=rate)
            # With shadow detection on, shadow pixels come back as 127, not 255.
            mm = clean_mask(cv2.threshold(mm, 200, 255, cv2.THRESH_BINARY)[1],
                            m["open_px"], m["close_px"])
            sx0, sy0 = int(x0 * s), int(y0 * s)
            sx1, sy1 = int(np.ceil(x1 * s)), int(np.ceil(y1 * s))
            if not empty:
                res.plane_motion = find_blobs(mm[sy0:sy1, sx0:sx1], m["blob"], s,
                                              (sx0 / s, sy0 / s), "motion")
            if want_masks:
                masks["motion"] = mm

        if find_target:
            res.target, tm = self.detect_target(frame)
            if want_masks:
                masks["target"] = tm
        return res

    def detect_target(self, frame):
        """Best round blob in the target's colour range, searched over the whole frame."""
        t = self.cfg["target"]
        s = self.cfg["process_scale"]
        hsv = cv2.cvtColor(self._shrink(frame), cv2.COLOR_BGR2HSV)
        tm = clean_mask(colour_mask(hsv, t["colour"]), t["open_px"], t["close_px"])
        blobs = find_blobs(tm, t["blob"], s, (0, 0), "target")
        best = max(blobs, key=lambda d: d.area * d.fill, default=None)
        return best, tm
