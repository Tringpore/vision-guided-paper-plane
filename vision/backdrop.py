"""The target balloon as a backdrop: find the plane as a dark silhouette on it.

Over the balloon the plane loses its colours (25 Nov 2026: lit cyan, the whole
balloon passes the cyan wing range and the backlit plane is black; white, the
plane is a dark grey shape), so the colour cue loses it just as it reaches the
target, and the tracker coasted or jumped to the stand below (fly_201528,
fly_202216, fly_203555). But the balloon is one plain, bright disc, so anything
dark moving across it is the plane.

    bd = Backdrop.learn(frame, target_px)   # at the release: plane on the launcher, out of view
    bd.silhouettes(frame)                   # -> [Detection(source="silhouette")]

learn() finds the balloon near the target point (a lit balloon: the big
saturated blob around it; a white one: a circle fit), and keeps its grey picture
divided by its own median brightness. silhouettes() compares each frame the
same way: pixels clearly darker (relative to the disc's median now, so a lit
balloon fading or the camera's gain moving don't matter) than they were on the
empty balloon, inside the disc (not its shaded rim), grouped into blobs; blobs
long and thin enough for a wing seen edge-on or the plane from below are kept.
Only cv2/numpy; ~1 ms on a 200 px disc.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from vision.detector import Detection

DEFAULTS = {
    "search_px": 300,       # look for the balloon within this of the target point (full-size px)
    # Balloon radius (full-size px). Measured on every 22-25 Nov flight: the balloon at the venue's
    # ~15 m is 71-87 px; circles found where there was no balloon were 35-133 px.
    "min_r": 50,
    "max_r": 130,
    "lit_min_area": 4000,   # a lit (saturated) blob at least this big is the balloon
    "lit_min_sat": 60,
    "lit_min_val": 120,
    "plain_min_r": 60,      # a white (unlit) balloon: tighter, a circle fit finds round things everywhere
    "plain_max_r": 100,
    "plain_edge": 25.0,     # radial brightness gradient that counts as the balloon's outline
    "plain_min_support": 0.45,  # part of the circle that must be outline
    "plain_max_std": 28.0,  # the inside is even (no window frames, people, lettering)
    "plain_min_val": 125,   # and bright
    "plain_min_contrast": -5.0,  # and not darker than a ring just outside it
    "plain_max_sat": 80,    # and pale (a lit balloon is found by the saturated test first)
    "near_r": 2.3,          # the target point lies within this many radii of the centre (it is often
                            # clicked on the balloon's upper part)
    "edge": 0.92,           # only look inside this fraction of the radius (the rim is shaded)
    "dark": 0.18,           # a pixel this much darker (fraction of the disc's brightness) than when empty
    "min_area": 12,         # blob size limits (px)
    "max_area_frac": 0.2,   # bigger than this part of the disc: lighting, a person, not the plane
    "min_len": 12,          # blob's longest side (px)
    "min_aspect": 1.6,      # long side / short side
    "join": (3, 7),         # close gaps (rows, cols) so a wing and the body make one blob
    "align_px": 30,         # follow a camera shift up to this (the launch shakes the stand), 0 = off
    "align_min_response": 0.1,  # phase-correlation peak needed to trust the shift
    # A bigger knock (26 Nov: the release moved the balloon 30-59 px in the picture, fly_092058 /
    # fly_092830): the empty picture is found again by template matching, up to follow_px away,
    # on a follow_scale copy, and align_px refines what's left. Within follow_dead_px it counts as
    # no shift (a steady camera behaves exactly as before). Phase correlation alone lost the
    # balloon on the blurred frames just after the knock.
    "follow_px": 120,
    "follow_dead_px": 4,
    "follow_scale": 0.5,
    "follow_min_score": 0.5,    # normalised match needed to trust it (else the last shift is kept)
    "confirm_px": 0.25,     # learn(confirm=...): same centre within this many radii
    "confirm_size": 0.15,   # and the same radius within this fraction
    "static_s": 0.12,       # a shape already dark this long ago (or more, up to static_max_s)...
    "static_max_s": 0.5,
    "static_overlap": 0.6,  # ...over this part of its pixels is not moving: not the plane
    "slack_px": 2,          # a pixel counts as dark only if darker than the empty balloon within this
}


@dataclass
class Backdrop:
    cx: float
    cy: float
    r: float
    x0: int
    y0: int
    empty: np.ndarray       # grey crop around the balloon / its median inside the disc (float32)
    empty_min: np.ndarray   # the same, min over a small square (a few px of slack for edges)
    mask: np.ndarray        # uint8 disc (inner part) in the crop
    kind: str               # "lit" or "plain"
    p: dict
    shift: tuple = (0.0, 0.0)   # last camera shift found (px): the camera shakes at the launch
    tmpl: np.ndarray = None     # grey crop at follow_scale, to find the balloon again after a knock
    coarse: tuple = (0, 0)      # last big shift found by template matching (px, 0 while small)
    follow_score: float = 1.0

    @classmethod
    def learn(cls, frame, target_px, config=None, confirm=()):
        """Find the balloon around target_px in frame (plane not on it) or return None.
        confirm: other frames of the same moment; the balloon must be found in them too, in the
        same place and size (all of them; one may miss when there are 3 or more) (a circle fit on a wall or a pillar comes and goes with the
        frame: fly_165436 / fly_151557 on 18 and 20 Nov, when there was no balloon)."""
        p = dict(DEFAULTS)
        p.update(config or {})
        found = find_balloon(frame, target_px, p)
        if found is None:
            return None
        cx, cy, r, kind = found
        confirm = list(confirm)
        misses = 0
        for other in confirm:
            again = find_balloon(other, target_px, p)
            if (again is None or math.hypot(again[0] - cx, again[1] - cy) > p["confirm_px"] * r
                    or abs(again[2] - r) > p["confirm_size"] * r):
                misses += 1
        # one frame may miss when there are 3 or more (the release frame shakes, or the plane or a
        # person is in front of the balloon in it); with fewer, all must agree
        if misses > (1 if len(confirm) >= 3 else 0):
            return None
        h, w = frame.shape[:2]
        pad = r + p["align_px"] + 10       # room around the disc to see the camera's shift
        x0, y0 = max(int(cx - pad), 0), max(int(cy - pad), 0)
        x1, y1 = min(int(cx + pad), w), min(int(cy + pad), h)
        grey = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        mask = np.zeros(grey.shape, np.uint8)
        cv2.circle(mask, (int(round(cx - x0)), int(round(cy - y0))), max(int(r * p["edge"]), 1), 255, -1)
        med = float(np.median(grey[mask > 0])) if mask.any() else 0.0
        if med < 20:
            return None             # not a bright backdrop
        empty = grey / med
        k = 2 * int(p["slack_px"]) + 1
        empty_min = cv2.erode(empty, np.ones((k, k), np.uint8))
        g8 = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        fs = float(p["follow_scale"])
        tmpl = cv2.resize(g8, None, fx=fs, fy=fs, interpolation=cv2.INTER_AREA) if fs != 1 else g8
        return cls(cx, cy, r, x0, y0, empty, empty_min, mask, kind, p, tmpl=tmpl)

    def centre(self):
        """The balloon's centre in this frame (after the last shift found)."""
        return self.cx + self.shift[0], self.cy + self.shift[1]

    def _coarse(self, frame):
        """The camera's shift (int px) found by template matching; (0, 0) within follow_dead_px.
        Keeps the last one when unsure."""
        p = self.p
        m = int(p["follow_px"])
        if m <= 0 or self.tmpl is None:
            return self.coarse
        hh, ww = self.empty.shape
        h, w = frame.shape[:2]
        sx0, sy0 = max(self.x0 - m, 0), max(self.y0 - m, 0)
        sx1, sy1 = min(self.x0 + ww + m, w), min(self.y0 + hh + m, h)
        fs = float(p["follow_scale"])
        g = cv2.cvtColor(frame[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY)
        if fs != 1:
            g = cv2.resize(g, None, fx=fs, fy=fs, interpolation=cv2.INTER_AREA)
        th, tw = self.tmpl.shape
        if g.shape[0] < th or g.shape[1] < tw:
            return self.coarse
        _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(g, self.tmpl, cv2.TM_CCOEFF_NORMED))
        self.follow_score = float(score)
        if score < p["follow_min_score"]:
            return self.coarse
        dx = int(round(loc[0] / fs)) + sx0 - self.x0
        dy = int(round(loc[1] / fs)) + sy0 - self.y0
        d = p["follow_dead_px"]
        self.coarse = (0, 0) if abs(dx) <= d and abs(dy) <= d else (dx, dy)
        return self.coarse

    def _locate(self, frame):
        """(grey crop moved back onto the empty balloon, its median, coarse dx, dy) or None;
        sets self.shift."""
        hh, ww = self.empty.shape
        cdx, cdy = self._coarse(frame)
        ox, oy = self.x0 + cdx, self.y0 + cdy
        if ox < 0 or oy < 0:
            return None
        crop = frame[oy:oy + hh, ox:ox + ww]
        if crop.shape[:2] != (hh, ww):
            return None
        grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        inside = self.mask > 0
        med = float(np.median(grey[inside]))
        if med < 20:
            return None
        dx, dy = self._align(grey / med)
        self.shift = (cdx + dx, cdy + dy)
        if dx or dy:            # move this frame back onto the empty balloon
            grey = cv2.warpAffine(grey, np.float32([[1, 0, -dx], [0, 1, -dy]]), (ww, hh),
                                  borderMode=cv2.BORDER_REPLICATE)
            med = float(np.median(grey[inside]))
        return grey, med, cdx, cdy

    def follow(self, frame):
        """Only follow the camera's shift (no silhouettes): the balloon's centre in this frame."""
        self._locate(frame)
        return self.centre()

    def contains(self, x, y, margin=1.0):
        cx, cy = self.cx + self.shift[0], self.cy + self.shift[1]
        return (x - cx) ** 2 + (y - cy) ** 2 <= (margin * self.r) ** 2

    def _align(self, grey):
        """The camera's shift (dx, dy) since the backdrop was learned (0, 0 if unsure)."""
        p = self.p
        if p["align_px"] <= 0:
            return 0.0, 0.0
        win = cv2.createHanningWindow(grey.shape[::-1], cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(self.empty, grey, win)
        if resp < p["align_min_response"] or abs(dx) > p["align_px"] or abs(dy) > p["align_px"]:
            return 0.0, 0.0
        return float(dx), float(dy)

    def observe(self, frame, t=None):
        """Look at a frame (call it every frame while the backdrop is in use, so a dark shape that
        sits still can be told from the plane): the dark shapes on the balloon now, biggest first,
        positions in the frame. Shapes that were already dark in the same place static_s ago are
        left out: the plane crossing the balloon always moves (fly_194622: the stand's pole at the
        balloon's rim, after the camera shook, sat there for 0.6 s)."""
        p = self.p
        found = self._locate(frame)
        if found is None:
            return []
        grey, med, cdx, cdy = found
        inside = self.mask > 0
        dx, dy = self.shift[0] - cdx, self.shift[1] - cdy
        dark = ((self.empty_min - grey / med) > p["dark"]) & inside
        dark = cv2.morphologyEx(dark.astype(np.uint8) * 255, cv2.MORPH_CLOSE,
                                np.ones(p["join"], np.uint8))
        old = None
        if t is not None:
            hist = getattr(self, "_hist", [])
            old = next((m for tm, m in reversed(hist) if t - p["static_max_s"] <= tm <= t - p["static_s"]), None)
            self._hist = [(tm, m) for tm, m in hist if tm >= t - p["static_max_s"]] + [(t, dark > 0)]
        n, lab, st, cen = cv2.connectedComponentsWithStats(dark)
        out = []
        disc_area = float(inside.sum())
        for k in range(1, n):
            x, y, w, h, a = st[k]
            long_, short = max(w, h), max(min(w, h), 1)
            if a < p["min_area"] or a > p["max_area_frac"] * disc_area:
                continue
            if long_ < p["min_len"] or long_ / short < p["min_aspect"]:
                continue
            if old is not None:
                blob = lab[y:y + h, x:x + w] == k
                if float(old[y:y + h, x:x + w][blob].mean()) >= p["static_overlap"]:
                    continue        # it was there already: not moving, not the plane
            out.append(Detection(float(cen[k][0] + self.x0 + cdx + dx), float(cen[k][1] + self.y0 + cdy + dy),
                                 float(w), float(h), float(a), float(a) / max(w * h, 1), "silhouette",
                                 0.0 if w >= h else 90.0, float(long_)))
        out = sorted(out, key=lambda d: -d.area)
        self._last = (t, out)
        return out

    def silhouettes(self, frame, t=None):
        """observe()'s answer for this frame (worked out once per frame time)."""
        last = getattr(self, "_last", None)
        if t is not None and last is not None and last[0] == t:
            return last[1]
        return self.observe(frame, t)


def find_balloon(frame, target_px, p=None):
    """(cx, cy, r, kind) of the balloon around target_px, or None.
    Lit: the big saturated blob that holds (or is next to) the target point.
    Plain: the strongest circle (Hough) within search_px of the target."""
    q = dict(DEFAULTS)
    q.update(p or {})
    h, w = frame.shape[:2]
    tx, ty = float(target_px[0]), float(target_px[1])
    s = int(q["search_px"])
    x0, y0 = max(int(tx) - s, 0), max(int(ty) - s, 0)
    x1, y1 = min(int(tx) + s, w), min(int(ty) + s, h)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    crop = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lit = ((hsv[:, :, 1] >= q["lit_min_sat"]) & (hsv[:, :, 2] >= q["lit_min_val"])).astype(np.uint8)
    lit = cv2.morphologyEx(lit, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(lit)
    best = None
    for k in range(1, n):
        a = st[k, 4]
        if a < q["lit_min_area"]:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(cv2.findNonZero((lab == k).astype(np.uint8)))
        fill = a / (np.pi * r * r)
        near = np.hypot(cx + x0 - tx, cy + y0 - ty) <= r * q["near_r"]
        if fill >= 0.6 and near and q["min_r"] <= r <= q["max_r"] and (best is None or a > best[3]):
            best = (cx + x0, cy + y0, r, a)
    if best is not None:
        return best[0], best[1], best[2], "lit"
    # Plain (white) balloon: of the circles near the target, the one with a strong outline most of the
    # way round, an even, bright, pale inside, not darker than just outside it. Tuned on every flight
    # of 19-25 Nov (tests/test_backdrop.py): no false balloon where there was none.
    raw = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    grey = cv2.GaussianBlur(raw, (5, 5), 1.5)
    circles = cv2.HoughCircles(grey, cv2.HOUGH_GRADIENT, 1.2, q["plain_min_r"], param1=70, param2=25,
                               minRadius=int(q["plain_min_r"]), maxRadius=int(q["plain_max_r"]))
    if circles is None:
        return None
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
    yy, xx = np.mgrid[0:raw.shape[0], 0:raw.shape[1]]
    ang = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    best = None
    for cx, cy, r in circles[0][:60]:
        if np.hypot(cx + x0 - tx, cy + y0 - ty) > r * q["near_r"]:
            continue
        # edge support: the outline really is an edge, pointing out of the circle, most of the way round
        px = np.clip((cx + r * np.cos(ang)).astype(int), 0, raw.shape[1] - 1)
        py = np.clip((cy + r * np.sin(ang)).astype(int), 0, raw.shape[0] - 1)
        radial = np.abs(gx[py, px] * np.cos(ang) + gy[py, px] * np.sin(ang))
        support = float(np.mean(radial > q["plain_edge"]))
        inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.8 * r) ** 2
        inner = raw[inside]
        if inner.size < 50:
            continue
        even = float(np.std(inner))
        bright = float(np.median(inner))
        sat = float(np.median(hsv[:, :, 1][inside]))
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        ring = raw[(d2 >= (1.15 * r) ** 2) & (d2 <= (1.45 * r) ** 2)]
        contrast = bright - float(np.median(ring)) if ring.size else 0.0
        if support < q["plain_min_support"] or even > q["plain_max_std"] or bright < q["plain_min_val"] \
                or sat > q["plain_max_sat"] or contrast < q["plain_min_contrast"]:
            continue
        score = support - even / 100.0
        if best is None or score > best[3]:
            best = (cx + x0, cy + y0, r, score)
    if best is None:
        return None
    return float(best[0]), float(best[1]), float(best[2]), "plain"
