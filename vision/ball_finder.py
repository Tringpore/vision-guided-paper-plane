"""Colour-cycle ball finder: the target ball is the thing that changes colour.

The target is a self-lit ball whose colour is switched by remote. Lots of
things in a room are red, green or blue, but nothing else changes colour on
the spot. So the finder follows every brightly coloured blob from frame to
frame and marks one as the ball when the same blob has shown 3 clearly
different colours (e.g. red -> green -> blue) within `window_s`.

Each frame:
  1. Shrink to `proc_width`, convert to HSV, keep bright saturated pixels
     (s >= s_min, v >= v_min; the ball is lit from inside, its reflection
     on the floor is dimmer) and split them into 6 hue classes (red,
     orange/yellow, green, cyan, blue, pink). Each class's connected
     regions are the blobs, so a red shirt next to blue jeans are 2 blobs.
     Light spill - the ceiling, floor or a face lit by the ball in its own
     colour - is less saturated than the ball: a blob is trimmed to its
     most saturated pixels (split_rel), and a blob much weaker than a
     same-coloured blob near it is "weak" (strength_rel) and its colour
     doesn't count. Pieces of one ball (cut by a cable, a washed-out
     middle, a hue on a class boundary) are joined.
  2. Match blobs to the tracks from the last frame by box overlap (or a
     short centre distance for a moving camera), with a size check. A track
     keeps its colour if a blob of that colour is still there; only when the
     old colour is GONE from that spot can the track take a new colour. A
     shirt with a logo, or a red bag beside a blue box, never "changes
     colour" this way - the ball does.
  3. A colour counts once it has been held `min_hold_frames` frames in a
     row. Colours count as different when their hues are >= hue_sep apart
     (OpenCV hue 0..180; 30 = 60 degrees: red / yellow / green / cyan-blue
     / pink-red are distinct, blue vs cyan or pink vs red are not).
  4. A track with `n_colours` distinct colours inside `window_s` becomes the
     ball (confirmed). After that it is followed whatever its colour,
     including white (low saturation, very bright) - which only a confirmed
     ball may be matched to, and only a ball-shaped white blob on the ball's
     last box, since lights and walls are white too. If the ball's track has
     slipped onto a surface it lights, its own stronger colour next to it
     takes over.
     There is one ball: while a confirmed ball is followed, no other track is
     confirmed (a wall it lights changes colour with it); if two are ready at
     once, the stronger colour wins.
  5. If the ball is unseen for `coast_s` (it switched colour at a new size,
     or turned off and on), or dropped after `keep_s`, a new blob that
     appears within `reacquire_s` close to where it was, at a similar size
     (reacquire_ratio), is taken as the ball again.

Works with the remote's slow fade, its fast R-G-B flash (~0.13 s per
colour) and manual colour presses. Use: finder.update(frame_bgr, t) per
frame; returns a dict with found, x, y, w, h (full-frame pixels), aim_x /
aim_y (-1..1 from the image centre: turn the dog until aim_x ~ 0), colour,
colours (distinct colours seen) and track id.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

DEFAULTS = {
    "proc_width": 320,       # work at this width (the result is scaled back)
    "s_min": 60,             # "coloured" pixel: saturation >= s_min ...
    "v_min": 170,            # ... and brightness >= v_min (the ball is lit from inside; its floor reflection is ~145)
    "white_s_max": 50,       # "white" pixel (confirmed ball only): saturation <= ...
    "white_v_min": 200,      # ... and brightness >= ...
    "white_fill_min": 0.55,  # ... and ball-shaped (fills its box), overlapping the ball's last box
    "min_area": 20,          # blob pixels at proc_width (20 px ~ a 5 px wide ball)
    "min_part": 4,           # smaller pieces are dropped before joining
    "merge_px": 3,           # same-colour pieces whose boxes are this close are one blob
    "split_rel": 0.75,       # cut a blob to pixels with S >= this x its 90th-percentile S (drops light spill)
    "strength_rel": 0.6,     # a colour counts only if mean S*V >= this x the strongest blob of that colour ...
    "near_frac": 1.5,        # ... within this x (its size + the other's size), centre to centre
    "fill_min": 0.35,        # blob pixels / box area (a ball fills ~0.78 of its box)
    "aspect_max": 3.0,       # box long side / short side
    "overlap_min": 0.3,      # box intersection / smaller box, to match a track
    "gate_frac": 0.5,        # ... or centre distance <= this x the track's box size
    "area_ratio_max": 4.0,   # blob vs track area, either way (blue light spills wider than red)
    "min_hold_frames": 2,    # frames in a row before a colour counts
    "hue_sep": 30,           # OpenCV hue units (x2 = degrees) between distinct colours
    "n_colours": 3,          # distinct colours to confirm the ball
    "window_s": 20.0,        # ... within this many seconds
    "keep_s": 3.0,           # a track survives this long unseen (ball between colours, off)
    "coast_s": 0.3,          # the ball unseen this long: a new blob where it was may take over
    "reacquire_s": 10.0,     # a lost ball may come back near the same place, at a similar size, within this
    "reacquire_frac": 1.5,   # ... with its centre within this x its old box size
    "reacquire_ratio": 2.0,  # ... and its area within this factor of the ball's
    "close_px": 3,           # morphological close (fills the valve dot, seams)
}

# Hue classes used to split blobs (OpenCV hue 0..179). Red wraps around 0.
CLASSES = [("red", 165, 10), ("yellow", 10, 35), ("green", 35, 85),
           ("cyan", 85, 100), ("blue", 100, 130), ("pink", 130, 165)]


def load_ball_config(path=None, overrides=None):
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(json.loads(Path(path).read_text()))
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def hue_dist(a, b):
    """Circular distance between two OpenCV hues (0..180)."""
    d = abs(a - b) % 180
    return min(d, 180 - d)


def circ_mean_hue(h):
    """Mean of OpenCV hues, treating 179 and 0 as neighbours."""
    ang = np.asarray(h, dtype=np.float32) * (2 * np.pi / 180)
    m = math.atan2(float(np.sin(ang).mean()), float(np.cos(ang).mean()))
    return (m * 180 / (2 * np.pi)) % 180


def distinct(hues, sep):
    """Hues that are pairwise >= sep apart (greedy, in the order given)."""
    out = []
    for h in hues:
        if all(hue_dist(h, o) >= sep for o in out):
            out.append(h)
    return out


def hue_name(h):
    if h is None:
        return "white"
    for name, lo, hi in CLASSES:
        if (lo <= h < hi) if lo < hi else (h >= lo or h < hi):
            return name
    return "red"


def overlap(a, b):
    """Box intersection / area of the smaller box. Boxes are (x, y, w, h)."""
    ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    return ix * iy / max(min(a[2] * a[3], b[2] * b[3]), 1)


def centre(box):
    return box[0] + box[2] / 2, box[1] + box[3] / 2


class Track:
    _next = 1

    def __init__(self, blob, t):
        self.id = Track._next
        Track._next += 1
        self.box, self.area, self.cls, self.hue = blob["box"], blob["area"], blob["cls"], blob["hue"]
        self.strength = blob["strength"]
        self.ref_area = float(blob["area"])     # smoothed size, so a few small frames don't shrink it
        self.first_t = self.last_t = t
        self.run_n, self.run_hues = (1, [blob["hue"]]) if blob["strong"] else (0, [])
        self.held = []               # [(t, hue)] colours held >= min_hold_frames (None = white)
        self.confirmed = False
        self.reacquired = False

    def size(self):
        return max(self.box[2], self.box[3])

    def update(self, blob, t, min_hold):
        self.strength = blob["strength"]
        if blob["cls"] != self.cls:
            self.cls, self.run_n, self.run_hues = blob["cls"], 0, []
        if blob["strong"]:                 # a weak frame (lit by something stronger) doesn't count
            self.run_n += 1
            self.run_hues.append(blob["hue"])
        else:
            self.box, self.area, self.hue, self.last_t = blob["box"], blob["area"], blob["hue"], t
            self.ref_area = 0.8 * self.ref_area + 0.2 * blob["area"]
            return
        if self.run_n == min_hold:
            hs = [h for h in self.run_hues if h is not None]
            self.held.append((t, circ_mean_hue(hs) if hs else None))
        elif self.run_n > min_hold:
            self.held[-1] = (t, self.held[-1][1])     # a colour held a long time counts as recent
            if len(self.run_hues) > 30:
                self.run_hues = self.run_hues[-30:]
        self.box, self.area, self.hue, self.last_t = blob["box"], blob["area"], blob["hue"], t
        self.ref_area = 0.8 * self.ref_area + 0.2 * blob["area"]

    def colours(self, t, window_s, sep):
        return distinct([h for (ht, h) in self.held if h is not None and t - ht <= window_s], sep)


class BallFinder:
    def __init__(self, cfg=None):
        self.cfg = load_ball_config(overrides=cfg) if cfg is None or isinstance(cfg, dict) else cfg
        self.tracks = []
        self.lost = None             # (t, box, size) of the last confirmed ball that was dropped
        self.scale = 1.0
        k = int(self.cfg["close_px"])
        self.kernel = np.ones((k, k), np.uint8) if k > 1 else None

    # --- blobs -----------------------------------------------------------
    def _parts(self, mask, lab_i, x, y, w, h, hsv, cls):
        """Sums for one piece: [x0, y0, x1, y1, area, cos(hue), sin(hue), S*V]."""
        sel = mask[y:y + h, x:x + w] == lab_i
        a = int(sel.sum())
        cs, sv = (0.0, 0.0), 0.0
        if cls != "white":
            roi = hsv[y:y + h, x:x + w][sel].astype(np.float32)
            hh = roi[:, 0] * (2 * np.pi / 180)
            cs = (float(np.cos(hh).sum()), float(np.sin(hh).sum()))
            sv = float((roi[:, 1] * roi[:, 2]).sum())
        return [x, y, x + w, y + h, a, cs[0], cs[1], sv]

    def _components(self, mask, cls, hsv, out, offset=(0, 0)):
        """Blobs of one class.

        Light spill: the ball tints the ceiling or a face next to it in its own colour, and
        that tint touches the ball. The tint is much less saturated, so a piece is cut down to
        its pixels with S >= split_rel x its 90th-percentile S (the ball's own core).
        Then pieces whose boxes are within merge_px are joined: a lit ball often splits into
        parts (its washed-out middle, a cable or tripod in front)."""
        c = self.cfg
        if self.kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        parts = []
        for i in range(1, n):
            x, y, w, h, a = (int(v) for v in st[i])
            if a < c["min_part"]:
                continue
            if cls != "white" and a >= c["min_area"] and c["split_rel"] > 0:
                sel = lab[y:y + h, x:x + w] == i
                sat = hsv[y:y + h, x:x + w, 1]
                cut = c["split_rel"] * np.percentile(sat[sel], 90)
                keep = sel & (sat >= cut)
                if keep.sum() < 0.9 * a:                    # a weaker fringe: split it off
                    sub = keep.astype(np.uint8)
                    if self.kernel is not None:
                        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, self.kernel) & sel.astype(np.uint8)
                    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
                    for k in range(1, n2):
                        x2, y2, w2, h2, a2 = (int(v) for v in st2[k])
                        if a2 >= c["min_part"]:
                            p = self._parts(lab2, k, x2, y2, w2, h2, hsv[y:y + h, x:x + w], cls)
                            parts.append([p[0] + x, p[1] + y, p[2] + x, p[3] + y] + p[4:])
                    continue
            parts.append(self._parts(lab, i, x, y, w, h, hsv, cls))
        m = c["merge_px"]
        merged = True
        while merged and len(parts) > 1:
            merged = False
            for i in range(len(parts)):
                for j in range(i + 1, len(parts)):
                    p, q = parts[i], parts[j]
                    if p[0] - m <= q[2] and q[0] - m <= p[2] and p[1] - m <= q[3] and q[1] - m <= p[3]:
                        parts[i] = [min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3])] + [
                            p[k] + q[k] for k in range(4, 8)]
                        del parts[j]
                        merged = True
                        break
                if merged:
                    break
        for x0, y0, x1, y1, a, cx, sy, sv in parts:
            w, h = x1 - x0, y1 - y0
            if a < c["min_area"] or a < c["fill_min"] * w * h or max(w, h) > c["aspect_max"] * min(w, h):
                continue
            hue = None if cls == "white" else (math.atan2(sy, cx) * 180 / (2 * np.pi)) % 180
            out.append({"cls": cls, "box": (x0 + offset[0], y0 + offset[1], w, h), "area": a, "hue": hue,
                        "strength": sv / a, "strong": True, "fill": a / float(w * h)})

    def blobs(self, hsv):
        """Coloured blobs. A blob is 'strong' if its mean S*V is >= strength_rel x the
        strongest blob of the same colour class near it: the ball is the source of its colour,
        a surface it lights (ceiling, floor, a face) is near it and weaker, and only strong
        blobs count towards colours. Things far away don't count, so a vivid red cable across
        the room can't stop a washed-out red ball from counting."""
        c = self.cfg
        H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        bright = (S >= c["s_min"]) & (V >= c["v_min"])
        out = []
        for name, lo, hi in CLASSES:
            inc = (H >= lo) & (H < hi) if lo < hi else (H >= lo) | (H < hi)
            m = (bright & inc).astype(np.uint8)
            if m.any():
                cls_blobs = []
                self._components(m, name, hsv, cls_blobs)
                for b in cls_blobs:
                    (bx, by), bs = centre(b["box"]), max(b["box"][2], b["box"][3])
                    top = max(o["strength"] for o in cls_blobs
                              if math.hypot(centre(o["box"])[0] - bx, centre(o["box"])[1] - by)
                              <= c["near_frac"] * (bs + max(o["box"][2], o["box"][3])))
                    b["strong"] = b["strength"] >= c["strength_rel"] * top
                out += cls_blobs
        return self._join_close_hues(out)

    def _join_close_hues(self, blobs):
        """A ball whose hue sits on a class boundary (blue/cyan at ~100, red/pink at ~165)
        comes out as two overlapping blobs of neighbouring classes; join them into one, named
        after the bigger part. Overlapping blobs of clearly different hues (a logo on a shirt)
        stay apart."""
        sep = self.cfg["hue_sep"]
        blobs = sorted(blobs, key=lambda b: -b["area"])
        out = []
        for b in blobs:
            for o in out:
                if overlap(o["box"], b["box"]) >= 0.5 and hue_dist(o["hue"], b["hue"]) < sep:
                    a1, a2 = o["area"], b["area"]
                    ang = [h * 2 * np.pi / 180 for h in (o["hue"], b["hue"])]
                    o["hue"] = (math.atan2(a1 * math.sin(ang[0]) + a2 * math.sin(ang[1]),
                                           a1 * math.cos(ang[0]) + a2 * math.cos(ang[1])) * 180 / (2 * np.pi)) % 180
                    x0, y0 = min(o["box"][0], b["box"][0]), min(o["box"][1], b["box"][1])
                    x1 = max(o["box"][0] + o["box"][2], b["box"][0] + b["box"][2])
                    y1 = max(o["box"][1] + o["box"][3], b["box"][1] + b["box"][3])
                    o["box"], o["area"] = (x0, y0, x1 - x0, y1 - y0), a1 + a2
                    o["strength"] = (o["strength"] * a1 + b["strength"] * a2) / (a1 + a2)
                    o["strong"] = o["strong"] or b["strong"]
                    break
            else:
                out.append(dict(b))
        return out

    def white_blobs(self, hsv, box):
        """White blobs near a confirmed ball (2x its box)."""
        c = self.cfg
        x, y, w, h = box
        x0, y0 = max(int(x - w / 2), 0), max(int(y - h / 2), 0)
        x1, y1 = min(int(x + 1.5 * w) + 1, hsv.shape[1]), min(int(y + 1.5 * h) + 1, hsv.shape[0])
        roi = hsv[y0:y1, x0:x1]
        if roi.size == 0:
            return []
        m = ((roi[..., 1] <= c["white_s_max"]) & (roi[..., 2] >= c["white_v_min"])).astype(np.uint8)
        out = []
        if m.any():
            self._components(m, "white", roi, out, offset=(x0, y0))
        return out

    # --- matching --------------------------------------------------------
    def _score(self, tr, b):
        """Match score of blob b for track tr, or None if they can't be the same thing."""
        c = self.cfg
        r = b["area"] / max(tr.ref_area, 1)
        if b["cls"] == "white":        # walls and lights are white too: a white blob must sit on the ball
            if (b["fill"] < c["white_fill_min"] or overlap(tr.box, b["box"]) < 0.5
                    or not 1 / c["reacquire_ratio"] <= r <= c["reacquire_ratio"]):
                return None
        if r > c["area_ratio_max"] or r < 1 / c["area_ratio_max"]:
            return None
        ov = overlap(tr.box, b["box"])
        (tx, ty), (bx, by) = centre(tr.box), centre(b["box"])
        d = math.hypot(tx - bx, ty - by) / max(tr.size(), 1)
        if ov < c["overlap_min"] and d > c["gate_frac"]:
            return None
        return ov - d

    def update(self, frame, t):
        c = self.cfg
        H0, W0 = frame.shape[:2]
        self.scale = W0 / float(c["proc_width"]) if W0 > c["proc_width"] else 1.0
        small = cv2.resize(frame, (int(round(W0 / self.scale)), int(round(H0 / self.scale))),
                           interpolation=cv2.INTER_AREA) if self.scale != 1.0 else frame
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        blobs = self.blobs(hsv)
        for tr in self.tracks:
            if tr.confirmed:
                blobs += self.white_blobs(hsv, tr.box)

        used = set()
        # confirmed tracks pick first, then the biggest
        for tr in sorted(self.tracks, key=lambda tr: (not tr.confirmed, -tr.area)):
            cand = []
            for i, b in enumerate(blobs):
                if i in used or (b["cls"] == "white" and not tr.confirmed):
                    continue
                s = self._score(tr, b)
                if s is not None:
                    cand.append((s, i))
                elif (tr.confirmed and b["strong"] and b["cls"] != "white"
                      and 1 / c["area_ratio_max"] <= b["area"] / max(tr.ref_area, 1) <= c["area_ratio_max"]):
                    # the ball sitting on a surface it lights: its own (strong) colour next to it wins
                    (tx, ty), (bx, by) = centre(tr.box), centre(b["box"])
                    if math.hypot(tx - bx, ty - by) <= c["near_frac"] * (tr.size() + max(b["box"][2], b["box"][3])):
                        cand.append((-10.0, i))
            if not cand:
                continue
            # prefer: the ball's own strong colour over a surface it lights; keeping the colour if
            # it is still there (a logo on a shirt doesn't change the shirt's colour); white last
            _, i = max(cand, key=lambda ci: (blobs[ci[1]]["strong"], blobs[ci[1]]["cls"] == tr.cls,
                                             blobs[ci[1]]["cls"] != "white", ci[0]))
            tr.update(blobs[i], t, c["min_hold_frames"])
            used.add(i)
            for j, b in enumerate(blobs):  # parts of the same ball (edge of a fade, highlight)
                if j not in used and overlap(tr.box, b["box"]) >= 0.8 and b["area"] <= tr.area:
                    used.add(j)

        for i, b in enumerate(blobs):
            if i not in used and b["cls"] != "white":
                self.tracks.append(Track(b, t))

        keep = []
        for tr in self.tracks:
            if t - tr.last_t <= c["keep_s"]:
                keep.append(tr)
            elif tr.confirmed:
                self.lost = (tr.last_t, tr.box, tr.size(), tr.ref_area)
        self.tracks = keep

        # Re-acquire: the ball was dropped (self.lost), or the confirmed track is coasting
        # (unseen for coast_s) - e.g. it turned on again in another colour at a different
        # size. A new track (<= 1 s old) near where it was, at a similar size, takes over.
        gone = self.lost
        coasting = [tr for tr in self.tracks if tr.confirmed and t - tr.last_t >= c["coast_s"]
                    and (not tr.reacquired or tr.last_t - tr.first_t >= 1.0)]   # no chains of hand-overs
        if coasting:
            tr = coasting[0]
            gone = (tr.last_t, tr.box, tr.size(), tr.ref_area)
        ready = []
        if gone and (coasting or not any(tr.confirmed for tr in self.tracks)):
            lt, lbox, lsize, larea = gone
            (lx, ly) = centre(lbox)
            ready = [tr for tr in self.tracks if not tr.confirmed and t - tr.first_t <= 1.0
                     and tr.first_t - lt <= c["reacquire_s"]
                     and math.hypot(lx - centre(tr.box)[0], ly - centre(tr.box)[1]) <= c["reacquire_frac"] * lsize
                     and 1 / c["reacquire_ratio"] <= tr.area / max(larea, 1) <= c["reacquire_ratio"]]
            for tr in ready:
                tr.reacquired = True
            if ready:
                self.tracks = [tr for tr in self.tracks if tr not in coasting]
        if not ready and not any(tr.confirmed for tr in self.tracks):   # one ball at a time
            ready = [tr for tr in self.tracks
                     if len(tr.colours(t, c["window_s"], c["hue_sep"])) >= c["n_colours"]]
        if ready:                      # several at once (a wall lit in step): the strongest colour
            best = max(ready, key=lambda tr: tr.strength)
            best.confirmed = True
            self.lost = None
        return self.result(t, W0, H0)

    def ball(self):
        live = [tr for tr in self.tracks if tr.confirmed]
        return max(live, key=lambda tr: (tr.last_t, tr.area)) if live else None

    def result(self, t, W, H):
        tr = self.ball()
        r = {"found": False, "coasting": False, "x": None, "y": None, "w": None, "h": None,
             "aim_x": None, "aim_y": None, "colour": None, "colours": [], "id": None,
             "n_tracks": len(self.tracks)}
        if tr is None:
            return r
        s = self.scale
        x, y, w, h = tr.box
        cx, cy = (x + w / 2) * s, (y + h / 2) * s
        r.update(found=tr.last_t == t, coasting=tr.last_t != t, x=cx, y=cy, w=w * s, h=h * s,
                 aim_x=(cx - W / 2) / (W / 2), aim_y=(cy - H / 2) / (H / 2),
                 colour=hue_name(tr.hue), id=tr.id,
                 colours=[hue_name(h) for h in tr.colours(t, self.cfg["window_s"], self.cfg["hue_sep"])])
        return r

    def candidates(self):
        """(box in full-frame pixels, colour name, colours seen, confirmed) for drawing."""
        s = self.scale
        return [(tuple(v * s for v in tr.box), hue_name(tr.hue), len(tr.held), tr.confirmed)
                for tr in self.tracks]
