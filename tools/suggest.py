"""Suggest where a labelled box has moved to a few frames later.

Template matching: what the box looked like on its labelled frame is
searched for, one frame at a time, close to where it was last seen and at a
few slightly different sizes (the plane shrinks as it flies away). The
template always comes from the labelled frame, so errors don't build up from
copying a slightly-off match forward.

It uses only how the box looks, not the detector's colour settings, so
labels accepted from it are still an independent check on the detector -
as long as you look at each suggestion before accepting it.
"""

import cv2
import numpy as np

# Match quality is correlation (-1..1): on flight02 the plane scored
# 0.57-1.0 all the way out.
MIN_SCORE = 0.5                 # below this the box counts as lost
# Correlation is meaningless for a template of (nearly) one flat colour - it
# then "matches" any flat area. Such templates are compared by colour
# difference instead: score = 1 - rms difference / 255. Real wing boxes
# (edges + some background) vary by 28+ levels; a flat patch with video
# compression noise by ~5.
FLAT_STD = 12.0
FLAT_MIN_SCORE = 0.85           # rms colour difference under ~38 levels
# Size changes tried per frame. Weighted towards shrinking: flying away, the
# plane can shrink ~5 % a frame, and smaller steps fell behind (flight02).
SCALES = (0.92, 0.96, 1.0, 1.04)
# A smaller box fits inside a flat-coloured wing just as well as the right
# size, so a size change must win by this much; ties keep the size closest
# to the current one.
TIE = 0.005
MIN_SIZE = 4                    # px; smaller boxes can't be matched reliably


def _crop(img, cx, cy, w, h):
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    x1, y1 = x0 + int(round(w)), y0 + int(round(h))
    H, W = img.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H or x1 - x0 < MIN_SIZE or y1 - y0 < MIN_SIZE:
        return None
    return img[y0:y1, x0:x1]


def _scores(region, t, flat):
    """Match quality of template t at every position in region (higher = better)."""
    if flat:
        sq = cv2.matchTemplate(region.astype(np.float32), t.astype(np.float32), cv2.TM_SQDIFF)
        return 1.0 - np.sqrt(np.maximum(sq, 0) / t.size) / 255.0
    return cv2.matchTemplate(region, t, cv2.TM_CCOEFF_NORMED)


def track_box(get_frame, start, box, end):
    """Follow box = (cx, cy, w, h) from frame `start` to frame `end`.

    get_frame(i) returns frame i as a BGR image. Returns (cx, cy, w, h, score)
    on frame `end`, or None if the match got too poor (object hidden / gone).
    """
    cx, cy, w, h = box
    tmpl = _crop(get_frame(start), cx, cy, w, h)
    if tmpl is None:
        return None
    # Variation across pixels, per colour channel (a solid red patch is flat).
    flat = float(tmpl.reshape(-1, tmpl.shape[-1]).std(axis=0).max()) < FLAT_STD
    score = 1.0
    for f in range(start + 1, end + 1):
        img = get_frame(f)
        if img is None:
            return None
        H, W = img.shape[:2]
        found = []      # (score, |scale - 1|, cx, cy, w, h) per size tried
        for s in SCALES:
            tw, th = max(MIN_SIZE, int(round(w * s))), max(MIN_SIZE, int(round(h * s)))
            t = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
            # Search a little beyond the box: the plane moves only a few px per frame.
            m = 0.6 * max(tw, th) + 12
            x0, y0 = int(max(0, cx - tw / 2 - m)), int(max(0, cy - th / 2 - m))
            x1, y1 = int(min(W, cx + tw / 2 + m)), int(min(H, cy + th / 2 + m))
            region = img[y0:y1, x0:x1]
            if region.shape[0] < th or region.shape[1] < tw:
                continue
            _, sc, _, loc = cv2.minMaxLoc(_scores(region, t, flat))
            if np.isfinite(sc):
                found.append((sc, abs(s - 1.0), x0 + loc[0] + tw / 2, y0 + loc[1] + th / 2, tw, th))
        if not found:
            return None
        top = max(f[0] for f in found)
        score, _, cx, cy, w, h = min((f for f in found if f[0] >= top - TIE), key=lambda f: f[1])
        if score < (FLAT_MIN_SCORE if flat else MIN_SCORE):
            return None
    return cx, cy, w, h, score
