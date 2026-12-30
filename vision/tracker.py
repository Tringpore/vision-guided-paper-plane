"""Follow the plane from frame to frame with a Kalman filter.

The detector looks at one frame at a time. The tracker adds memory:

  predict   where the plane should be now, from where it was and how fast it
            was moving (constant-velocity model), and how unsure that is
  search    run the detector only in a window around the prediction - so a
            person or an orange bag elsewhere in the picture can't be picked
  choose    the candidate that fits the prediction best (statistically, the
            smallest Mahalanobis distance), preferring colour over motion
  update    blend prediction and measurement, weighted by how much each is
            trusted (the Kalman gain)

If nothing fits it "coasts" on the prediction for a while; after too many
misses (or once it's too unsure) it declares the track lost and goes back to
searching the whole frame.

State, all in full-size image pixels (+ degrees for roll):
    x, vx      horizontal position and speed (px, px/s)
    y, vy      vertical
    w, vw      apparent width of the plane (px): shrinks as it flies away
    r, vr      roll (deg), from the wing pair (wings mode only)

The plane is close and large at launch, where colour detection is reliable,
so the track starts from colour only. Far away colour washes out and the
motion cue keeps it going (flight02: colour found the plane in 0/39 frames
at 10-20 px, motion in 38/39).
"""

import copy
import math
from dataclasses import dataclass, replace

import numpy as np

from vision.detector import Detection, colour_mask, pair_wings

TRACKER_DEFAULTS = {
    # How hard the plane can change speed (1 std, per second^2). Bigger =
    # follows sudden turns faster but smooths less. 1200 and motion_pos_px 4
    # came from a grid search on flight02 and held up on flights 6-8.
    "accel_px": 1200.0,
    "accel_width": 150.0,
    "accel_roll": 400.0,
    # Measurement noise (1 std). Colour: measured 0.65 px jitter on a still
    # plane at ~3 m; grows with distance, hence the part proportional to width.
    "colour_pos_px": 1.5,
    "colour_pos_per_width": 0.03,
    "colour_width_px": 3.0,
    "roll_deg": 3.0,
    # Motion blobs cover the whole plane (and sometimes its shadow): noisier.
    "motion_pos_px": 4.0,
    # A moving blob only counts if it's plane-sized: its longer side at most
    # this many times the plane's expected width (or the floor, in px). People
    # walking behind are tall blobs; in flight02 the plane passed one and the
    # merged blob (58x80) dragged the track off the plane (30x22).
    "motion_size_factor": 2.5,
    "motion_size_floor": 40,
    # ...and isn't much taller than wide: from behind the plane is wide
    # (30x22 in flight02), a walking person is tall (22x68).
    "motion_max_tall": 2.0,
    "min_width": 4.0,
    # Roll is only measured while colour sees both wings. Without that it
    # can't be known for long, so it's reported as unknown (None) once its
    # uncertainty passes this (1 std, degrees): ~0.25 s after the last pair.
    "roll_max_std": 15.0,
    # Frames without a roll reading: the roll rate is multiplied by this each
    # frame (a plane can't keep rolling at 180 deg/s - flight02 extrapolated
    # past 100 deg without it), and roll is kept within +/- max_roll.
    "roll_rate_decay": 0.7,
    "max_roll": 90.0,
    # A candidate is accepted if its Mahalanobis distance^2 is under this
    # (9.21 = 99% for 2 dimensions).
    "gate": 9.21,
    # Search window: this many standard deviations around the prediction,
    # plus the plane's size, at least min_window px across.
    "window_sigmas": 4.0,
    "min_window": 80,
    # Start a track after this many frames of a steady colour detection.
    "acquire_frames": 3,
    "acquire_max_jump_px": 30,
    # Give up after this many frames with nothing accepted, or once the
    # position is this unsure (1 std, px).
    "max_coast": 15,
    # Motion may hold the track for at most this many frames since colour (or
    # the learned detector) last saw the plane; after that motion candidates
    # are ignored until colour finds it again (0 = no limit). Motion alone
    # wanders onto the floor, walls and people - mostly after the plane has
    # landed or left - and without a limit it held them for seconds
    # (TUNING_LOG 3.13).
    "motion_leash": 0,
    # Colour rescue (needs verify_weights; off by default): on a frame where
    # only motion or nothing held the track, look for a colour pair in a wider
    # square around the prediction (rescue_widths x the plane's width each way,
    # rescue_min_px..rescue_max_px). If the plane checker says one is the plane
    # (and it is 0.4-2.5x the expected width), jump the track to it. A turning
    # plane leaves the straight-line prediction's gate while its colours are
    # still plainly visible (TUNING_LOG 3.13).
    "colour_rescue": False,
    "rescue_widths": 4.0,
    "rescue_min_px": 200,
    "rescue_max_px": 450,
    "max_pos_std": 60.0,
    # Optional learned detector (YOLO, vision/learned.py): OFF unless a weights
    # file is given. When on, it runs on the search window and its boxes are
    # an extra candidate source, tried after colour and before motion. It
    # measures position only. Experimental - see docs/TUNING_LOG.md 3.10.
    # It only runs when no colour candidate fits (colour would win anyway), and
    # then only on every learned_every-th tracking frame (1 = every one; the Pi
    # CPU needs ~31 ms per call, 3.10c).
    "learned_weights": None,
    "learned_conf": 0.25,
    "learned_imgsz": 320,
    "learned_pos_px": 3.0,
    "learned_every": 1,
    # learned_async: run it in a background thread instead (3.10d); its boxes
    # arrive a frame or more late; each box corrects where the filter thought
    # the plane was at that frame, and that correction is carried to now
    # (older than learned_max_age_s: dropped).
    # learned_sim_lag > 0 replaces the thread by a fixed lag in frames (for
    # scoring replays repeatably). learned_every doesn't apply when async.
    "learned_async": False,
    "learned_sim_lag": 0,
    "learned_max_age_s": 0.2,
    # Re-finding a lost plane with the learned detector (needs learned_weights;
    # 0 = off). Otherwise only colour can start a track again. For this many
    # seconds after a track is dropped, while colour finds nothing, the
    # learned detector looks in a window around where the plane should be
    # (last good position + velocity x time), growing by reacquire_grow_px per
    # second, but never wider than reacquire_widths x the plane's last width
    # (the window is shrunk to learned_imgsz: too wide and a far plane becomes
    # too small to see) nor reacquire_max_window; reacquire_frames boxes in a
    # row that agree restart the track. Experimental - docs/TUNING_LOG.md 3.10j.
    "reacquire_s": 0.0,
    "reacquire_grow_px": 50.0,
    "reacquire_widths": 12.0,
    "reacquire_max_window": 480,
    "reacquire_frames": 2,
    # YOLO as a check on the other cues (needs learned_weights; 0 = off): drop
    # the track after this many frames in a row where the learned detector
    # looked at the search window and nothing it found fitted, while only
    # motion (or nothing) held the track - e.g. the plane has vanished and
    # motion is following its shadow. With reacquire_s, the drop lets
    # re-finding look for it. Only while the plane is at least
    # learned_veto_min_width px wide (the width colour or the learned detector
    # last measured; the filter's width only follows colour, so it goes stale
    # while the learned detector holds the track): smaller, the detector misses
    # about half of the real planes (3.10), so its silence means little.
    # Experimental - docs/TUNING_LOG.md 3.10k.
    "learned_veto_frames": 0,
    "learned_veto_min_width": 20.0,
    # Plane checker (tools/verifier_train.py; 13 Nov 2026): a small classifier
    # that looks at a crop around each colour candidate and says plane / not
    # plane. Candidates below verify_threshold are ignored (posters, lettering,
    # people, glass). .pt (ultralytics) or .onnx (OpenCV, the Pi). None = off.
    "verify_weights": None,
    "verify_threshold": 0.5,
    "verify_imgsz": 96,
    "verify_max": 3,           # check at most this many candidates per frame
    # Scenery mask (0 = off): a colour pair seen at the same spot (within one
    # static_cell_px cell) for static_mask_s seconds is scenery - a flying plane
    # never stays put - and pairs there are ignored from then on. For throw-in
    # only: a plane parked for a runway start also sits still.
    "static_mask_s": 0.0,
    "static_cell_px": 48,
    # A masked cell only drops candidates about the size of the scenery learned
    # there: width within static_mask_width_ratio either way (0 = any size).
    # 24 Nov 2026, fly_163304: the balloon's stand (a ~60 px pair right under
    # the target) was masked, and the plane flying in front of it at 200-500 px
    # was dropped with it on every frame - never tracked.
    "static_mask_width_ratio": 2.0,
    # Scenery guard (with the scenery mask on, i.e. static_mask_s > 0, unless
    # this is False; 22 Nov 2026, fly_170303): while waiting for the plane the
    # picture is also swept in static_scan_px tiles at full size with the
    # tracking colours (relax_tracking), static_scan_tiles tiles a frame -
    # this is how the tracker looks inside its window, and it finds pairs the
    # quarter-size search doesn't (a red barrier rope + the teal glass of a
    # door: found in a 400 px window, never in the whole picture, where only
    # the biggest blobs are kept). A cell where a pair turns up in
    # static_scan_hits sweeps is scenery. While a track is running, a
    # candidate in or next to a scenery cell (or a static_mask cell) is dropped
    # unless it is within max(static_guard_widths x the plane's width,
    # static_guard_px) of the prediction: the tracker may not JUMP there; the
    # plane it is following is never dropped, even where it passes in front of
    # the scenery. Searching, also after a lost track, is unchanged.
    "static_guard": True,
    "static_scan_px": 400,
    # 1 tile a frame (32 a sweep: ~1.1 s, so scenery is known ~2.1 s after the
    # start, arm phase included): on pi5 3 tiles made waiting frames 29 ms
    # median and dropped 14% of them; 1 tile 22.6 ms, none dropped (22 Nov 2026).
    "static_scan_tiles": 1,
    "static_scan_hits": 2,
    "static_guard_widths": 1.5,
    "static_guard_px": 40.0,
    # ...but never more than this (24 Nov 2026, fly_171304: width hold kept a
    # close-up 181 px width, so the guard let the track jump 180 px onto the
    # balloon's tripods).
    "static_guard_max_px": 100.0,
    # A rope makes false wing pairs anywhere along its length, but a scan
    # catches only some of them: in fly_184535 (22 Nov 2026) the startup scan
    # marked the left barrier rope at cells 10-14 and 18 of row 15, and the
    # track jumped 230 px from the plane onto the gap between them (x ~785).
    # For the guard, a cell between two scenery cells of the same row with at
    # most static_gap_cells non-scenery cells between them counts as scenery
    # too (0 = off).
    "static_gap_cells": 4,
    # Planes never hover (22 Nov 2026): a plane in flight never stays still in
    # the picture unless it flies along the line of sight - and then its width
    # changes. The tracker held a red barrier rope + the teal glass of a door
    # next to the target for up to 4 s (fly_170643, fly_172529, fly_174250; a
    # replay of fly_175844 slid onto it from the plane). While a track runs,
    # if hover_frac of the MEASURED positions (colour / motion updates, not
    # predictions) of the last hover_s stay within hover_px of their median and
    # the widths colour measured there (ordinary pairs) stay within
    # hover_size_ratio - or of the last hover_long_s when colour measured no
    # width there (banked pairs, motion) - it is not the plane: the track is
    # dropped, the spot (and the cells around it) becomes scenery for the rest
    # of the run (the searching mask and the guard skip it), and the search
    # starts again. From the logs (TUNING_LOG 3.19): the real plane stayed
    # within 10 px for at most 0.77 s (fly_164459, flying straight away: its
    # width halved meanwhile) and within 15 px for 0.87 s (fly_165151); the
    # rope 2.3 s (fly_170643) with no width measured.
    "hover": True,
    "hover_px": 12.0,
    "hover_s": 0.6,
    "hover_long_s": 1.0,
    "hover_frac": 0.8,
    "hover_size_ratio": 1.15,       # hover_s: colour measured the width there, and it stayed within this
    "hover_long_size_ratio": 1.5,   # hover_long_s: unless the width clearly grew or shrank (along the line of sight)
    "hover_min_frames": 6,
    "hover_max_gap_s": 0.2,     # measured all along: no gap between measured frames longer than this
    # Close but still (25 Nov 2026, fly_151845): a track at least close_still_px
    # wide is the plane within ~3 m, which crosses or shrinks across the picture
    # within a fraction of a second. If its fixes of the last close_still_s
    # (close_still_min of them) all stay within close_still_frac x its width
    # and the size of what was seen stays within close_still_size_ratio, it is
    # not the plane: dropped as hovering. There a pink object at the bottom of
    # the picture paired with the plane's cyan wing into a 670 px "plane"
    # centred on empty floor (banked, so its width was never re-measured) and
    # held it from release to +0.6 s while the real plane flew off. 0 = off.
    "close_still_px": 250.0,
    "close_still_s": 0.25,
    "close_still_min": 6,
    "close_still_frac": 0.02,
    "close_still_size_ratio": 1.15,
    # Still on scenery (24 Nov 2026, fly_162120 / fly_162253): the hover rule
    # needs fixes on every frame, and a track that slides from the plane onto
    # the balloon's stand gets them only now and then (coasting in between),
    # so it held the stand for seconds. On a spot already known as scenery
    # (static mask, scene check, an earlier hover) the bar is lower: the fixes
    # of the last scenery_still_s, gaps allowed, at least scenery_still_min of
    # them, scenery_still_frac within scenery_still_px of their median, and the
    # width neither shrinking nor growing beyond scenery_still_size_ratio
    # between the first and second half (a plane flying straight away at the
    # target shrinks) - then it's dropped as for a hover. 0 = off.
    "scenery_still_s": 0.8,
    "scenery_still_min": 4,
    "scenery_still_px": 20.0,
    "scenery_still_frac": 0.8,
    "scenery_still_size_ratio": 1.25,
    # Coasting (24 Nov 2026, fly_164743): the filter keeps the picture speed it
    # had when the plane was close and crossing fast; flying away, the plane
    # all but stops in the picture and the guess ran ~800 px/s off it. While
    # coasting the predicted speed decays with this time constant (s; 0 = off),
    # and the search window also covers the last real fix.
    "coast_damp_s": 0.25,
    "coast_window_last_fix": True,
    # A colour fix more than this x wider than the expected width, on a plane
    # already width_jump_min_px or wider, is not the plane (fly_164743: 305 -> 470 px in one frame,
    # offset up-left - the wing paired with something beside it). 0 = off.
    "max_width_jump": 1.4,
    # Look again where it was lost (24 Nov 2026, fly_170837 / fly_171304): after
    # a track is dropped (too long coasting, not a hover / scenery drop), for
    # relocal_s also run the detector at FULL size in a square around the last
    # fix (relocal_widths x its width, relocal_min_px..relocal_max_px across,
    # growing relocal_grow_px a second) with the tracking colours, and start
    # the track again after relocal_acquire_frames steady detections there.
    # The whole-picture search runs at search_scale (a quarter), where a
    # 60-120 px plane's thin wings vanish - in both runs the detector found the
    # plane in every frame in a full-size window, the quarter-size search
    # didn't. 0 = off.
    "relocal_s": 0.6,
    "relocal_widths": 1.5,
    "relocal_min_px": 200,
    "relocal_max_px": 480,
    "relocal_grow_px": 150.0,
    "relocal_acquire_frames": 2,
    # Perspective box (24 Nov 2026): flying at a steady speed, 1/width and the
    # position in plane-widths, (x - cx) / w and (y - cy) / w, all change
    # linearly with time (the 23 Nov offline test: 1/w predicted the width
    # 0.5 s ahead to 12% against 42%). At the loss these are fitted to the
    # fixes of the last relocal_fit_s that measured a width (at least
    # relocal_fit_min of them); the look-again box is then centred on the
    # predicted position and is relocal_widths x the predicted width, plus a
    # margin of relocal_drift_widths predicted widths per second since the last
    # fix, at least relocal_min_px across - a receding plane's box shrinks and
    # follows its slowing drift. The predicted width stays within
    # relocal_w_clamp of the last one. Too few widths: the plain box above.
    # OFF by default: exact on a steadily flying synthetic plane, but on the
    # 24 Nov flights (climbing and turning after a low launch) the centred box
    # pointed at the balloon's stand - fly_171304 picked up the stand for
    # 0.6 s, fly_170837 23 stand fixes instead of 15. Sizing only
    # (relocal_perspective_centre False) matched the plain box.
    "relocal_perspective": False,
    "relocal_perspective_centre": True,     # False: the fit sizes the box, the last fix centres it
    "relocal_fit_s": 0.5,
    "relocal_fit_min": 3,
    "relocal_drift_widths": 3.0,
    "relocal_w_clamp": (0.3, 2.0),
    "width_jump_min_px": 60,
    # Search the whole picture at this scale while searching (0 = process_scale):
    # 0.25 is ~4x less colour work; a thrown plane enters big and close.
    "search_scale": 0.0,
    # While following a plane narrower than this many px, look at the window
    # at full size instead of process_scale (0 = off): a far plane's wings
    # are only a few px wide, and halving the picture blurs them away. The
    # window is small then, so it costs ~0.1-0.3 ms on the Pi (TUNING_LOG 3.12).
    "full_size_below": 0.0,
    # Banked wing pairs (off by default; 16 Nov 2026 flights). In a bank the
    # wings no longer look like a pair to the colour file's rules: first only
    # the upturned wingtips show (short blobs far apart: separation 6-12x
    # their length, rule max ~1.6-2.5), then the wings pass 75 deg and
    # vertical. With bank_pairs on, while following the plane, if no ordinary
    # pair fits, pairs up to bank_sep_ratio_hi, bank_max_roll (> 90 = past
    # vertical) and bank_max_area_ratio (each blob at least bank_min_area
    # full-size px: not a scrap of colour on the body) are looked at in the
    # search window (a pair too far apart for the rules must be two short
    # tips, each at most bank_tip_frac x the separation: not a whole wing
    # paired with a scrap of scenery), but one is used only if all of these hold:
    #   - its midpoint is inside the usual gate around the prediction and
    #     at most bank_max_jump_widths x the expected width from it (the gate
    #     grows while coasting),
    #   - its span (separation + blob length) is bank_width_lo..hi x the
    #     width colour last measured,
    #   - its roll is within bank_roll_jump + bank_roll_rate (deg/s) x the
    #     time since the last wing pair of that pair's roll (fly_182024 rolled
    #     ~180 deg/s); while roll is unknown, no steeper than
    #     bank_unknown_roll (a whole wing paired with scenery far above it
    #     looks steep: walk01),
    #   - the plane checker accepts it (when --verify is on).
    # A banked pair measures position and roll, not width (its box is not
    # the plane's width); with bank_pairs on, an ordinary pair steeper than
    # bank_width_roll doesn't measure width either (its box shrinks with the
    # bank, which made range-from-width jump). bank_rescue: the colour rescue
    # also takes banked pairs (same tests, checker required).
    "bank_pairs": False,
    "bank_sep_ratio_hi": 12.0,
    "bank_max_roll": 120.0,
    "bank_max_area_ratio": 12.0,
    "bank_min_area": 10.0,
    "bank_tip_frac": 0.6,
    "bank_width_lo": 0.4,
    "bank_width_hi": 2.5,
    "bank_roll_jump": 10.0,
    "bank_roll_rate": 300.0,
    "bank_unknown_roll": 45.0,
    "bank_max_jump_widths": 1.5,
    "bank_width_roll": 45.0,
    "bank_rescue": False,
    # Width hold (off by default): on frames where width isn't measured (motion,
    # nothing, a banked pair), keep the width where it was instead of letting
    # it run on at its last rate. Without it a plane shrinking in a turn kept
    # shrinking while coasting (fly_182024: 120 -> 16 px in 15 frames).
    "width_hold": False,
    # Relaxed colours while following (off by default): inside the tracking
    # window and the colour-rescue square, use these colour limits (per wing
    # section, merged over the colour file's own) instead of the strict ones
    # used to search the whole picture. A plane in shade keeps its colours but
    # loses brightness (fly_123541, 17 Nov 2026: cyan last found at frame 192,
    # still strongly coloured but brightness ~90-120 vs the 160 needed), while
    # the strict limits keep scenery such as tinted glass from starting a
    # track. The values belong in the colour file (tracker.track_colours).
    # live_track.py / fly.py --relax-tracking.
    "relax_tracking": False,
    "track_colours": {},
    # Plane checker on motion blobs (off by default, needs verify_weights):
    # a motion candidate is only used if the checker says it looks like the
    # plane (a crop at the plane's expected width). Motion otherwise follows
    # people, walls and floor glare once colour is gone; the checker only
    # looked at colour pairs. --verify-motion.
    "verify_motion": False,
    # Colour hint on motion blobs (0 = off): a motion candidate is only used if
    # its box (at least the plane's expected size) holds at least this many
    # pixels of the plane's colours (either wing; the relaxed tracking colours
    # with relax_tracking). Empty floor, walls and legs have none; a far or
    # shaded plane usually still shows a few. --motion-colour N.
    "motion_colour_px": 0,
    # Silhouette on the balloon (off by default; --silhouette). Over the target
    # balloon the plane loses its colours: lit, the whole balloon passes the
    # cyan wing range and the backlit plane is black; white, it is a dark grey
    # shape (25 Nov 2026: the track was lost at the balloon in every close pass,
    # then coasted or jumped to the stand, fly_201528 / fly_202216 / fly_203555).
    # With a backdrop (set_backdrop(): the balloon found around the target and
    # its empty picture, learned at the release), a dark shape on the balloon
    # that wasn't there when it was empty is a candidate after colour, banked
    # pairs and learned, before motion: position only, and only while the
    # prediction is within silhouette_near balloon radii of its centre.
    "silhouette": False,
    "silhouette_pos_px": 6.0,       # measurement noise (px)
    "silhouette_near": 1.6,         # prediction within this many balloon radii
    "silhouette_max_len": 3.0,      # blob no longer than this x the expected width (or 80 px)
    "silhouette_max_width": 1.5,    # only for a plane no wider than this many balloon radii (at the
                                    # balloon it is ~0.5-0.8; near the camera it only looks in front)
    "silhouette_lit_colour": 1.1,   # lit balloon + a silhouette: ignore colour pairs within this many radii
    "silhouette_cfg": {},           # vision/backdrop.py settings to override
    # ...and right after a lost track (it coasted out near the balloon): a silhouette near where
    # the plane should be by now restarts the track (fly_203555: the plane was plain to see on the
    # balloon for 0.4 s after the tracker gave up).
    "silhouette_jump": 1.2,         # while tracking: a silhouette within this many balloon radii of
                                    # the prediction is taken even outside the gate
    "silhouette_reacquire_s": 0.8,  # this long after the loss
    "silhouette_reacquire_near": 3.5,   # the last fix within this many balloon radii of its centre
    "silhouette_reacquire_px": 120.0,   # within this of the predicted position...
    "silhouette_reacquire_grow": 250.0, # ...plus this per second since the last fix
    "silhouette_reacquire_frames": 2,   # in this many frames in a row (each near the one before)
}

SEARCHING, TRACKING, COASTING = "searching", "tracking", "coasting"


def tracker_config(cfg):
    """Tracker settings: defaults overridden by cfg['tracker'] (if present)."""
    t = copy.deepcopy(TRACKER_DEFAULTS)
    t.update((cfg or {}).get("tracker", {}))
    return t


@dataclass
class TrackState:
    """What the tracker reports each frame."""
    status: str             # searching / tracking / coasting
    x: float = None
    y: float = None
    vx: float = None
    vy: float = None
    width: float = None
    roll: float = None      # None unless the wing pair has been seen
    roll_rate: float = None
    pos_std: float = None   # 1-std position uncertainty (px)
    cue: str = None         # what updated it this frame: colour / motion / none
    misses: int = 0         # frames in a row with no accepted measurement
    note: str = None        # something to log about this frame (e.g. the hover rule dropped the track)


class KalmanCV:
    """Constant-velocity Kalman filter over independent (value, rate) pairs."""

    def __init__(self, n_pairs):
        self.n = 2 * n_pairs
        self.x = np.zeros(self.n)
        self.P = np.eye(self.n)

    def predict(self, dt, accels):
        F = np.eye(self.n)
        Q = np.zeros((self.n, self.n))
        for i, a in enumerate(accels):
            j = 2 * i
            F[j, j + 1] = dt
            # Random acceleration with std `a`: how much value and rate can drift in dt.
            Q[j:j + 2, j:j + 2] = a * a * np.array([[dt ** 4 / 4, dt ** 3 / 2],
                                                     [dt ** 3 / 2, dt ** 2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def innovation(self, rows, z, r):
        """Residual y and its covariance S for measuring the values at `rows`."""
        H = np.zeros((len(rows), self.n))
        for k, i in enumerate(rows):
            H[k, 2 * i] = 1.0
        R = np.diag(np.square(r))
        return H, z - H @ self.x, H @ self.P @ H.T + R

    def update(self, rows, z, r):
        H, y, S = self.innovation(rows, np.asarray(z, float), r)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(self.n) - K @ H) @ self.P


class Tracker:
    """Feed it frames in order; it calls the detector itself."""

    X, Y, W, R = 0, 1, 2, 3     # value indices in the filter (rates are the odd entries)

    def __init__(self, detector, config=None, learned=None):
        """learned: optional object with detect(frame, roi) -> [Detection]; built
        from tracker setting "learned_weights" if that is set (default: off)."""
        self.det = detector
        self.p = tracker_config(config if config is not None else detector.cfg)
        if learned is None and self.p["learned_weights"]:
            from vision.learned import LearnedDetector
            learned = LearnedDetector(self.p["learned_weights"], self.p["learned_conf"],
                                      self.p["learned_imgsz"])
        self.learned = learned
        self.verifier = None            # plane checker (verify_weights)
        if self.p["verify_weights"]:    # loaded now: loading it mid-flight stalled one frame ~80 ms
            from vision.verifier import PlaneVerifier
            self.verifier = PlaneVerifier(self.p["verify_weights"], self.p["verify_imgsz"])
        self.learned_calls = 0  # how often the learned detector actually ran (whole run)
        self.async_learned = None
        self.learned_ages = []  # how late each background answer arrived (s)
        if learned is not None and self.p["learned_async"]:
            from vision.learned import AsyncLearned
            self.async_learned = AsyncLearned(learned, self.p["learned_sim_lag"])
        self.backdrop = None            # the target balloon, for the silhouette cue (set_backdrop)
        self.sil_lost = None            # last fix of a track that coasted out (silhouette re-acquire)
        self.sil_recent = []
        self.reset()

    def set_backdrop(self, frame, target_px, confirm=(), need=False):
        """Silhouette cue: find the balloon around target_px in frame (taken with the plane
        off it, e.g. the median of the frames before the release) and keep its empty picture.
        confirm: other frames it must also be found in (see Backdrop.learn). need: learn it even
        with the cue off (fly.py --aim-balloon follows the balloon with it; no silhouettes used).
        Returns the Backdrop, or None (no balloon found there: the cue stays off)."""
        self.backdrop = None
        if not (self.p.get("silhouette") or need) or frame is None or target_px is None:
            return None
        from vision.backdrop import Backdrop
        self.backdrop = Backdrop.learn(frame, target_px, self.p.get("silhouette_cfg"), confirm)
        return self.backdrop

    def reset(self):
        if not hasattr(self, "static_cells"):
            self.static_cells, self.static_set = {}, set()     # scenery mask (kept across resets)
            self.static_w = {}                                  # cell -> typical width of what's there
            self.t_first = None                                 # first search frame (scenery mask)
            self.scenery = {}           # scenery guard: cell -> sweeps that saw a pair there
            self.scan_i = 0             # next scenery tile (sweep = scan_i // tiles per sweep)
            self.locked_once = False    # a track has started (scenery scans stop, the guard starts)
            self.hover_cells = set()    # spots where a track hovered (planes never hover): scenery
            self.hover_events = []      # (t, x, y, seconds) each time the hover rule dropped a track
        self.kf = None
        self.status = SEARCHING
        self.misses = 0
        self.roll_seen = False
        self.roll_meas = None   # (t, roll) of the last wing pair (bank_pairs)
        self.recent = []        # recent colour detections while searching
        self.pos_hist = []      # (t, x, y) filter position after recent frames (async)
        self.last_t = None
        self.track_frames = 0   # tracking frames since reset (for learned_every)
        self.since_sure = 0     # frames since colour / learned last updated the track (motion_leash)
        self.last = {"window": None, "result": None, "motion": [], "used": None}
        self.lost = None        # (t, x, y, vx, vy, width) of the last fix before a drop
        self.fix = None         # the same, after every accepted measurement
        self.sure_fix = None    # the same, after colour or learned only (motion may be the shadow)
        self.sure_w = None      # plane width colour or the learned detector last measured
        self.re_recent = []     # recent learned boxes while re-finding
        self.veto_count = 0     # frames in a row the learned detector disagreed (learned_veto_frames)
        self.learned_looked = False   # did the learned detector answer about this frame
        self.width_measured = False   # did this frame's update measure the width (width_hold)
        self.hover_hist = []    # (t, x, y, w or None) of each measured update of this track (hover)
        self.note = None        # what happened this frame worth logging (e.g. the hover rule)

    # ---- noise for each cue ----

    def _colour_noise(self, d):
        p = self.p
        pos = p["colour_pos_px"] + p["colour_pos_per_width"] * d.w
        return pos, p["colour_width_px"]

    def _measurement(self, d):
        """(rows, z, std) for a candidate detection."""
        if d.source in ("colour", "wings", "bank"):
            pos, wid = self._colour_noise(d)
            rows, z, r = [self.X, self.Y, self.W], [d.cx, d.cy, d.w], [pos, pos, wid]
            if d.source == "bank" or (d.source == "wings" and self.p["bank_pairs"]
                                      and abs(d.angle) > self.p["bank_width_roll"]):
                # Banked: the box isn't the plane's width (bank_pairs).
                pos = self.p["colour_pos_px"] + self.p["colour_pos_per_width"] * self.kf.x[4]
                rows, z, r = [self.X, self.Y], [d.cx, d.cy], [pos, pos]
            if d.source in ("wings", "bank"):   # a pair also measures roll (stored in .angle)
                rows.append(self.R)
                z.append(d.angle)
                r.append(self.p["roll_deg"])
            return rows, z, r
        p = self.p
        if d.source == "learned":       # learned box: position only
            return [self.X, self.Y], [d.cx, d.cy], [p["learned_pos_px"], p["learned_pos_px"]]
        if d.source == "silhouette":    # dark shape on the balloon: position only
            return [self.X, self.Y], [d.cx, d.cy], [p["silhouette_pos_px"], p["silhouette_pos_px"]]
        # Motion: position only. Its blob is the whole plane (sometimes plus
        # shadow), not the same "width" colour measures.
        return [self.X, self.Y], [d.cx, d.cy], [p["motion_pos_px"], p["motion_pos_px"]]

    # ---- main step ----

    def window(self):
        """Search window (x0, y0, x1, y1) around the prediction, or None = whole frame."""
        if self.kf is None:
            return None
        P, s = self.kf.P, self.kf.x
        half = (self.p["window_sigmas"] * math.sqrt(max(P[0, 0], P[2, 2]))
                + 0.75 * max(s[4], 10) + 10)
        half = max(half, self.p["min_window"] / 2)
        x0, y0, x1, y1 = s[0] - half, s[2] - half, s[0] + half, s[2] + half
        if self.misses > 0 and self.p.get("coast_window_last_fix") and self.fix is not None:
            fx, fy, fw = self.fix[1], self.fix[2], self.fix[5]
            h2 = max(0.75 * max(fw, 10) + 10, self.p["min_window"] / 2)
            x0, y0 = min(x0, fx - h2), min(y0, fy - h2)
            x1, y1 = max(x1, fx + h2), max(y1, fy + h2)
        return (x0, y0, x1, y1)

    def step(self, frame, t):
        """Process one frame taken at time t (seconds). Returns a TrackState."""
        dt = 1 / 30 if self.last_t is None else max(t - self.last_t, 1e-3)
        self.last_t = t
        self.centre = (frame.shape[1] / 2.0, frame.shape[0] / 2.0)
        # What this frame's decision was based on, for drawing/debugging:
        # search window, detector result, plane-like motion blobs, the one used.
        self.last = {"window": None, "result": None, "motion": [], "used": None}

        if self.backdrop is not None and self.p.get("silhouette"):
            self.backdrop.observe(frame, t)     # every frame: tells a still shape from the plane
        if self.status == SEARCHING:
            res = self.det.detect(frame, find_target=False, scale=self.p["search_scale"] or None)
            self._local_ids = set()
            local = self._relocal(frame, t)
            if local:
                self._local_ids = {id(d) for d in local}
                res.plane_colour = local + list(res.plane_colour)
            self._filter_colour(res, frame, t, searching=True)
            self._skip_hover_spots(res)
            self.last["result"] = res
            self._scenery_scan(frame, t)
            self._try_acquire(res)
            if self.kf is None and self._silhouette_reacquire(frame, t):
                self.locked_once = True
                return self._report("silhouette")
            if self.kf is not None:
                self.locked_once = True
            if self.kf is None and self.lost is not None and self._try_reacquire(frame, t):
                return self._report("learned")
            return self._report("colour" if self.kf else "none")

        p = self.p
        w_before = self.kf.x[4]
        self._predict(dt)
        win = self.window()
        small = 0 < self.kf.x[4] < p["full_size_below"]
        res = self.det.detect(frame, roi=win, find_target=False, scale=1.0 if small else None,
                              colours=self._track_colours())
        self._filter_colour(res, frame, t)
        self.track_frames += 1
        self.last.update(window=win, result=res)
        learned = self._async_boxes(t) if self.async_learned is not None else []
        best, cue = self._choose_update(res.plane_colour, learned, res.plane_motion, frame, win, res)
        if p["width_hold"] and not self.width_measured:
            self.kf.x[4], self.kf.x[5] = max(w_before, p["min_width"]), 0.0
        if self.async_learned is not None and (best is None or best[0][0] > 0):
            # Colour didn't fit: ask the background detector about this frame.
            if self.async_learned.submit(frame, win, t):
                self.learned_calls += 1

        width = self.sure_w if self.sure_w is not None else self.kf.x[4]
        vetoed = (0 < p["learned_veto_frames"] <= self.veto_count
                  and width >= p["learned_veto_min_width"])
        hover = self._hovering(t) if p["hover"] else None
        why = "hovering"
        if hover is None and p.get("scenery_still_s", 0) > 0:
            hover, why = self._still_on_scenery(t), "still on scenery"
        if hover is None:
            hover, why = self._close_and_still(t), f"{self.kf.x[4]:.0f} px wide (close) but still"
        if hover is not None:
            x, y, secs = hover
            k = p["static_cell_px"]
            cx, cy = int(x // k), int(y // k)
            self.hover_cells |= {(cx + a, cy + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}
            self.hover_events.append((t, x, y, secs))
            self.reset()
            self.last_t = t
            self.relocal = None             # scenery, not a lost plane: don't look again there
            self.sil_lost = None
            self.note = f"{why} {secs:.1f} s at ({x:.0f},{y:.0f}): not the plane, track dropped"
            return TrackState(SEARCHING, note=self.note)
        if self.misses > p["max_coast"] or self._pos_std() > p["max_pos_std"] or vetoed:
            fix = self.sure_fix if vetoed else self.fix
            model = self._perspective_fit() if p.get("relocal_perspective") else None
            self.reset()
            self.last_t = t
            if p.get("relocal_s", 0) > 0 and fix is not None:
                self.relocal = (t, fix, model)  # look again there, at full size, for relocal_s from now
            if p["reacquire_s"] > 0 and self.learned is not None:
                self.lost = fix
            if p.get("silhouette") and self.backdrop is not None and not vetoed:
                self.sil_lost, self.sil_recent = fix, []
            return TrackState(SEARCHING)
        return self._report(cue)

    def _skip_hover_spots(self, res):
        """Planes never hover: while searching, colour pairs on a spot where a track
        hovered (and the cells around it) are skipped for the rest of the run."""
        if not self.hover_cells or not res.plane_colour:
            return
        k = self.p["static_cell_px"]
        res.plane_colour = [d for d in res.plane_colour if (int(d.cx // k), int(d.cy // k)) not in self.hover_cells]

    def _filter_colour(self, res, frame, t, searching=False):
        """Scenery mask and plane checker on the colour candidates (both off by default).

        The scenery mask only works while searching: a spot where a colour pair
        has stayed static_mask_s is skipped (with its neighbours) for as long
        as something is still seen there. It never drops a plane already being
        tracked (one flying straight away barely moves in the picture). For the
        first static_mask_s it only learns the scene and locks onto nothing, so
        a poster is masked before it can be locked onto; the plane must be out
        of view then, so it is for throw-in launches (TUNING_LOG 3.11).
        """
        p = self.p
        if p["static_mask_s"] > 0 and searching and self.t_first is None:
            self.t_first = t
        if p["static_mask_s"] > 0 and searching and res.plane_colour:
            k = p["static_cell_px"]
            for d in res.plane_colour:
                cell = (int(d.cx // k), int(d.cy // k))
                first, last = self.static_cells.get(cell, (t, t))
                if t - last > 0.5:
                    first = t                                  # a gap: start counting again
                self.static_cells[cell] = (first, t)
                if d.w:
                    w0 = self.static_w.get(cell)
                    self.static_w[cell] = d.w if w0 is None else 0.8 * w0 + 0.2 * d.w
                if t - first >= p["static_mask_s"]:
                    self.static_set.add(cell)
            if t - self.t_first < p["static_mask_s"]:
                res.plane_colour = []   # the first static_mask_s: only learn the scene, lock onto nothing

            ratio = p.get("static_mask_width_ratio", 0.0)

            def masked(c, w):       # static, and still something there in the last 0.5 s; or a hover spot
                if c in self.hover_cells:
                    return True
                if c not in self.static_set or t - self.static_cells[c][1] > 0.5:
                    return False
                w0 = self.static_w.get(c)       # a much bigger / smaller pair isn't the scenery there
                return not (ratio > 0 and w0 and w and not (w0 / ratio <= w <= w0 * ratio))
            res.plane_colour = [d for d in res.plane_colour
                                if not any(masked((int(d.cx // k) + a, int(d.cy // k) + b), d.w)
                                           for a in (-1, 0, 1) for b in (-1, 0, 1))]
        if res.plane_colour:
            res.plane_colour = [d for d in res.plane_colour if not self._scenery_jump(d)]
        if p["verify_weights"] and res.plane_colour:
            if self.verifier is None:
                from vision.verifier import PlaneVerifier
                self.verifier = PlaneVerifier(p["verify_weights"], p["verify_imgsz"])
            keep = []
            for d in res.plane_colour[:p["verify_max"]]:
                if self.verifier.prob(frame, d.cx, d.cy, d.w) >= p["verify_threshold"]:
                    keep.append(d)
            res.plane_colour = keep

    def _guard_on(self):
        return self.p["static_guard"] and self.p["static_mask_s"] > 0

    def preload_scenery(self, cells):
        """Scenery guard: cells found in the empty scene before the flight
        (vision/scenery.py, <recordings>/scenery.json) count as scenery from the
        first frame, as if seen in static_scan_hits sweeps already. The sweep
        while waiting still runs and can add more."""
        n = int(self.p["static_scan_hits"])
        for c in cells:
            self.scenery[(int(c[0]), int(c[1]))] = list(range(-n, 0))
        return len(cells)

    def _scenery_tiles(self, frame):
        p = self.p
        H, W = frame.shape[:2]
        T = int(p["static_scan_px"])
        step = max(T - 2 * p["static_cell_px"], 1)            # overlap: no pair is cut in two
        xs = sorted({min(x, max(W - T, 0)) for x in range(0, W, step)})
        ys = sorted({min(y, max(H - T, 0)) for y in range(0, H, step)})
        return [(x, y, x + T, y + T) for y in ys for x in xs]

    def _scenery_scan(self, frame, t):
        """Scenery guard: before the first lock, look at static_scan_tiles tiles of
        the picture a frame at full size with the tracking colours and note in
        which sweep a pair turned up in which cell (a thrown plane passes;
        scenery stays)."""
        p = self.p
        if not self._guard_on() or self.locked_once:
            return
        tiles = self._scenery_tiles(frame)
        k = p["static_cell_px"]
        for _ in range(int(p["static_scan_tiles"])):
            sweep, n = divmod(self.scan_i, len(tiles))
            self.scan_i += 1
            res = self.det.detect(frame, roi=tiles[n], find_target=False, learn=False, scale=1.0,
                                  motion=False, colours=self._track_colours())
            for d in res.plane_colour:
                hits = self.scenery.setdefault((int(d.cx // k), int(d.cy // k)), [])
                if not hits or hits[-1] != sweep:
                    hits.append(sweep)

    def _scenery_cell(self, c):
        """Is cell c scenery (a static_mask cell, or seen in static_scan_hits scans)?"""
        return (c in self.static_set or c in self.hover_cells
                or len(self.scenery.get(c, ())) >= self.p["static_scan_hits"])

    def _scenery_or_gap(self, c):
        """For the guard: c is scenery, or lies in a short gap of a row of scenery
        (static_gap_cells): a rope between two spots the scan caught."""
        if self._scenery_cell(c):
            return True
        g = int(self.p["static_gap_cells"])
        if g <= 0:
            return False
        cx, cy = c
        left = next((a for a in range(1, g + 1) if self._scenery_cell((cx - a, cy))), None)
        if left is None:
            return False
        return any(self._scenery_cell((cx + b, cy)) for b in range(1, g + 2 - left))

    def _hovering(self, t):
        """Planes never hover (see hover): (x, y, seconds) when the measured positions of
        this track have stayed put long enough to be scenery, else None."""
        p = self.p
        h = self.hover_hist
        if len(h) < p["hover_min_frames"]:
            return None
        for span, need_width in ((p["hover_s"], True), (p["hover_long_s"], False)):
            pts = [q for q in h if t - q[0] <= span + 1e-6]
            if len(pts) < p["hover_min_frames"] or pts[-1][0] - pts[0][0] < 0.9 * span:
                continue
            if max(b[0] - a[0] for a, b in zip(pts, pts[1:])) > p["hover_max_gap_s"]:
                continue            # not measured all along (coasting in between): no evidence it stayed put
            mx = float(np.median([q[1] for q in pts]))
            my = float(np.median([q[2] for q in pts]))
            near = sum(math.hypot(q[1] - mx, q[2] - my) <= p["hover_px"] for q in pts)
            if near < p["hover_frac"] * len(pts):
                continue
            ws = [q[3] for q in pts if q[3]]
            ratio = max(ws) / min(ws) if len(ws) >= 3 else None
            if need_width:
                if ratio is None or ratio >= p["hover_size_ratio"]:
                    continue        # no width to check, or it changed: wait for hover_long_s
            elif ratio is not None and ratio >= p["hover_long_size_ratio"]:
                continue            # flying along the line of sight: still in the picture, but growing / shrinking
            return mx, my, pts[-1][0] - pts[0][0]
        return None

    def _close_and_still(self, t):
        """(x, y, seconds) if this track is wide (close to the camera) yet stays put, else None."""
        p = self.p
        w = float(self.kf.x[4]) if self.kf is not None else 0.0
        if p.get("close_still_px", 0) <= 0 or w < p["close_still_px"]:
            return None
        pts = [q for q in self.hover_hist if t - q[0] <= p["close_still_s"] + 1e-6]
        if len(pts) < p["close_still_min"] or pts[-1][0] - pts[0][0] < 0.8 * p["close_still_s"]:
            return None
        mx = float(np.median([q[1] for q in pts]))
        my = float(np.median([q[2] for q in pts]))
        if any(math.hypot(q[1] - mx, q[2] - my) > p["close_still_frac"] * w for q in pts):
            return None
        ws = [q[4] for q in pts if len(q) > 4 and q[4]]
        if len(ws) >= 3 and max(ws) / min(ws) >= p["close_still_size_ratio"]:
            return None             # growing / shrinking: flying along the line of sight
        return mx, my, pts[-1][0] - pts[0][0]

    def _still_on_scenery(self, t):
        """(x, y, seconds) when the track's fixes of the last scenery_still_s (gaps allowed)
        sit still, at the same size, on a spot known as scenery; else None."""
        p = self.p
        pts = [q for q in self.hover_hist if t - q[0] <= p["scenery_still_s"] + 1e-6]
        if len(pts) < p["scenery_still_min"] or pts[-1][0] - pts[0][0] < 0.75 * p["scenery_still_s"]:
            return None
        mx = float(np.median([q[1] for q in pts]))
        my = float(np.median([q[2] for q in pts]))
        if sum(math.hypot(q[1] - mx, q[2] - my) <= p["scenery_still_px"] for q in pts) \
                < p["scenery_still_frac"] * len(pts):
            return None
        k = p["static_cell_px"]
        cx, cy = int(mx // k), int(my // k)
        if not any(self._scenery_cell((cx + a, cy + b)) for a in (-1, 0, 1) for b in (-1, 0, 1)):
            return None
        ws = [q[3] for q in pts if q[3]]
        if len(ws) >= 4:
            h = len(ws) // 2
            a, b = float(np.median(ws[:h])), float(np.median(ws[h:]))
            if max(a, b) / max(min(a, b), 1e-6) >= p["scenery_still_size_ratio"]:
                return None             # shrinking / growing: flying along the line of sight
        return mx, my, pts[-1][0] - pts[0][0]

    def _scenery_jump(self, d):
        """Scenery guard: would taking candidate d (Detection: cx, cy) be a jump onto
        scenery? Only while a track is running (following or coasting): d sits
        in or next to a scenery cell and is further than
        max(static_guard_widths x width, static_guard_px) from the prediction.
        Not while searching, even after a lost track: the real plane often
        flies in front of scenery (fly_164605 was re-found in front of a pillar
        marked as scenery), and the whole-picture search, at search_scale with
        the strict colours, doesn't see the faint pairs the guard is for."""
        p = self.p
        if not (self._guard_on() or self.hover_cells) or not self.locked_once or self.kf is None:
            return False
        k = p["static_cell_px"]
        cx, cy = int(d.cx // k), int(d.cy // k)
        if not any(self._scenery_or_gap((cx + a, cy + b)) for a in (-1, 0, 1) for b in (-1, 0, 1)):
            return False
        w = self.sure_w if self.sure_w is not None else self.kf.x[4]
        near = max(min(p["static_guard_widths"] * w, p.get("static_guard_max_px", 1e9)), p["static_guard_px"])
        return math.hypot(d.cx - self.kf.x[0], d.cy - self.kf.x[2]) > near

    def _predict(self, dt):
        p = self.p
        if self.misses > 0 and p.get("coast_damp_s", 0) > 0:
            k = math.exp(-dt / p["coast_damp_s"])      # coasting: let the picture speed die away
            self.kf.x[1] *= k
            self.kf.x[3] *= k
        self.kf.predict(dt, [p["accel_px"], p["accel_px"], p["accel_width"], p["accel_roll"]])
        if self.kf.x[4] < p["min_width"]:          # width can't shrink below a few px
            self.kf.x[4], self.kf.x[5] = p["min_width"], 0.0

    def _choose_update(self, colour, learned, raw_motion, frame, win, res=None):
        """Pick the best-fitting candidate (colour, then banked pairs if on, then
        learned, then motion) and update the filter with it. Returns (best, cue).
        frame/win: for running the learned detector in-line (when not async).
        res: the detector's result (its wing blobs, for bank_pairs)."""
        p = self.p
        size_limit = max(p["motion_size_factor"] * self.kf.x[4], p["motion_size_floor"])
        motion = [d for d in raw_motion
                  if max(d.w, d.h) <= size_limit and d.h <= p["motion_max_tall"] * d.w
                  and not self._scenery_jump(d)]
        if 0 < p["motion_leash"] <= self.since_sure:
            motion = []         # colour hasn't seen it for too long: don't let motion wander
        if motion and (p["motion_colour_px"] > 0 or (p["verify_motion"] and self.verifier is not None)):
            # Only blobs inside the gate, nearest first: the blobs come sorted
            # by area, so checking the first verify_max would look at the
            # biggest (legs, arms) and never at a small, far plane.
            near = sorted(((self._gate_d2(d), d) for d in motion), key=lambda g: g[0])
            near = [(g, d) for g, d in near if g < p["gate"]]
            motion = [d for _, d in near]
        if motion and p["motion_colour_px"] > 0:
            motion = [d for d in motion[:p["verify_max"]]
                      if self._colour_pixels(frame, d) >= p["motion_colour_px"]]
        if motion and p["verify_motion"] and self.verifier is not None:
            w = max(self.kf.x[4], p["min_width"])
            motion = [d for d in motion[:p["verify_max"]]
                      if self.verifier.prob(frame, d.cx, d.cy, max(d.w, w)) >= p["verify_threshold"]]
        learned = list(learned)
        self.last.update(motion=motion, learned=learned)
        looked = self.learned_looked        # an async answer arrived this frame
        self.learned_looked = False
        best = None
        self.width_measured = False
        sil = self._silhouette_candidates(frame)
        self.last["silhouette"] = sil
        bd = self.backdrop
        if sil and bd is not None and bd.kind == "lit":
            # A lit balloon passes the cyan wing range itself, so a colour pair on it is likely the
            # balloon (fly_175437: a "pair" at its base held the track while the plane, a dark
            # shape, crossed its middle): there, the silhouette wins.
            colour = [d for d in colour if not bd.contains(d.cx, d.cy, p["silhouette_lit_colour"])]
        for cue_rank, cands in enumerate((colour, None, learned, sil, motion)):
            if cands is None:       # banked pairs: only if on and no ordinary pair fitted
                if not p["bank_pairs"] or res is None:
                    continue
                cands = self._bank_candidates(res, frame)
            if (cue_rank == 2 and self.learned is not None
                    and self.async_learned is None
                    and (self.track_frames - 1) % max(1, int(p["learned_every"])) == 0):
                # No colour fit: only now is the (slow) learned detector worth running.
                cands.extend(self.learned.detect(frame, win))
                self.learned_calls += 1
                looked = True
            for d in cands:
                if cue_rank == 0 and self._width_jump(d):
                    continue
                d2 = self._gate_d2(d)
                if d2 >= p["gate"] and cue_rank <= 1 and self._near_last_fix(d):   # colour only (motion leaves a ghost there)
                    d2 = p["gate"] * 0.99           # coasting: the plane is where it was last seen
                if d2 >= p["gate"] and cue_rank == 3 and self._silhouette_jump_ok(d):
                    d2 = p["gate"] * 0.99           # on the balloon: a dark shape there is the plane
                if d2 < p["gate"] and (best is None or (cue_rank, d2) < best[0]):
                    best = ((cue_rank, d2), d)
            if best:
                break       # colour fits: don't consider motion

        if best:
            d = best[1]
            self.last["used"] = d
            rows, z, r = self._measurement(d)
            if self.R in rows and not self.roll_seen:
                self.kf.x[2 * self.R] = d.angle         # first roll reading: start from it
                self.roll_seen = True
            if self.R in rows:
                self.roll_meas = (self.last_t, d.angle)
            self.kf.update(rows, z, r)
            self.width_measured = self.W in rows
            self.hover_hist = self.hover_hist[-60:] + [
                (self.last_t, float(d.cx), float(d.cy), float(d.w) if self.W in rows else None,
                 float(d.w) if d.w else None)]      # (last: the size seen, measured or not)
            self.misses = 0
            self.status = TRACKING
            s = self.kf.x
            self.fix = (self.last_t, s[0], s[2], s[1], s[3], s[4])
            cue = ("colour" if d.source in ("colour", "wings", "bank")
                   else "learned" if d.source == "learned"
                   else "silhouette" if d.source == "silhouette" else "motion")
            self.since_sure = self.since_sure + 1 if cue == "motion" else 0
            if cue == "silhouette":
                pass                # a sure position (resets the motion leash), but no width
            elif cue != "motion":
                self.veto_count = 0
                self.sure_fix = self.fix
                if self.W in rows or d.source == "learned":     # (not a banked pair's box)
                    self.sure_w = d.w
            elif looked:
                self.veto_count += 1
        else:
            rows = ()
            self.misses += 1
            self.since_sure += 1
            self.status = COASTING
            cue = "none"
            if looked:
                self.veto_count += 1
        if self.R not in rows:          # no roll reading this frame
            self.kf.x[7] *= p["roll_rate_decay"]
        self.kf.x[6] = max(-p["max_roll"], min(p["max_roll"], self.kf.x[6]))
        if cue != "colour" and p["colour_rescue"] and self.verifier is not None:
            d = self._rescue(frame)
            if d is not None:
                best, cue = ((0, 0.0), d), "colour"     # (position only: width not measured)
        return best, cue

    def _bank_ok(self, pose, we):
        """A banked pair (WingPose) passes the size and roll tests (bank_pairs)?"""
        p = self.p
        span = pose.sep + (pose.left.length + pose.right.length) / 2
        if not p["bank_width_lo"] * we <= span <= p["bank_width_hi"] * we:
            return False
        mean_len = (pose.left.length + pose.right.length) / 2
        if (pose.sep > self.det.cfg["wings"]["sep_ratio_hi"] * mean_len
                and max(pose.left.length, pose.right.length) > p["bank_tip_frac"] * pose.sep):
            return False    # too far apart for wings, but one blob is a whole wing: not two tips
        roll_known = self.roll_seen and math.sqrt(self.kf.P[6, 6]) <= p["roll_max_std"]
        if roll_known and self.roll_meas is not None:
            # No faster than a plane can roll since the last pair: a chain of
            # wrong pairs otherwise "rolls" 15-30 deg a frame (fly_163211).
            t0, r0 = self.roll_meas
            dt = max(0.0, (self.last_t or t0) - t0)
            return abs(pose.roll - r0) <= p["bank_roll_jump"] + p["bank_roll_rate"] * dt
        return abs(pose.roll) <= p["bank_unknown_roll"]

    def _bank_pairs(self, res, we):
        """Pairs among the result's wing blobs (ordinary ones too: an ordinary
        pair steeper than ~60 deg has a narrow box, too small for the checker's
        crop and the rescue's width test) that pass _bank_ok, as Detections with
        source "bank" (w = span, angle = roll)."""
        p = self.p
        rules = dict(self.det.cfg["wings"])
        rules.update(sep_ratio_hi=max(rules["sep_ratio_hi"], p["bank_sep_ratio_hi"]),
                     max_roll_deg=max(rules["max_roll_deg"], p["bank_max_roll"]),
                     max_area_ratio=max(rules["max_area_ratio"], p["bank_max_area_ratio"]))
        lefts = [d for d in res.wing_left if d.area >= p["bank_min_area"]]
        rights = [d for d in res.wing_right if d.area >= p["bank_min_area"]]
        out = []
        for q in pair_wings(lefts, rights, rules):
            if not self._bank_ok(q, we):
                continue
            span = q.sep + (q.left.length + q.right.length) / 2
            out.append(Detection(q.cx, q.cy, span, span, q.left.area + q.right.area,
                                 (q.left.fill + q.right.fill) / 2, "bank", q.roll, q.sep))
        return out

    def _expected_width(self):
        return self.sure_w if self.sure_w is not None else self.kf.x[4]

    def _bank_candidates(self, res, frame):
        """Banked pairs inside the gate, best first (near the prediction and
        with a span near the expected width: a wingtip can also pair with a
        scrap of colour on the body), checked by the plane checker (at most
        verify_max) when it is on."""
        p = self.p
        we = self._expected_width()
        gated = []
        for d in self._bank_pairs(res, we):
            rows, z, r = self._measurement(d)
            _, y, S = self.kf.innovation(rows[:2], np.array(z[:2]), r[:2])
            d2 = float(y @ np.linalg.solve(S, y))
            near = math.hypot(d.cx - self.kf.x[0], d.cy - self.kf.x[2]) <= p["bank_max_jump_widths"] * we
            if d2 < p["gate"] and near and not self._scenery_jump(d):
                gated.append((d2 / p["gate"] + abs(math.log(d.w / max(we, 1e-6))), d))
        gated = [d for _, d in sorted(gated, key=lambda g: g[0])]
        if self.verifier is not None:
            gated = [d for d in gated[:p["verify_max"]]
                     if self.verifier.prob(frame, d.cx, d.cy, d.w) >= p["verify_threshold"]]
        return gated

    def _width_jump(self, d):
        """A colour pair whose width is far off the expected width (max_width_jump)."""
        r = self.p.get("max_width_jump", 0)
        if r <= 0 or not d.w or d.source not in ("colour", "wings"):
            return False
        we = self.sure_w if self.sure_w is not None else self.kf.x[4]
        # only a sudden GROWTH on a big (close) plane: small and shrinking widths are naturally jumpy
        return we >= self.p.get("width_jump_min_px", 60) and d.w > we * r

    def _near_last_fix(self, d):
        """Coasting: d is within the plane's size of where it was last really seen."""
        if self.misses <= 0 or not self.p.get("coast_window_last_fix") or self.fix is None:
            return False
        fx, fy, fw = self.fix[1], self.fix[2], self.fix[5]
        return math.hypot(d.cx - fx, d.cy - fy) <= max(0.5 * max(fw, 10), 20.0)

    def _silhouette_candidates(self, frame):
        """Silhouette cue: dark shapes on the balloon that weren't there when it was empty,
        nearest the prediction first, while the prediction is near the balloon (else [])."""
        p, bd = self.p, self.backdrop
        if not p.get("silhouette") or bd is None or self.kf is None:
            return []
        if not bd.contains(self.kf.x[0], self.kf.x[2], p["silhouette_near"]):
            return []
        we = max(self._expected_width(), self.p["min_width"])
        if we > p["silhouette_max_width"] * bd.r:
            return []       # a plane this big is near the camera, only in front of the balloon in the
                            # picture (fly_205850 just after the launch), not at it
        max_len = max(p["silhouette_max_len"] * we, 80.0)
        dets = [d for d in bd.silhouettes(frame, self.last_t) if d.length <= max_len]
        return sorted(dets, key=lambda d: math.hypot(d.cx - self.kf.x[0], d.cy - self.kf.x[2]))

    def _silhouette_jump_ok(self, d):
        """A silhouette outside the gate may still be taken if it is within silhouette_jump balloon
        radii of the prediction (coasting over the balloon, the prediction drifts: fly_201528)."""
        bd = self.backdrop
        return bd is not None and math.hypot(d.cx - self.kf.x[0], d.cy - self.kf.x[2]) \
            <= self.p["silhouette_jump"] * bd.r

    def _silhouette_reacquire(self, frame, t):
        """Right after a track coasted out near the balloon: restart it on a silhouette near
        where the plane should be by now, seen in silhouette_reacquire_frames frames in a row."""
        p, bd, lost = self.p, self.backdrop, self.sil_lost
        if not p.get("silhouette") or bd is None or lost is None:
            return False
        lt, x, y, vx, vy, w = lost
        age = t - lt
        if age > p["silhouette_reacquire_s"] or w > p["silhouette_max_width"] * bd.r:
            self.sil_lost, self.sil_recent = None, []
            return False
        if not bd.contains(x, y, p["silhouette_reacquire_near"]):
            self.sil_lost, self.sil_recent = None, []     # it wasn't lost at the balloon
            return False
        px, py = x + vx * age, y + vy * age
        reach = max(p["silhouette_reacquire_px"] + p["silhouette_reacquire_grow"] * age, 1.2 * bd.r)
        max_len = max(p["silhouette_max_len"] * max(w, p["min_width"]), 80.0)
        cands = [d for d in bd.silhouettes(frame, t)
                 if d.length <= max_len and math.hypot(d.cx - px, d.cy - py) <= reach]
        self.last["silhouette"] = cands
        if not cands:
            self.sil_recent = []
            return False
        d = min(cands, key=lambda c: math.hypot(c.cx - px, c.cy - py))
        if self.sil_recent and math.hypot(d.cx - self.sil_recent[-1].cx,
                                          d.cy - self.sil_recent[-1].cy) > p["acquire_max_jump_px"]:
            self.sil_recent = []
        self.sil_recent.append(d)
        if len(self.sil_recent) < p["silhouette_reacquire_frames"]:
            return False
        self.kf = KalmanCV(4)
        self.kf.x[[0, 1, 2, 3, 4]] = [d.cx, vx, d.cy, vy, w]
        pos = p["silhouette_pos_px"]
        self.kf.P = np.diag([pos ** 2, 150.0 ** 2, pos ** 2, 150.0 ** 2,
                             (0.3 * w) ** 2, 50.0 ** 2, 90.0 ** 2, 200.0 ** 2])
        self.status, self.misses = TRACKING, 0
        self.fix = (t, d.cx, d.cy, vx, vy, w)
        self.hover_hist = [(t, float(d.cx), float(d.cy), None, None)]
        self.relocal, self.sil_lost, self.sil_recent, self.recent = None, None, [], []
        self.last["used"] = d
        return True

    def _gate_d2(self, d):
        """Mahalanobis distance^2 (x, y only) of a candidate from the prediction."""
        rows, z, r = self._measurement(d)
        _, y, S = self.kf.innovation(rows[:2], np.array(z[:2]), r[:2])
        return float(y @ np.linalg.solve(S, y))

    def _colour_pixels(self, frame, d):
        """Pixels of either wing colour inside a motion candidate's box (full size)."""
        import cv2
        half = max(d.w, d.h, self.kf.x[4], self.p["min_width"]) / 2
        H, W = frame.shape[:2]
        x0, y0 = max(0, int(d.cx - half)), max(0, int(d.cy - half))
        x1, y1 = min(W, int(d.cx + half) + 1), min(H, int(d.cy + half) + 1)
        if x1 <= x0 or y1 <= y0:
            return 0
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        over = self._track_colours() or {}
        n = 0
        for sec in ("wing_left", "wing_right", "plane"):
            if sec in self.det.cfg and self.det.cfg.get("plane_mode") != ("single" if sec != "plane" else "wings"):
                colour = dict(self.det.cfg[sec]["colour"], **over.get(sec, {}))
                n += int(cv2.countNonZero(colour_mask(hsv, colour)))
        return n

    def _track_colours(self):
        """Colour limits for windows around the plane (relax_tracking), else None = the colour file's."""
        return self.p["track_colours"] or None if self.p["relax_tracking"] else None

    def _rescue(self, frame):
        """Colour rescue (see colour_rescue): jump to a checker-approved pair
        near the prediction, or return None."""
        p, s = self.p, self.kf.x
        w = s[4]
        half = min(p["rescue_max_px"], max(p["rescue_min_px"], p["rescue_widths"] * w))
        small = 0 < w < p["full_size_below"]
        res = self.det.detect(frame, roi=(s[0] - half, s[2] - half, s[0] + half, s[2] + half),
                              find_target=False, learn=False, scale=1.0 if small else None, motion=False,
                              colours=self._track_colours())
        cands = [d for d in res.plane_colour if not self._scenery_jump(d)][:p["verify_max"]]
        cands = [d for d in cands
                 if 0.4 * w <= d.w <= 2.5 * w
                 and self.verifier.prob(frame, d.cx, d.cy, d.w) >= p["verify_threshold"]]
        if not cands and p["bank_pairs"] and p["bank_rescue"]:
            cands = [d for d in self._bank_pairs(res, self._expected_width())
                     if not self._scenery_jump(d)
                     and self.verifier.prob(frame, d.cx, d.cy, d.w) >= p["verify_threshold"]][:p["verify_max"]]
        if not cands:
            return None
        d = min(cands, key=lambda d: math.hypot(d.cx - s[0], d.cy - s[2]))
        fx = self.sure_fix
        s[0], s[2] = d.cx, d.cy
        if fx is not None and self.last_t is not None and self.last_t > fx[0]:
            dt = self.last_t - fx[0]
            s[1], s[3] = (d.cx - fx[1]) / dt, (d.cy - fx[2]) / dt
        P = self.kf.P
        P[:4, :] = 0.0
        P[:, :4] = 0.0
        P[0, 0] = P[2, 2] = 25.0                # position: ~5 px
        P[1, 1] = P[3, 3] = 300.0 ** 2          # velocity: unsure (the plane turned)
        self.misses, self.status, self.since_sure = 0, TRACKING, 0
        self.fix = self.sure_fix = (self.last_t, s[0], s[2], s[1], s[3], s[4])
        if d.source != "bank":
            self.sure_w = d.w
        self.last["used"] = d
        return d

    def _async_boxes(self, t):
        """Finished background boxes, brought up to time t (or [] if none / too old)."""
        got = self.async_learned.poll()
        if got is None:
            return []
        dets, tb = got
        age = t - tb
        self.learned_ages.append(age)
        if age > self.p["learned_max_age_s"]:
            return []
        self.learned_looked = True
        # Where did the filter think the plane was at tb? The box corrects that
        # old estimate; carry the same correction to now. (Moving the box by
        # velocity x age instead goes wrong when the velocity has been pulled off
        # by motion blobs in between, e.g. the shadow: 3.10d.)
        then = next((h for h in reversed(self.pos_hist) if abs(h[0] - tb) < 1e-6), None)
        if then is None:
            dx, dy = self.kf.x[2 * self.X + 1] * age, self.kf.x[2 * self.Y + 1] * age
        else:
            dx, dy = self.kf.x[2 * self.X] - then[1], self.kf.x[2 * self.Y] - then[2]
        return [replace(d, cx=d.cx + dx, cy=d.cy + dy) for d in dets]

    def _relocal(self, frame, t):
        """After a lost track: colour candidates found at full size in a square around
        the last fix (relocal_s; see TRACKER_DEFAULTS), nearest first."""
        p = self.p
        lost = getattr(self, "relocal", None)
        if not lost or p.get("relocal_s", 0) <= 0:
            return []
        t_drop, (lt, x, y, _, _, w), model = lost
        if t - t_drop > p["relocal_s"]:
            self.relocal = None
            return []
        age = min(t - lt, 1.0)              # since it was last seen: how far it may have gone
        guess = self._perspective_box(model, t, w) if model else None
        if guess:
            gx, gy, half = guess
            if p.get("relocal_perspective_centre", True):
                x, y = gx, gy
        else:
            side = min(max(p["relocal_widths"] * max(w, 1.0), p["relocal_min_px"]), p["relocal_max_px"])
            half = side / 2 + p["relocal_grow_px"] * max(age, 0.0)
        win = (x - half, y - half, x + half, y + half)
        res = self.det.detect(frame, roi=win, find_target=False, learn=False, scale=1.0, motion=False,
                              colours=self._track_colours())
        self.last["relocal"] = win
        return sorted(res.plane_colour, key=lambda d: math.hypot(d.cx - x, d.cy - y))

    def _perspective_fit(self):
        """At a loss: fit 1/w, (x - cx)/w and (y - cy)/w linearly in time to this track's
        width-measuring fixes of the last relocal_fit_s. A dict, or None (too few)."""
        p = self.p
        h = [q for q in self.hover_hist if q[3]]
        if not h or getattr(self, "centre", None) is None:
            return None
        t_end = h[-1][0]
        h = [q for q in h if t_end - q[0] <= p["relocal_fit_s"]]
        if len(h) < p["relocal_fit_min"] or h[-1][0] - h[0][0] < 0.05:
            return None
        cx, cy = self.centre
        t0 = t_end
        ts = np.array([q[0] - t0 for q in h])
        inv = np.array([1.0 / q[3] for q in h])
        u = np.array([(q[1] - cx) / q[3] for q in h])
        v = np.array([(q[2] - cy) / q[3] for q in h])

        def line(y):
            a, b = np.polyfit(ts, y, 1)[::-1]           # y = a + b t
            r = y - (a + b * ts)
            keep = np.abs(r) <= max(2.5 * np.median(np.abs(r)), 1e-9)
            if keep.sum() >= 3 and not keep.all():       # one bad fix (fly_164743's 470 px) out
                a, b = np.polyfit(ts[keep], y[keep], 1)[::-1]
            return float(a), float(b)
        return {"t0": t0, "inv": line(inv), "u": line(u), "v": line(v), "w_last": float(h[-1][3]),
                "centre": (cx, cy)}

    def _perspective_box(self, m, t, w_fix):
        """(x, y, half) of the look-again box from the perspective fit at time t."""
        p = self.p
        dt = t - m["t0"]
        lo, hi = p["relocal_w_clamp"]
        inv = m["inv"][0] + m["inv"][1] * dt
        w_last = m["w_last"]
        w = 1.0 / inv if inv > 1e-6 else hi * w_last
        w = min(max(w, lo * w_last), hi * w_last)
        cx, cy = m["centre"]
        x = cx + w * (m["u"][0] + m["u"][1] * dt)
        y = cy + w * (m["v"][0] + m["v"][1] * dt)
        half = (p["relocal_widths"] * w + p["relocal_drift_widths"] * w * max(dt, 0.0)) / 2
        half = min(max(half, p["relocal_min_px"] / 2), p["relocal_max_px"] / 2)
        return x, y, half

    def _try_acquire(self, res):
        """Start a track once colour sees the plane steadily for a few frames."""
        d = res.plane_colour[0] if res.plane_colour else None
        if d is None:
            self.recent = []
            return
        if self.recent and math.dist((d.cx, d.cy), (self.recent[-1].cx, self.recent[-1].cy)) \
                > self.p["acquire_max_jump_px"]:
            self.recent = []
        self.recent.append(d)
        need = self.p["acquire_frames"]
        if id(d) in getattr(self, "_local_ids", ()):
            need = min(need, self.p.get("relocal_acquire_frames", need))   # where it was just lost
        if len(self.recent) < need:
            return
        self.relocal = None
        self.kf = KalmanCV(4)
        self.kf.x[[0, 2, 4]] = [d.cx, d.cy, d.w]
        pos, wid = self._colour_noise(d)
        self.kf.P = np.diag([pos ** 2, 300.0 ** 2, pos ** 2, 300.0 ** 2,
                             wid ** 2, 100.0 ** 2, 90.0 ** 2, 200.0 ** 2])
        if d.source == "wings":
            self.kf.x[6] = d.angle
            self.kf.P[6, 6] = self.p["roll_deg"] ** 2
            self.roll_seen = True
            self.roll_meas = (self.last_t, d.angle)
        self.status = TRACKING
        self.misses = 0
        self.recent = []

    def _try_reacquire(self, frame, t):
        """Lost track, colour sees nothing: look for the plane with the learned
        detector around where it should be by now. True if a track restarted."""
        p = self.p
        lt, x, y, vx, vy, w = self.lost
        age = t - lt
        if age > p["reacquire_s"]:
            self.lost, self.re_recent = None, []
            return False
        cx, cy = x + vx * age, y + vy * age
        half = max(p["min_window"] / 2, 0.75 * w + 10) + p["reacquire_grow_px"] * age
        cap = min(max(p["reacquire_widths"] * w, p["min_window"] * 1.5), p["reacquire_max_window"])
        half = min(half, cap / 2)
        win = (cx - half, cy - half, cx + half, cy + half)
        self.last["window"] = win
        if self.async_learned is not None:      # the board may be busy: use the same thread
            got = self.async_learned.poll()
            if self.async_learned.submit(frame, win, t):
                self.learned_calls += 1
            boxes = []
            if got and t - got[1] <= p["learned_max_age_s"]:    # late: move on by the last velocity
                boxes = [replace(b, cx=b.cx + vx * (t - got[1]), cy=b.cy + vy * (t - got[1]))
                         for b in got[0]]
        else:
            boxes = self.learned.detect(frame, win)
            self.learned_calls += 1
        self.last["learned"] = boxes
        if not boxes:
            self.re_recent = []
            return False
        d = min(boxes, key=lambda b: math.dist((b.cx, b.cy), (cx, cy)))
        if self.re_recent:
            prev = self.re_recent[-1]
            step = max(p["acquire_max_jump_px"], 2 * math.hypot(vx, vy) / 30)
            if math.dist((d.cx, d.cy), (prev.cx, prev.cy)) > step:
                self.re_recent = []
        self.re_recent.append(d)
        if len(self.re_recent) < p["reacquire_frames"]:
            return False
        self.kf = KalmanCV(4)
        self.kf.x[[0, 1, 2, 3, 4]] = [d.cx, vx, d.cy, vy, d.w]
        pos = p["learned_pos_px"]
        self.kf.P = np.diag([pos ** 2, 300.0 ** 2, pos ** 2, 300.0 ** 2,
                             (0.3 * d.w + 2) ** 2, 100.0 ** 2, 90.0 ** 2, 200.0 ** 2])
        self.last["used"] = d
        self.status = TRACKING
        self.misses = 0
        self.lost, self.re_recent, self.recent = None, [], []
        self.fix = self.sure_fix = (t, d.cx, d.cy, vx, vy, d.w)
        self.sure_w = d.w
        return True

    def _pos_std(self):
        return math.sqrt(max(self.kf.P[0, 0], self.kf.P[2, 2]))

    def _report(self, cue):
        if self.kf is None:
            return TrackState(SEARCHING)
        s = self.kf.x
        if self.async_learned is not None and self.last_t is not None:
            self.pos_hist = self.pos_hist[-15:] + [(self.last_t, s[0], s[2])]
        roll_ok = self.roll_seen and math.sqrt(self.kf.P[6, 6]) <= self.p["roll_max_std"]
        return TrackState(
            status=self.status, x=s[0], y=s[2], vx=s[1], vy=s[3], width=s[4],
            roll=s[6] if roll_ok else None, roll_rate=s[7] if roll_ok else None,
            pos_std=self._pos_std(), cue=cue, misses=self.misses)
