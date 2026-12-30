# The plane tracker: how it works, how to tune it, and how it fits in

This document explains the vision side of the project end to end: how test
footage is recorded and labelled, how the detector and tracker are tuned and
scored, how the tracker works inside, and how it runs live on the Pi and feeds
the controller.

- [1. The big picture](#1-the-big-picture)
- [2. The full workflow, step by step](#2-the-full-workflow-step-by-step)
- [3. How the tracker works](#3-how-the-tracker-works)
- [4. Tuning parameters](#4-tuning-parameters)
- [5. Results so far](#5-results-so-far)
- [6. Running live and connecting the controller](#6-running-live-and-connecting-the-controller)
- [7. Known limitations and next steps](#7-known-limitations-and-next-steps)
- [8. Troubleshooting](#8-troubleshooting)

---

## 1. The big picture

The camera sits on the quadruped, behind the plane, looking along the flight
path towards the target. The vision system's job is to say, every frame,
**where the plane is in the image, how it's moving, and how it's rolled** -
reliably enough for a controller to steer it.

It's split into two layers:

| Layer | File | Question it answers | Memory? |
|---|---|---|---|
| Detector | `vision/detector.py` | "In this one frame, what could be the plane?" | none |
| Tracker | `vision/tracker.py` | "Given everything so far, where is the plane now?" | yes (Kalman filter) |

The detector finds **candidates** using two cues:

- **Colour** - each wing is a distinct colour (pink/red left, lime/teal right,
  in `"wings"` mode), so a left+right pair of blobs gives the plane's centre,
  roll and apparent size. Reliable up close; fades with distance.
- **Motion** - the camera is still, so anything that differs from a learned
  picture of the empty scene is moving. Keeps working when the plane is tiny,
  but also picks up people, shadows, etc.

The tracker decides **which candidate is the plane** using where it expects
the plane to be, smooths the noise, and keeps going through frames where
nothing is found.

```
 Pi camera ──► detector ──► tracker ──► controller ──► radio command ──► plane
 (frames)     (candidates)  (position,   (later)
                             velocity,
                             roll)
```

Everything that judges "how good is it" is done offline on recorded clips with
hand labels, so changes can be measured instead of guessed:

```
 record on Pi ─► copy to laptop ─► label ─► tune detector ─► score detector
                                                │
                                                ▼
              live on Pi ◄─ view ◄─ score tracker ◄─ tune tracker
```

---

## 2. The full workflow, step by step

All laptop commands run from the repo folder with the virtual environment's
Python:

```
cd "vision-guided-paper-plane"
```

### 2.1 Record test footage (on the Pi)

`pi/record.py` wraps `rpicam-vid` so every clip has **locked camera settings**
(exposure, gain, white balance, focus). Auto settings would change the colours
from clip to clip and the detector's colour ranges would stop matching.

```
python3 pi/record.py check --focus-m 5          # once per session, at the venue
python3 pi/record.py rec -t 5 --prefix test     # look at this before real takes
python3 pi/record.py rec -t 5 --prefix empty --note "empty scene"
python3 pi/record.py rec -t 5 --prefix static --note "held still, 5 m"
python3 pi/record.py rec -t 15 --note "launch 3, pink/lime wings, cloudy"
python3 pi/record.py list
```

- `check` lets auto exposure settle, then saves locked settings to
  `~/recordings/camera.json`. It keeps auto exposure's brightness but caps the
  shutter at 4 ms (less motion blur), raising the gain to make up for it. If
  the gain hits its limit the scene is too dark - allow a longer shutter with
  `--max-shutter-us`. Re-run `check` when the light changes (clouds, rain).
- `rec` names clips `flight01.mp4`, `flight02.mp4`, ... and writes alongside
  each: `_pts.txt` (exact frame times, read back from the mp4), `.json`
  (settings + your note) and a line in `log.csv`. It reports dropped frames.
  **Ctrl+C stops early and still saves** - press it once and wait.
- Each launch: start recording, keep the scene empty for ~2 s (the motion
  detector learns the background from these), then launch.
- Record a few seconds of the **empty** scene and the plane **held still** at
  2, 5 and 10 m - useful for colour checks and measurement noise.

To aim the camera, stream it live to the laptop (see the main README:
`rpicam-vid ... -o "tcp://0.0.0.0:8888?listen=1"` on the Pi,
`tools/view_stream.py` on the laptop). The camera can't stream and record at
the same time.

Copy everything to the laptop (run from the repo folder so it lands in `data/`):

```
scp pi5:~/recordings/* data/
```

Videos are **not** in git (too big) - share them via Drive/OneDrive.

### 2.2 Check which colours are safe

```
.venv\Scripts\python tools\colour_check.py data\empty01.mp4 --save data\empty01_check.png
```

Anything a colour range finds in a scene **without the plane** would be a
false plane. Fluorescent pink/lime are usually safest; avoid blue (the target)
and be careful with red (SUTD branding around Campus Centre). Make sure the
"empty" clip really is empty - `empty01` had the plane in the bottom edge.

### 2.3 Label flights

Labels are the "right answers" everything is scored against.

```
.venv\Scripts\python tools\label_tool.py data\flight02.mp4
```

In wings mode you label the **left wing**, the **right wing** and (if in view)
the **target**. Workflow:

1. Press `]` until the step is 10.
2. On the first frame, drag a box round the left wing, then the right wing.
3. Press `D` to jump 10 frames. **Yellow suggested boxes** appear - the tool
   followed each wing from your last box by template matching. Check them,
   press **Enter** to accept and jump on. Redraw any that are wrong.
4. When no suggestions appear: if the plane is still visible, box it yourself
   (suggestions resume from there); if it's gone/upside down, press `n` per
   wing ("not visible").
5. Esc saves. Labels are stored as keyframes in `labels/<clip>.json`; the
   frames in between are filled in by straight-line interpolation in
   `labels/<clip>.csv`.

Suggestions use only what the box looked like, not the detector's colour
settings, so accepted labels are still an independent check on the detector -
**as long as you actually look at each one**. They stop on their own when the
match is poor, when a moving box suddenly freezes (it latched onto
background), or - in wings mode - when either wing is lost.

**What "not visible" means** matters for scoring. We label the plane wherever
it can actually be seen (even white/side-on), so the scores reflect the real
problem, and mark `n` only when it has gone or crashed.

You don't need every clip labelled: 3-5 good flights (different lighting if
possible) are enough. Held-still clips don't need labels at all - the truth is
the same in every frame.

### 2.4 Tune the detector

```
.venv\Scripts\python tools\tune_detector.py data\flight02.mp4
```

Sliders for each wing's colour range, the target, motion and pairing rules
(keys `1`-`5`; `m` switches single/wings mode; `s` saves to
`config/detector.json`). Click the wing and press `c` to centre the range on
it, then adjust until the wing is solid white in the mask window and the
background black. **Check frames near the end of the flight too** - far away,
colours fade (flight08's teal dropped from saturation ~200 up close to ~90).

### 2.5 Score the detector (frame by frame, no memory)

```
.venv\Scripts\python tools\run_detector.py data\flight02.mp4
```

Prints how often each cue found the plane, split by how big it looked (bigger
= closer). The `(any)` lines say whether the plane was anywhere among the
candidates - the best a tracker could do by picking the right one. This is
the baseline the tracker has to beat.

### 2.6 Run, score, tune and watch the tracker

```
.venv\Scripts\python tools\run_tracker.py data\flight02.mp4
.venv\Scripts\python tools\tune_tracker.py data\flight02.mp4
.venv\Scripts\python tools\view_tracker.py data\flight02.mp4
```

- `run_tracker` writes `results/<clip>_track.csv` and scores it against the
  labels (and against the detector baseline if `run_detector` was run).
- `tune_tracker` tries combinations of tracker settings and ranks them. **Tune
  on some flights, check on others** - settings that only suit the flights
  they were tuned on won't hold up at the venue.
- `view_tracker` plays the clip with the tracker's decisions drawn on and saves
  `results/<clip>_tracked.mp4`. This is the quickest way to understand an
  unlabelled clip or a failure.

### 2.7 Run it live on the Pi

```
python3 pi/live_track.py --seconds 20
```

See [section 6](#6-running-live-and-connecting-the-controller).

---

## 3. How the tracker works

### 3.1 The idea in one paragraph

Each frame the tracker **predicts** where the plane should be from where it was
and how fast it was moving; **searches** only a window around that prediction;
**chooses** the candidate that fits the prediction best; and **updates** its
estimate by blending prediction and measurement, trusting whichever is more
reliable. That's a Kalman filter. Memory is what lets it ignore a person or a
bag elsewhere in the picture, keep going through a few missed frames, and
follow the plane long after colour detection gives up.

### 3.2 State

Everything is in full-size image pixels (2304 x 1296), plus degrees for roll:

| State | Meaning | Units |
|---|---|---|
| $x, \dot x$ | horizontal position, velocity | px, px/s |
| $y, \dot y$ | vertical position, velocity | px, px/s |
| $w, \dot w$ | apparent plane width (shrinks with distance) | px, px/s |
| $r, \dot r$ | roll (+ = right wing down) and roll rate | deg, deg/s |

These are four independent (value, rate) pairs, so the filter is really four
small 2-state filters run together (`KalmanCV` in `vision/tracker.py`).

### 3.3 Predict: constant-velocity model

Between frames (time step $\Delta t$, from the real frame timestamps), each
pair evolves as "keeps its rate":

$$
\begin{bmatrix} p \\ \dot p \end{bmatrix}_{k+1} =
\begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix}
\begin{bmatrix} p \\ \dot p \end{bmatrix}_{k} + \text{noise}
$$

The plane doesn't really keep a constant velocity - it climbs, banks, slows.
That's what the **process noise** $Q$ is for: it says "the velocity may change
by about $a$ per second each second" (random acceleration with standard
deviation $a$):

$$
Q = a^2 \begin{bmatrix} \Delta t^4/4 & \Delta t^3/2 \\ \Delta t^3/2 & \Delta t^2 \end{bmatrix}
$$

Predicting grows the uncertainty $P \leftarrow F P F^\top + Q$. Bigger $a$ =
quicker to follow turns, but jumpier; smaller $a$ = smoother, but lags.

### 3.4 Search window

The detector is only run inside a square around the prediction:

half-size = `window_sigmas` x (position std) + 0.75 x (plane width) + 10 px,
at least `min_window`/2.

So the window **grows** when the tracker is unsure (e.g. coasting) and shrinks
when it's confident. Colour detection only processes this window, which is
both faster and keeps decoys out. Motion detection still processes the whole
frame (its background model has to stay up to date everywhere) and its
blobs are then cut to the window.

### 3.5 Choose: gating and cue preference

For each candidate, the tracker computes how surprising it would be given the
prediction - the **Mahalanobis distance**, using the position part only:

$$
d^2 = \nu^\top S^{-1} \nu, \qquad \nu = z - H\hat x, \qquad S = HPH^\top + R
$$

$\nu$ is how far the candidate is from the prediction; $S$ is how far it
*could* plausibly be (prediction uncertainty + measurement noise). A
candidate is accepted only if $d^2 <$ `gate` (9.21 = 99% for 2 dimensions).

Among accepted candidates: **colour first**, then motion; within a cue, the
smallest $d^2$ wins.

Motion candidates must also look like the plane before they're considered:

- longer side $\le$ max(`motion_size_factor` x expected width, `motion_size_floor`)
- height $\le$ `motion_max_tall` x width (from behind the plane is wide; a
  walking person is tall)

These two rules came from flight02, where the plane flew past a person and
their merged blob dragged an earlier version of the tracker off the plane.

### 3.6 Update: measurements and their noise

| Cue | Measures | Noise (1 std) |
|---|---|---|
| Colour, wing pair | $x, y, w, r$ | position `colour_pos_px` + `colour_pos_per_width` x width; width `colour_width_px`; roll `roll_deg` |
| Colour, single marker | $x, y, w$ | as above |
| Motion | $x, y$ only | `motion_pos_px` |
| Banked wing pair (`bank_pairs`, off by default) | $x, y, r$ (not $w$) | as a colour pair |

Motion doesn't update width or roll: its blob is the whole plane (sometimes
plus shadow), not the same thing colour measures. Then the standard update:

$$
K = P H^\top S^{-1}, \qquad \hat x \leftarrow \hat x + K\nu, \qquad P \leftarrow (I - KH)P
$$

$K$ (the Kalman gain) is the blend weight: big when the measurement is
precise relative to the prediction, small when it's noisy.

### 3.7 Starting, coasting, losing

- **Searching**: no track. The whole frame is checked; once colour sees the
  plane in `acquire_frames` frames in a row, each within
  `acquire_max_jump_px` of the last, a track starts there. (At launch the
  plane is close and big, so colour is reliable.)
- **Tracking**: a measurement was accepted this frame.
- **Coasting**: nothing accepted - the prediction is used as-is and the
  uncertainty grows (so the window grows).
- **Lost**: more than `max_coast` misses in a row, or position std above
  `max_pos_std` - back to searching.

### 3.8 Roll

Roll is only measured when colour sees **both** wings. Without that it can't be
known for long, so:

- the roll rate decays (`roll_rate_decay` per frame) - in flight02, without
  this, the filter kept "rolling" at 180 deg/s and reported >1000 deg;
- roll is clamped to +/- `max_roll`;
- roll is reported as `None` once its uncertainty exceeds `roll_max_std`
  (~0.25 s after the last wing pair).

Width can't shrink below `min_width` (otherwise the "shrinking" rate drives it
negative when only motion is updating). With `width_hold` (`--width-hold`, off
by default) the width stays where it was on every frame that doesn't measure
it (motion, coasting, banked pairs) instead of running on at its last rate:
in fly_182024 it fell from 120 to 16 px in 15 frames of coasting.

**Banked pairs** (`bank_pairs`, `--bank-pairs`, off by default). In a bank the
two wings stop looking like a pair to the colour file's rules: first only the
upturned wingtips show (short blobs 70-90 px apart, separation 6-12x their
length, rule max 1.6), then the line between them passes 75 deg and vertical.
With the option on, when no ordinary pair fits while following the plane,
pairs with separation up to `bank_sep_ratio_hi` x blob length, roll up to
`bank_max_roll` (past 90: the left wing may be right of the right one), size
ratio up to `bank_max_area_ratio`, each blob at least `bank_min_area`, are
looked at in the search window. One is used only if its midpoint is inside
the gate and within `bank_max_jump_widths` widths of the prediction, its span
(separation + blob length) is `bank_width_lo`-`bank_width_hi` x the width
colour last measured, its roll is within `bank_roll_jump` + `bank_roll_rate`
x (time since the last wing pair) of that pair's roll (while roll is
unknown: no steeper than `bank_unknown_roll`), and the plane checker accepts
it (when `--verify` is on). A pair too far apart for the colour file's rules
must be two short tips (each at most `bank_tip_frac` x the separation).
Among several, the one nearest the prediction with the span nearest the
expected width wins. It measures position and roll, not width (its box is not
the plane's width); with the option on, an ordinary pair steeper than
`bank_width_roll` doesn't measure width either. `bank_rescue`
(`--bank-rescue`) lets the colour rescue take banked pairs too.

### 3.9 Output

Each frame `Tracker.step(frame, t)` returns a `TrackState`:

| Field | Meaning |
|---|---|
| `status` | `"searching"`, `"tracking"`, `"coasting"` |
| `x, y` | plane centre, full-size image px |
| `vx, vy` | velocity, px/s |
| `width` | apparent width, px (proxy for distance) |
| `roll, roll_rate` | deg, deg/s, or `None` when unknown |
| `pos_std` | 1-std position uncertainty, px |
| `cue` | what updated it: `"colour"`, `"motion"`, `"none"` |
| `misses` | frames in a row without a measurement |

`tracker.last` also holds the search window, the detector result and the
measurement used - this is what `view_tracker.py` draws.

---

## 4. Tuning parameters

Settings live in `config/detector.json`. Tracker settings go in a `"tracker"`
section (anything not given uses the defaults at the top of
`vision/tracker.py`); detector settings are the other sections.

### 4.1 Tracker

| Setting | Default | What it does | Raise it if... | Lower it if... |
|---|---|---|---|---|
| `accel_px` | 1200 | how fast the plane may change velocity (px/s²) | the track lags behind turns | the track is jumpy |
| `accel_width` | 150 | same for apparent width | width lags at launch | width jitters |
| `accel_roll` | 400 | same for roll (deg/s²) | roll lags behind bank changes | roll jitters |
| `colour_pos_px` | 1.5 | colour position noise (px) | colour measurements are noisy (blur, low res) | you want colour followed tighter |
| `colour_pos_per_width` | 0.03 | extra colour noise per px of width | big close-up blobs jitter | - |
| `colour_width_px` | 3 | colour width noise | width jumps | - |
| `roll_deg` | 3 | roll measurement noise | roll jitters frame to frame | roll lags |
| `motion_pos_px` | 4 | motion position noise | motion pulls the track around | far-range tracking lags |
| `motion_size_factor` | 2.5 | max motion blob size vs expected width | the plane's motion blob gets rejected | people/shadows get picked |
| `motion_size_floor` | 40 | minimum for the size limit (px) | far plane's blob rejected | small decoys picked |
| `motion_max_tall` | 2.0 | max height/width of a motion blob | a steeply banked plane is rejected | tall decoys picked |
| `gate` | 9.21 | how surprising a candidate may be (Mahalanobis²) | the plane is rejected during sharp moves | decoys near the plane get picked |
| `window_sigmas` | 4 | window size in std of position | the plane leaves the window | decoys inside the window are a problem |
| `min_window` | 80 | smallest window (px) | - | - |
| `acquire_frames` | 3 | steady colour frames needed to start | false starts on decoys | the start is too slow |
| `acquire_max_jump_px` | 30 | max jump between those frames | - | - |
| `max_coast` | 15 | frames without a measurement before giving up | it gives up during short dropouts | it coasts on nothing too long |
| `max_pos_std` | 60 | give up beyond this uncertainty (px) | same | same |
| `min_width` | 4 | smallest width (px) | - | - |
| `roll_max_std` | 15 | report roll only below this uncertainty (deg) | roll drops out too soon | stale roll is reported |
| `roll_rate_decay` | 0.7 | roll rate kept per frame without a reading | - | roll runs away after the wings are lost |
| `max_roll` | 90 | roll clamp (deg) | - | - |
| `verify_weights` | none (off) | plane checker model (`--verify`, .hef/.onnx/.pt): colour pairs it scores below `verify_threshold` are dropped | - | - |
| `verify_threshold` | 0.5 | checker score a colour pair needs | posters/people still get through | the real plane gets dropped |
| `verify_max` | 3 | colour pairs checked per frame (biggest first) | the plane is often 4th or later | it takes too long |
| `static_mask_s` | 0 (off) | scenery mask (`--static-mask`): while searching, skip spots where a colour pair stayed this long; first this long only learns the scene. Throw-in only | the plane gets masked while passing slowly | posters still get locked onto |
| `static_cell_px` | 48 | size of a scenery-mask spot (px; neighbours masked too) | - | the plane near a poster is masked |
| `search_scale` | 0 (off) | search the whole picture at this scale while searching (`--search-scale 0.25`), instead of `process_scale` | - | a far plane isn't found |
| `full_size_below` | 0 (off) | while following a plane narrower than this (px), search its window at full size instead of `process_scale` (`--full-size-below 60`) | - | a far plane is lost; ~0.1-0.3 ms per frame on the Pi (TUNING_LOG 3.12) |
| `motion_leash` | 0 (off) | motion may hold the track at most this many frames after colour last saw the plane (`--motion-leash 8`) | motion wanders onto floor, walls, people | the plane is dropped in a short colour gap |
| `colour_rescue` | off | when only motion or nothing holds the track, look wider (`rescue_widths` x width, `rescue_min_px`-`rescue_max_px`) for a checker-approved colour pair and jump to it (`--colour-rescue`, needs `--verify`) | - | the plane is lost in sharp turns |
| `bank_pairs` | off | when no ordinary pair fits, accept a gated banked pair (section 3.8; `--bank-pairs`) | - | roll and the pair are lost as soon as the plane banks |
| `bank_sep_ratio_hi`, `bank_max_roll`, `bank_max_area_ratio`, `bank_min_area` | 12, 120, 12, 10 | what a banked pair may look like | wrong pairs | wingtip pairs / past-vertical pairs missed |
| `bank_width_lo`, `bank_width_hi` | 0.4, 2.5 | span vs the width colour last measured | wrong-size pairs | the plane's pair rejected |
| `bank_roll_jump`, `bank_roll_rate` | 10, 300 | max roll change since the last pair: deg + deg/s x time | chains of wrong pairs "roll" 15-30 deg a frame (fly_163211) | a fast roll is not followed |
| `bank_unknown_roll` | 45 | steepest banked pair believed while roll is unknown (deg) | a wing paired with scenery far above (walk01) | a bank entered during a gap is missed |
| `bank_tip_frac` | 0.6 | a pair too far apart for the rules: longest blob at most this x the separation | a whole wing paired with scenery | one wing whole, the other a tip, rejected |
| `bank_max_jump_widths` | 1.5 | max distance from the prediction, in widths | wrong pairs after coasting | - |
| `bank_width_roll` | 45 | with `bank_pairs`: pairs steeper than this don't measure width | width shrinks in banks | - |
| `bank_rescue` | off | the colour rescue also takes banked pairs (`--bank-rescue`) | - | - |
| `width_hold` | off | hold the width on frames that don't measure it (`--width-hold`) | - | width runs away while coasting; range-from-width jumps |

How the current values were chosen: `accel_px` and `motion_pos_px` came from a
grid search on flight02 (`tools/tune_tracker.py`); they improved flight02 from
93.8% to 97.9% and held up on flights 6-8, which weren't used for tuning.
`gate` and `max_coast` made no difference in that search. The motion size rules
and roll handling came from specific failures (sections 3.5 and 3.8). The full
record of every experiment, sweep and decision is in
[TUNING_LOG.md](TUNING_LOG.md).

### 4.2 Detector settings that matter most for tracking

| Setting | Current | Why |
|---|---|---|
| `wing_left.colour.s_lo` / `wing_right.colour.s_lo` | 80 / 85 | far away the colours fade; at 96/130 flight08 dropped to 38.9% (the teal wing vanished and the tracker followed the plane's shadow) |
| `process_scale` | 0.5 | colour detection resolution |
| `motion.scale` | 0.25 | motion's own resolution, for speed on the Pi (it processes the whole frame) |
| `motion.open_px` / `close_px` | 0 / 1 | at quarter scale, any "opening" erases the far plane; with 1/3 accuracy fell to 82-92% |
| `motion.ignore_shadows` | false | OpenCV's shadow detection fixed flight08 but broke flight02 (the white plane was classed as shadow) |

Re-score all labelled flights after any change - several "obvious"
improvements above made one flight better and another worse.

---

## 5. Results so far

On the labelled flights (on plane = within max(10 px, half the labelled box)
of the labels; wrong = tracking but somewhere else):

| Flight | Detector alone | Tracker | Wrong | Roll error (median) | Notes |
|---|---|---|---|---|---|
| 01 | 100% | 99.5% | 0 | 2.6 deg | plane sits still |
| 02 | 57.9% | 99.2% | 0 | 1.5 deg | tracked to frame 276 (detector: ~141) |
| 06 | - | 97.8% | 0 | 0.4 deg | crash at ~frame 90 |
| 07 | - | 99.1% | 0 | 1.0 deg | |
| 08 | - | 99.1% | 0 | 4.6 deg | dive; shadow on the floor |

The few misses are the first 2-3 frames of each clip, before a track starts.
Measured jitter on a still plane at ~3 m: 0.65 px in position, 0.7 deg in roll.

---

## 6. Running live and connecting the controller

### 6.1 On the Pi

Setup once: `sudo apt install python3-opencv` (Picamera2 comes with the OS),
then get the code with `git pull` in `~/30.114_2D`.

```
python3 pi/record.py check            # locked camera settings -> ~/recordings/camera.json
python3 pi/live_track.py --seconds 20
```

`live_track.py` opens the camera with the **same locked settings** as the
recordings (so the colour ranges still match), runs the tracker on every frame,
prints a status line twice a second and logs every frame to
`~/recordings/live_<time>.csv`:

```
 29.8 fps  track  14.2 ms  latency  48.1 ms  tracking  colour x   1066 y   1104 roll   +1
```

At the end it prints fps, tracker time per frame, **latency** (from the
camera exposing the frame to the tracker's answer) and dropped frames.

The same loop runs on a recorded clip, which is how it was tested on the
laptop (identical results to `run_tracker.py`, frame for frame):

```
python3 pi/live_track.py --video data/flight02.mp4
```

### 6.2 Speed budget

At 30 fps each frame has 33 ms for capture, tracking and control. Before the
live script existed, the Pi 5 at 2304x1296 took 8-15 ms for colour over the
whole frame, < 2 ms for colour inside the search window, and ~43 ms for motion
at half scale - hence `motion.scale` 0.25.

Measured with `live_track.py` on the Pi 5 (2304x1296, wings mode, current
config):

| Test | Result |
|---|---|
| Live camera, 20 s (no plane: searching, the heaviest mode) | **29.1 fps** (camera ~30), tracker 21.3 ms/frame (95%: 23.7), latency 46.5 ms (95%: 52), 1 of 594 frames dropped, CPU 47 C |
| flight02 frames on the Pi, tracking | **12.3 ms/frame** (95%: 15.2) |
| flight02 frames on the Pi, searching / coasting | 23.6 / 11.7 ms/frame |
| flight02 accuracy, Pi vs laptop | identical score (99.2%, 0 wrong); positions within 1.1 px; same status on 402/403 frames (Pi runs OpenCV 4.10, laptop 5.0) |
| Locked camera settings | applied as asked: exposure 3981 us (4000), gain 6.97 (7.0), colour gains and focus exact |

Later (13 Nov, TUNING_LOG 3.11), with the venue full of wing-coloured blobs
the whole-picture search took ~27-30 ms and frames queued (picture to DAC
62-72 ms). Replaying recorded flights at the camera's size and real speed on
the Pi, with the final colour files:

| Clip (light, launch) | Colour only: tracker / picture-to-DAC mean | + `--verify` `--search-scale 0.25` (+ `--static-mask 1` on throw-in) |
|---|---|---|
| fly_164214 (low light, plane held in a hand) | 14.0 / 15.4 ms | 16.8 / 18.3 ms (19.4 / 20.9 with the mask) |
| fly_171316 (artificial, throw-in) | 13.7 / 15.8 ms | 14.0 / 16.1 ms |
| fly_155638 (daylight, throw-in) | 16.8 / 20.1 ms | 12.3 / 15.6 ms |
| fly_220859 (artificial, runway roll) | 10.2 / 13.0 ms | 12.3 / 15.1 ms |

So while tracking there are ~20 ms per frame left for the controller.
**Latency ~47 ms** means each answer describes where the plane was ~47 ms ago
(10-15 cm at 2-3 m/s) - the controller should project forward with the
velocity estimate.

The tracker assumes the image is **upright** (left wing on the left, roll
sign). Mount the camera the right way up on the dog.

### 6.3 Plugging in the controller

The controller now exists: `control/controller.py`, run by `pi/fly.py`, and
described in **[CONTROL.md](CONTROL.md)** (how the tracker's output becomes
throttle and steering, the flight sequence, the DAC, and what still needs
checking on the hardware). The sketch below shows the bare interface it uses.

```python
from live_track import LiveTracker, CameraSource
from vision.detector import load_config

def control_step(state, info):
    # state: TrackState (section 3.9); info: frame number, time, latency
    if state.status == "searching":
        return                      # no plane: hold / safe command
    error_x = state.x - target_x    # pixels; see below for angles
    ...

cfg = load_config("config/detector.json")
LiveTracker(cfg).run(CameraSource(settings=camera_settings), on_state=control_step)
```

Things the controller will need:

- **Angles, not pixels.** The camera is the Camera Module 3 **Wide** (~102 deg
  across, focal length ~930 px at 2304 wide) with noticeable lens distortion
  near the edges. A one-off checkerboard calibration (OpenCV
  `calibrateCamera`) turns pixel positions into accurate directions.
- **Latency.** Each answer describes the moment the frame was exposed, which is
  `latency_ms` ago. Use the velocity estimate to predict forward by that much.
- **Confidence.** Use `status`, `pos_std` and `roll is None` to decide how much
  to trust the measurement; coast or hold a safe command when searching.
- **Distance.** `width` shrinks roughly as 1 / distance; with the real wingspan
  it gives a rough range.
- **Target.** The detector also finds the target ball (`find_target=True`); the
  tracker doesn't use it yet. Line-of-sight guidance needs both.

---

## 7. Known limitations and next steps

- **Not yet tracked a real plane live.** Timing is confirmed on the Pi (29 fps,
  ~47 ms latency, section 6.2), but only with an empty room and replayed
  footage. The next venue session should run `live_track.py` during launches.
- **The camera moves with the dog.** Motion detection assumes a still camera.
  If the dog sways or the launcher kicks, the whole scene "moves". Record a few
  clips from the actual dog mount to check.
- **Shadows.** The plane's floor shadow is a moving, plane-shaped blob. Colour
  keeps the tracker honest up close; far away, only the motion size rules and
  the prediction stand between them.
- **Roll far away** is only known while both wings are seen; beyond that it's
  reported as unknown.
- **Only tested in one venue/lighting.** Record in different light (sunny,
  cloudy, rain) and re-score.
- **Upside-down / underside views** have no colour if only the top is painted:
  colour both sides of each wing.
- Next: camera calibration (pixels to angles), target tracking, controller.

---

## 8. Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| Never starts tracking | colour ranges don't match the light | `tune_detector.py`, click the wings, `c`; check `camera.json` is from this session |
| Loses the plane far away | colour faded, motion not finding it | lower wing `s_lo`; check `motion.open_px` is 0 at low `motion.scale` |
| Jumps onto a person / shadow | motion candidate passed the rules | lower `motion_size_factor` / `motion_max_tall`, or `motion_pos_px` up |
| Lags behind turns | process noise too low | raise `accel_px` |
| Jittery | process noise too high | lower `accel_px` |
| Roll wild after the wings vanish | roll extrapolation | lower `roll_rate_decay` / `roll_max_std` |
| Live fps < 30 | too much processing (measured 29 fps with current config) | lower `motion.scale`, then `process_scale`; re-score after |
| Live colours look off (e.g. yellow) | `camera.json` is from a different place/lighting | run `record.py check` again in the current light |
| Colours drift between clips | auto exposure | record with `record.py` after `check` |
