# Tuning log: how the detector and tracker settings were chosen

This is the record of how the vision settings got their current values: what
was tried, on which flights, what the scores were, and why each decision was
made. It covers work done with an AI assistant (Claude, via Claude Code)
between 25 Oct and 2 Nov 2026.

For what each setting *does*, see [TRACKER.md](TRACKER.md) section 4. This
document is about *how they were picked*.

- [1. Who did what](#1-who-did-what)
- [2. The method](#2-the-method)
- [3. Experiments, in order](#3-experiments-in-order)
- [4. Final settings and where each came from](#4-final-settings-and-where-each-came-from)
- [5. How to repeat or extend this](#5-how-to-repeat-or-extend-this)
- [6. Limitations and lessons](#6-limitations-and-lessons)

---

## 1. Who did what

| Step | Done by |
|---|---|
| Recording flights at Campus Centre (flight01-17, empty01, static01, test01) | team (human) |
| Labelling flights 01, 02, 06, 07, 08 | human, using the labelling tool's suggested boxes |
| Wing and target colour ranges (hue, saturation, value) | human, by hand in `tune_detector.py` |
| Labelling conventions (e.g. label the plane wherever it's visible, even white/side-on) | human decision, after AI review of flight02's labels |
| Writing the tools (labeller, scorer, tuners, tracker, viewer, live loop) | AI, with tests |
| Designing and running the experiments in section 3 | AI |
| Diagnosing failures (tracing frames, viewing close-ups of failing frames) | AI |
| Changing `config/detector.json` (wing saturation, motion settings) | AI, **after the human approved** each change |
| Tracker default values in `vision/tracker.py` | AI, from the sweeps below |

The AI never changed the human's hand-tuned colour ranges except where stated
(wing saturation minimums, section 3.6), and only on approval.

---

## 2. The method

Every change was judged the same way:

1. **Labels are the ground truth.** A human boxes the left and right wing
   every ~10 frames; frames in between are interpolated. The plane centre is
   the midpoint of the two wings, roll is the angle of the line between them.
2. **The scorer compares output to labels.** A frame is a *hit* if the output
   is within max(10 px, half the labelled plane size) of the label. Reported:
   **% on plane** (hits / visible frames), **wrong place** (confidently
   tracking, but somewhere else - the dangerous case for a controller), mean
   position error, roll error, and results split by how big the plane looked.
   Code: `tools/scoring.py`.
3. **Change one thing, re-score every labelled flight.** Several changes helped
   one flight and hurt another (sections 3.6, 3.7); only scoring all flights
   catches that.
4. **Tune on some flights, check on others.** The tracker sweep (3.4) used
   flight02 only; flights 06, 07, 08 were held out to check the result
   wasn't specific to flight02.
5. **When something fails, look at the frames.** Every rule added to the
   tracker came from tracing a failure frame by frame and viewing close-ups of
   the video (not from guessing).

Only a few settings were swept automatically. Most were set by hand or by
reasoning, then checked with the scorer.

---

## 3. Experiments, in order

### 3.1 Detector jitter on a still plane (flight01)

flight01 turned out to be the plane sitting still on the floor (~3 m) for all
392 frames. Since the truth doesn't move, any variation in the detector's
output is pure noise:

| Quantity | Detector jitter (1 std) | Hand-label jitter |
|---|---|---|
| Plane centre | 0.65 px horizontal, 0.14 px vertical | - |
| Roll | 0.67 deg | 3.4 deg |
| Wing separation | 0.29 px | - |

Used for: the tracker's colour measurement noise (`colour_pos_px` 1.5,
`roll_deg` 3 - deliberately looser than measured, since noise grows with
distance). Also showed that hand labels are too imprecise to judge roll to
better than a few degrees; roll accuracy should be checked against a plane held
at a known angle.

### 3.2 Detector alone, frame by frame (baseline)

`tools/run_detector.py` on flight02 (labelled), wings mode, the human's
colour settings:

| Plane size (px) | Colour found it | Motion found it (plane among candidates) |
|---|---|---|
| >= 40 (close) | 127/127 | 72/127 |
| 20-40 | 12/38 | 31/38 |
| 10-20 (far) | 0/39 | 38/39 |
| point labels (very far) | 0/30 | 30/30 |

Overall the colour detector found the plane in 57.9% of visible frames.
Conclusion: colour is reliable close up and fails far away; motion sees the
far plane but its *biggest* blob is usually something else (a person). This
is what a tracker with memory should fix: colour close up, the motion blob
nearest the prediction far away.

### 3.3 Tracker, first version and two fixes (flight02)

| Version | On plane | Wrong place | Roll error (mean / worst) | Problem found |
|---|---|---|---|---|
| v1 | 62.9% | 35 | - | lost the plane at frame ~159 and followed something else |
| + motion size filter | 93.8% | 13 | 19.8 / 89.8 deg | roll ran away after the wings were lost |
| + roll only while known | 93.8% | 13 | 5.0 / 84.7 deg | roll still extrapolated past 100 deg |
| + roll rate decay, clamp | 93.8% | 13 | 3.3 / 30.6 deg | - |

- **Motion size filter.** Frame-by-frame trace: around frames 153-159 the
  plane flew past a person; their motion blobs merged (58x80 px), pulled the
  track, and it then followed the person (a tall 22x68 blob) while the plane
  (a wide 30x22 blob) flew on. Fix: motion blobs must be plane-sized
  (`motion_size_factor`, `motion_size_floor`) and not much taller than wide
  (`motion_max_tall`, added after a unit test showed the size rule alone isn't
  enough when the plane is large).
- **Roll.** Roll is only measured while colour sees both wings (last at
  frame 141 in flight02). After that the filter kept extrapolating the last
  roll rate (~180 deg/s), reaching >1000 deg. Fixes: report roll only while
  its uncertainty < `roll_max_std`; decay the roll rate when unmeasured
  (`roll_rate_decay`); clamp to `max_roll`.

### 3.4 Tracker sweep (flight02) - the main automated sweep

`tools/tune_tracker.py` ran every combination of four settings on flight02:

| Setting | Values tried | Kalman meaning |
|---|---|---|
| `accel_px` | 300, 600, 1200 | process noise Q (how fast velocity may change) |
| `motion_pos_px` | 4, 6, 10 | measurement noise R for motion |
| `gate` | 9.21, 16 | acceptance threshold (Mahalanobis distance squared) |
| `max_coast` | 10, 20 | frames without a measurement before giving up |

3 x 3 x 2 x 2 = **36 combinations**, ranked by % on plane, then fewest wrong,
then lowest error. Top results:

| On plane | Wrong | Error | accel_px | motion_pos_px | gate | max_coast |
|---|---|---|---|---|---|---|
| 97.9% | 3 | 5.0 px | 1200 | 4 | any | any |
| 97.1% | 5 | 5.1 px | 1200 | 6 | any | any |
| 96.7% | 6 | 5.1 px | 600 | 4 | any | any |
| (previous: 93.8%) | 13 | 5.1 px | 600 | 6 | 9.21 | 15 |

`gate` and `max_coast` made no difference on this flight. `accel_px` 1200 was
the top of the range tried, so one value beyond it (2000) was checked too.

**Held-out check** (flights 06, 07, 08 were not used for the sweep):

| Settings | flight02 | flight06 | flight07 | flight08 |
|---|---|---|---|---|
| previous (600, 6) | 93.8% / 13 wrong | 97.8% / 0 | 96.4% / 6 | 38.9% / 24 |
| **tuned (1200, 4)** | **97.9% / 3** | **97.8% / 0** | **98.6% / 1** | 38.9% / 24 |
| (2000, 4) | 98.8% / 1 | 97.8% / 0 | 98.6% / 1 | 38.9% / 20 |

Decision: **1200 / 4**. It improved the held-out flight07 as well as flight02,
so it isn't just fitted to flight02. 2000 was slightly better on flight02 but
its roll error got worse (worst case 54 deg vs 26 deg), so not adopted.
flight08 was unaffected by either - a different problem (3.5).

### 3.5 flight08: the shadow (diagnosis)

flight08 scored 38.9%. Trace: from frame 91 the tracker followed a blob moving
*down* while the plane climbed *up*, same x. Close-ups confirmed it: the plane's
**shadow on the floor**. Frames 86-91 the plane and shadow were one merged
motion blob centred below the plane; at frame 94 they split and the tracker,
already pulled down, kept the shadow.

Why did colour not prevent it? At frame 91 colour stopped finding a wing pair
even though the plane was large and clearly coloured. Measured HSV at the
labelled wing centres:

| Frame | Teal wing saturation | Teal setting required |
|---|---|---|
| close up (tuning frames) | ~200 | >= 130 |
| 91-110 | 119-161 | >= 130 |
| 120 | 93 | >= 130 |
| 130 | 43 | >= 130 |

Far away, the teal faded below the saturation minimum, the right wing dropped
out, no pair formed, and the tracker fell back on motion - where the shadow won.

### 3.6 Fixes for flight08: compared on all flights

Two candidate fixes, compared alone and together (on plane % / wrong / mean
roll error):

| Variant | flight01 | flight02 | flight06 | flight07 | flight08 |
|---|---|---|---|---|---|
| tuned tracker only | 99.5/0/3.3 | 97.9/3/3.2 | 97.8/0/1.1 | 98.6/1/0.7 | 38.9/24/4.1 |
| + looser wing saturation | 99.5/0/3.3 | **99.2/0/4.5** | 97.8/0/1.3 | **99.1/0/3.7** | **99.1/0/8.0** |
| + ignore shadows (OpenCV MOG2) | 99.5/0/3.3 | 87.9/27/3.3 | 97.8/0/1.1 | 98.6/1/0.6 | 99.1/0/9.4 |
| + both | 99.5/0/3.3 | 99.2/0/4.4 | 97.8/0/1.3 | 99.1/0/3.8 | 99.1/0/8.0 |

"Looser saturation" = wing_left `s_lo` 96 -> 80, wing_right `s_lo` 130 -> 85.

Decisions:
- **Looser saturation: adopted** (human approved). Fixes flight08 and improves
  flights 02 and 07, zero wrong-place frames anywhere. Checked on the
  empty-scene clip: no extra wing pairs (the one pair found in every frame of
  `empty01` is the plane itself, sitting at the bottom edge of the frame).
- **Ignore shadows: rejected.** Fixes flight08 but breaks flight02 (27 wrong
  frames): OpenCV's shadow test also classes the white plane against the
  bright floor as "shadow". Kept as an option (`motion.ignore_shadows`), off.
- Roll error rises with looser saturation because roll is now also measured on
  small, far frames, where it's harder - an honest cost, not a regression.

### 3.7 Motion detection resolution, for the Pi (speed)

A Pi 5 speed test showed motion detection at half resolution takes ~43 ms per
frame - over the 33 ms budget at 30 fps - because it processes the whole
frame. Motion got its own resolution setting (`motion.scale`). Compared on all
labelled flights (on plane % / wrong):

| motion scale / open px / close px | flight02 | flight06 | flight07 | flight08 |
|---|---|---|---|---|
| 0.5 (= colour's) / 1 / 3 | 99.2/0 | 97.8/0 | 99.1/0 | 99.1/0 |
| 0.25 / 1 / 3 | 92.5/16 | 97.8/0 | 99.1/0 | 82.5/7 |
| 0.2 / 1 / 3 | 91.7/18 | 97.8/0 | 99.1/0 | 82.9/6 |
| **0.25 / 0 / 1** | **99.2/0** | **97.8/0** | **99.1/0** | **99.1/0** |
| 0.25 / 0 / 2 | 99.2/0 | 97.8/0 | 99.1/0 | 99.1/0 |
| 0.33 / 0 / 1 | 99.2/0 | 97.8/0 | 99.1/0 | 99.1/0 |
| 0.33 / 0 / 2 | 99.2/0 | 97.8/0 | 99.1/0 | 99.1/0 |
| 0.33 / 1 / 3 | 97.5/4 | 97.8/0 | 99.1/0 | 99.1/0 |

The naive change (quarter resolution, same clean-up) quietly lost accuracy:
the noise clean-up step ("opening", `open_px`) erases specks a few pixels
across, and at quarter resolution the far plane *is* such a speck. With
opening off, quarter resolution matches full accuracy.

Decision: **0.25 / 0 / 1** (fastest of the equally accurate options).

### 3.8 Confirmed on the Pi

`pi/live_track.py` on the Pi 5, 2304x1296, final config:

| Test | Result |
|---|---|
| Live camera, 20 s, searching (heaviest mode) | 29.1 fps, 21.3 ms/frame, latency 46.5 ms, 1/594 frames dropped |
| flight02 frames, tracking | 12.3 ms/frame |
| flight02 accuracy Pi vs laptop | identical (99.2%, 0 wrong), positions within 1.1 px |

### 3.9 Labelling-aid tuning (box suggestions)

Not a tracker setting, but tuned the same way. The labelling tool suggests
where each wing moved (template matching) so labelling is mostly pressing
Enter. Tested by simulating "box once, press Enter every 10 frames" on
flights 01-08 and comparing every suggestion with the detector:

| Attempt | Result |
|---|---|
| Correlation matching, size steps +/-3% | kept suggesting after the plane was lost; box didn't shrink fast enough |
| Normalised colour difference | scores ~0.99 for almost anything in a bright scene; latched onto the floor - rejected |
| Correlation, size steps 0.92-1.04, flat-colour fallback, "stuck box" rule | followed the plane correctly to where it vanishes |
| + in wings mode, if one wing is lost suggest neither | fixed flight08 frame 140 (one wing's box slipped off a diving plane) |

Final: suggestions within 0.4-1.4 px (median) of the detector on flights
01-08, zero disagreements; checked by eye where the detector couldn't see the
plane.

### 3.10 A learned detector (YOLO), stage 1: laptop only (4 Nov 2026)

**Question:** does a trained detector help where colour + motion fail
(faded colours far away, the white underside when banked, the shadow)?
Experimental and **off by default**. Nothing in `config/detector.json` changed.

**What was built**

- `tools/yolo_dataset.py`: one class, "plane" (the box around both wing
  labels). Square **full-resolution crops** the size of the tracker's search
  window (≥ 80 px, ~1.5 × plane width + 20, × 1-2.5), with the plane off
  centre. Whole frames weren't used: shrunk to YOLO's input size, a 10 px plane
  would be ~2 px. Negatives: a crop just below the plane (shadow, legs), a
  random crop elsewhere, crops from "hidden" frames, and from empty01 away from
  its bottom edge. Skipped: point labels (no size), one-wing-only frames,
  flight06's "hidden" frames (the crashed plane is still in view). flight01 is
  thinned to every 10th frame. ~3,600 crops in total.
- **Split by flight, every flight held out once** (5 folds): each flight is
  scored with a model that never saw it. The model used is the last epoch,
  not the "best" one, so no choice was made by looking at results.
- `tools/yolo_train.py`: YOLO11n (COCO-pretrained), 320 px input, 40 epochs,
  no left-right flips (they would swap the wing colours). ~10 min per fold on
  the laptop's RTX 4060.
- Tracker hook (`vision/learned.py`, tracker settings `learned_*`): when
  `learned_weights` is set, YOLO runs on the search window and its boxes are a
  candidate source, tried **after colour and before motion**, position only
  (noise `learned_pos_px` 3), through the same gate. Tracker results with it
  off are identical to before (checked on all five flights, and by a test).
- `tools/yolo_eval.py`: both scores below. `tools/run_tracker.py --learned
  <weights>` runs a single flight with it.

**Detector alone, held-out crops** (found / crops; confidence ≥ 0.25. False
boxes in no-plane crops: 0 on every flight, vs 2 for colour on flight02.)

| Plane size | flight02 YOLO | colour | flight07 YOLO | colour | flight08 YOLO | colour |
|---|---|---|---|---|---|---|
| ≥ 40 px | 381/381 | 381/381 | 429/429 | 429/429 | 270/270 | 270/270 |
| 20-40 px | 96/114 | 104/114 | 173/174 | 113/174 | 111/135 | 90/135 |
| 10-20 px | **128/159** | 0/159 | **55/63** | 5/63 | **104/207** | 36/207 |
| < 10 px | 0/3 | 0/3 | - | - | 0/3 | 0/3 |

flights 01 and 06 (close up only): YOLO 120/120 and 270/273, colour 120/120
and 273/273. YOLO boxed something other than the plane in only 2 of ~2,300
positive crops (both on flight08). So far away, where colour fails, YOLO finds
the plane in 50-87% of crops with almost no false boxes. It doesn't need the
history of earlier frames that motion needs. Below 10 px it finds nothing.

**In the tracker** (on plane % / wrong place; each flight with its held-out model):

| Variant | flight01 | flight02 | flight06 | flight07 | flight08 |
|---|---|---|---|---|---|
| current settings | 99.5 / 0 | 99.2 / 0 | 97.8 / 0 | 99.1 / 0 | 99.1 / 0 |
| + YOLO | 99.5 / 0 | 99.2 / 0 | 97.8 / 0 | 99.1 / 0 | 99.1 / 0 |
| *stress test:* old wing saturation (96 / 130, before 3.6) | 99.5 / 0 | 96.2 / 7 | 97.8 / 0 | 94.6 / 10 | 85.5 / 32 |
| old wing saturation + YOLO | 99.5 / 0 | **99.2 / 0** | 97.8 / 0 | **99.1 / 0** | **99.1 / 0** |
| *stress test:* no motion | 99.5 / 0 | 71.7 / 5 | 97.8 / 0 | 92.8 / 0 | 64.5 / 14 |
| no motion + YOLO | 99.5 / 0 | 92.1 / 1 | 97.8 / 0 | 99.1 / 0 | 78.2 / 6 |

(The old-saturation row isn't the 38.9% of 3.5: the motion settings changed in
3.7 since then. The shadow still wins 32 frames on flight08.)

- **With the current settings it changes nothing.** The tracker was already
  99% with zero wrong frames; YOLO just takes over some frames from motion
  (e.g. 85 of flight02's 135 motion frames), with slightly lower error
  (4.8 → 4.6 px on flights 02 and 08).
- **It is a strong safety net.** With colour weakened, YOLO removed every
  wrong-place frame on all three held-out flights, including flight08's shadow
  (32 → 0). It does what motion can't: it recognises the plane, so it doesn't
  follow a shadow or a person.
- **It can't replace motion yet.** Without motion, YOLO recovers flight07
  fully but not 02 or 08: the far plane (< 15 px) is still too small for it.
- "On hidden frames" (the track carries on after the plane is labelled gone:
  4 / 4 / 9 / 21) is unchanged, because motion still keeps those tracks going.
- **Speed:** ~15 ms per window on the laptop GPU, ~27 ms on the laptop CPU.
  On the Pi 5 CPU: ~31 ms per window, measured below (3.10b).

**Decision:** keep it in the code, **off**. On today's five flights it adds
nothing measurable, but it fixes exactly the failures that colour + motion are
weak to (faded colour, shadow) without adding any wrong frames. So it is worth
pursuing **if** new footage (other venues, lighting, the dog-mounted camera)
shows those failures, or if motion has to be dropped for speed. Caveats: five
flights, one venue, near-duplicate frames within a flight; the model has only
seen this plane, this floor and this lighting. The next steps would be: label
more flights (especially far / banked frames), add a wing-pair class if roll is
needed when colour fails, then convert for the Hailo AI HAT and time it on the Pi.

### 3.10b The same detector on the Pi 5 CPU (4 Nov 2026)

**Question:** how fast is it on the Pi, and does it give the same answers?

**Setup:** pi5 (Pi 5, 4 cores, 8 GB; a Hailo-8 board is fitted but its driver
isn't loaded, so not used). The flight08 fold's model (it never saw flight08)
exported to ONNX on the laptop and run with plain OpenCV (`cv2.dnn`, the
`.onnx` path in vision/learned.py), so the Pi needs no PyTorch. On the laptop
the ONNX path gives the same boxes as ultralytics (300 of 300 crops, within
0.5 px). Test venv in `~/yolo_test` on the Pi (opencv-python-headless 5.0.0 +
numpy only); script tools/pi_yolo_bench.py.

**Detector alone:** 30.6 ms per search window on the Pi CPU, the same for
80-640 px windows (every window is resized to 320 px). Laptop CPU, same code:
~14 ms.

**Tracker on flight08** (on plane % / wrong place / time per frame,
including reading the video):

| Variant | Pi 5 | Laptop |
|---|---|---|
| Current settings | 99.1% / 0 / 18.3 ms | 99.1% / 0 / 14.1 ms |
| Current + YOLO | 99.1% / 0 / **47.0 ms** | 99.1% / 0 / 26.9 ms |
| Old wing saturation | 99.1% / 0 / 18.5 ms | 85.5% / 32 / 14.4 ms |
| Old saturation + YOLO | 99.1% / 0 / 47.1 ms | 99.1% / 0 / 26.2 ms |

- **Too slow to run every frame at 30 fps.** YOLO adds ~29 ms whenever the
  tracker has a search window, so 47 ms per frame (~21 fps). The frame budget
  is 33 ms and tracking already uses ~12-18 ms. To use it on the Pi CPU it
  would have to run only every 3rd-4th frame, or only when colour is lost;
  otherwise it needs the Hailo board (stage 2, needs Hailo's Linux-only
  compiler).
- **Same answers with the current settings**, with and without YOLO.
- **The shadow failure didn't happen on the Pi.** With the old saturation
  flight08 scored 99.1% / 0 wrong on the Pi but 85.5% / 32 wrong on the
  laptop. The cause is the video decoder: the Pi's OpenCV has a newer FFmpeg
  (avcodec 62 vs 61), and decoded frames differ by ~1 brightness level on
  average (max 26). So that failure sits right on the edge: a tiny pixel
  change decides whether the tracker follows the shadow. Lesson: scores from
  replayed .mp4s can shift a little between machines; a stress-test result
  near a threshold shouldn't be read too precisely.

### 3.10c Running YOLO less often on the Pi (4 Nov 2026)

**Question:** can YOLO fit in the Pi's 33 ms per frame if it runs less often?

**Change:** two tracker behaviours (vision/tracker.py), both only when
`learned_weights` is set:
- YOLO now only runs on a frame when **no colour candidate fits**. Colour
  always wins over YOLO anyway, so this gives exactly the same track, just
  faster (flight08: 99.1% / 0 wrong, as before).
- New setting `learned_every` (default 1): run YOLO only on every N-th
  tracking frame. On other frames motion fills in as before.

**Results, flight08** (on plane % / wrong; time per tracker step while
tracking, video decoding not included; tools/pi_yolo_bench.py):

| Variant | Pi: mean / 95% ms | Pi: frames over 33 ms | Laptop, old saturation |
|---|---|---|---|
| No YOLO | 10.4 / 13.3 | 0 of 476 | 85.5% / 32 |
| YOLO every frame | 35.4 / 47.4 | 344 | 99.1% / 0 |
| YOLO every 2nd | 23.1 / 47.9 | 171 | 99.1% / 0 |
| YOLO every 3rd | 19.0 / 47.8 | 116 | 87.2% / 28 |
| YOLO every 4th | 16.8 / 46.9 | 86 | 86.8% / 29 |

(Pi scores are 99.1% / 0 wrong for every variant, with current and old
saturation, because the shadow failure doesn't happen with the Pi's decoder
- see 3.10b. So the safety net can only be judged on the laptop.)

- **Running it less often doesn't fix the timing.** A frame where YOLO runs
  takes ~47 ms on the Pi CPU (≈ 12 ms tracker + 31 ms YOLO), always over the
  33 ms budget. Running it every N-th frame just means fewer late frames
  (every 2nd: 171 late), and each late frame means a dropped camera frame and
  extra delay for the controller.
- **And it weakens the safety net.** On the laptop, every 2nd frame still
  stopped the shadow mistake, but every 3rd or 4th didn't (28-29 wrong): in
  the frames between, motion locks on to the shadow again.

**Decision:** leave `learned_every` at 1, and leave YOLO off on the Pi. On
the Pi CPU it doesn't fit. The ways forward, in order of effort:
1. Run YOLO in a background thread, so a frame never waits for it; its box
   arrives one or two frames late and is checked against the Kalman
   prediction like any other cue. Untested.
2. A smaller input size (e.g. 224 instead of 320 px, ~2× faster) - needs
   re-scoring, the far plane may get lost.
3. The Hailo-8 board on pi5 (YOLO in a few ms) - needs Hailo's driver
   loaded and its Linux-only compiler to convert the model.

### 3.10d YOLO in a background thread (4 Nov 2026)

**Question:** if YOLO runs beside the tracker instead of inside it, does every
frame stay under 33 ms on the Pi, and do its late answers still help?

**How it works** (tracker setting `learned_async`, default off;
`AsyncLearned` in vision/learned.py):
- When colour doesn't fit, the tracker hands the search window to a
  background thread, if that thread is free, and carries on without waiting.
- When an answer comes back (a frame or more later), the box says where the
  plane *was* on that older frame. The tracker compares it with where the
  filter thought the plane was on that frame and carries that correction to
  now. Answers older than `learned_max_age_s` (0.2 s) are dropped.
- Simply moving the late box forward by the filter's velocity x its age
  failed: when motion blobs (the shadow) had pulled the velocity off in the
  meantime, the box got moved to the wrong place (flight08, old saturation,
  2 frames late: 77.8% / 50 wrong).
- I also tried rewinding the filter to the old frame, adding the box there,
  and replaying the frames since. It was worse at every lag: it fixes the
  past, but on the current frame motion still pulls toward the shadow.
  Removed.
- For scoring replays repeatably, `learned_sim_lag` = N replaces the thread
  with a stand-in whose answers always come exactly N frames late.

**Pi 5, real thread, frames fed at 30 fps** (flight08, tools/pi_yolo_bench.py
`--thread`):

| | No YOLO | YOLO in background |
|---|---|---|
| Tracker step, mean / 95% / max | 10.4 / 12.6 / 22 ms | 9.7 / 12.2 / 25 ms |
| Frames over 33 ms | 0 | 0 |
| Score (current settings) | 99.1% / 0 | 99.1% / 0 |
| How late YOLO's answers were | - | 2 frames for ~97%; 3-4 for 2-4% |

So the timing problem is solved: the tracker doesn't slow down (the Pi has
4 cores; YOLO's ~31 ms happens on the others). Answers are mostly 2 frames
(~67 ms) late, and YOLO runs on about every 2nd frame where colour is lost.

**Laptop, does a late answer still fix the shadow?** (flight08, old
saturation; the Pi can't show this, see 3.10b)

| YOLO answers... | On plane / wrong |
|---|---|
| never (no YOLO) | 85.5% / 32 |
| 1 frame late | 99.1% / 0 |
| 2 frames late | 99.1% / 0 |
| 3 frames late | 41.0% / 100 |
| real thread on the laptop (~1 frame late) | 99.1% / 0 |

With the current settings it's 99.1% / 0 at every lag. With YOLO off,
all five flights are still identical to before.

**Decision:** this is the way to run YOLO on the Pi CPU, but keep it **off**
for now:
- On the Pi it costs no frame time, and the lag it gets (2 frames) is one
  the tracker handles.
- But 3 frames late is worse than no YOLO in the shadow test, and the Pi is
  only a little way from that (2-4% of answers). Anything else running on the
  Pi (the controller, logging, a hotter CPU) would push it there. So before
  switching it on: check the lag with the full live loop (pi/live_track.py)
  running, and make 3-frame answers safe. Possible fixes: a smaller YOLO input
  (faster), or trusting motion less while a YOLO answer is pending.
- The Hailo board would remove the lag almost entirely (stage 2).

### 3.10e Making late answers safe: a smaller YOLO input (4 Nov 2026)

**Question:** can the background answers be made safe (3.10d showed 3-frame-
late answers make the flight08 shadow test worse than no YOLO)?

**Tried first, removed:** two tracker changes to stop motion dragging the
track between answers: (a) learn how far the motion blob sits from YOLO's box
(plane + shadow merged) and take that off later blobs; (b) trust motion less
(noise 8 or 12 px instead of 4) while answers are coming. flight08, old
saturation, answers 2 / 3 / 4 frames late:

| Fix | 2 late | 3 late | 4 late |
|---|---|---|---|
| none | 99.1% / 0 | 41.0% / 100 | 40.2% / 31 |
| (a) blob offset | 40.6% / 44 | 85.5% / 32 | 96.6% / 6 |
| (b) motion noise 8 | 86.3% / 30 | 97.9% / 3 | 86.8% / 29 |
| (b) motion noise 12 | 40.6% / 41 | 97.9% / 3 | 83.3% / 37 |
| (a) + (b) 8 | 41.5% / 38 | 41.0% / 19 | 41.0% / 19 |

Both made the 2-frame case (the usual one on the Pi) worse, and the results
jump about with no pattern. Not kept.

**Then: answer sooner.** The model exported at a smaller input size (it was
trained at 320 px; same weights):

| Input size | Pi CPU per call | flight08 held-out crops found: 20-40 px / 10-20 px | false boxes on negatives |
|---|---|---|---|
| 320 | 30.6 ms | 111 / 135, 104 / 207 | 0 / 402 |
| 256 | 20.5 ms | 115 / 135, 104 / 207 | 0 / 402 |
| 224 | 15.3 ms | 117 / 135, 101 / 207 | 0 / 402 |

So 224 px loses almost nothing (the search windows are mostly bigger than
224 px anyway) and runs twice as fast.

**224 px, background thread, Pi 5, frames at 30 fps** (flight08):

| | Tracker step mean / 95% / max | Over 33 ms | Answers 1 / 2 / 3+ frames late |
|---|---|---|---|
| Pi idle | 9.0 / 10.0 / 23 ms | 0 | 323 / 9 / 0 |
| one core kept 100% busy (stand-in for controller + logging) | 9.0 / 9.9 / 23 ms | 0 | 90 / 127 / 0 |

Never 3 frames late, even with a core taken away.

**Does it still help? All five flights on the laptop** (each with the model that
never saw it; 224 px; the background thread replaced by the fixed-lag stand-in
so runs repeat exactly; on plane % / wrong):

| Flight, stress test | No YOLO | YOLO in-line, 320 | Background 224, 1 late | Background 224, 2 late |
|---|---|---|---|---|
| all five, current settings | unchanged | unchanged | unchanged | unchanged |
| flight02, no motion | 71.7 / 5 | 92.1 / 1 | 92.5 / 0 | 90.0 / 6 |
| flight02, old saturation | 96.2 / 7 | 99.2 / 0 | 99.2 / 0 | 97.5 / 4 |
| flight07, no motion | 92.8 / 0 | 99.1 / 0 | 92.8 / 0 | 95.5 / 8 |
| flight07, old saturation | 94.6 / 10 | 99.1 / 0 | 99.1 / 0 | 98.2 / 2 |
| flight08, no motion | 64.5 / 14 | 78.2 / 6 | 77.8 / 4 | 76.9 / 7 |
| flight08, old saturation | 85.5 / 32 | 99.1 / 0 | **41.5 / 18** | **41.5 / 99** |

(flight01 and flight06 don't change in any stress test.)

**The flight08 shadow test is a coin flip, not a measurement.** Every 41%
result is the same single event: around frame 100 the track slides onto the
shadow (250 px below the plane), coasts 15 frames and is dropped, and with
weakened colour nothing can restart it (only colour starts a track). Which
runs hit it flips with tiny changes: in-line 224 px passes but in-line 256 px
fails; background 256 px passes but background 224 px fails; the Pi's video
decoder avoids it altogether (3.10b). Without YOLO the track never drops
there; it just follows the shadow for 32 frames. So this one test can't be
used to choose between settings.

**Decision:** still **off**. What's now known:
- Timing on the Pi CPU is solved: 224 px in the background costs the tracker
  nothing, and answers are 1-2 frames late even with a busy core.
- On the stress tests that give stable answers it helps about as much as
  in-line YOLO did (flight02 / 07 old saturation: all wrong frames removed).
  The exception is flight07 without motion, where it adds nothing at 1 frame
  late.
- The weak point is losing the track: with YOLO on, the track can now be
  dropped at a moment where without it, it would have limped on following the
  shadow. And once dropped it can't come back without colour.
- So the next thing worth doing is not more speed, it's letting YOLO help
  **restart** a lost track (search near where it was last seen), and then
  re-scoring. More labelled flights with real faded colour or shadow problems
  would also help: flight08's shadow is the only real test case so far.

To use it on the Pi: export at 224 px (`export(format='onnx', imgsz=224)`), and
set tracker `learned_weights` to the .onnx, `learned_imgsz` 224 and
`learned_async` true.

### 3.10f The whole loop on pi5, the dog's Pi (5 Nov 2026)

**Question:** with the real camera and the full `fly.py` loop (tracker +
controller + DAC write + logging), how long from capture to command, and does
background YOLO still answer in time?

`pi/live_track.py` and `pi/fly.py` got `--learned` (+ `--learned-imgsz`,
default 224, and `--learned-inline`), and `--pace` to replay a clip at the
real 30 fps. `fly.py` now also reports camera capture -> DAC command.

**Live camera, no plane in view** (so the tracker is searching the whole frame,
its slowest state; YOLO isn't called while searching):

| | fps | Tracker per frame | Capture -> DAC command |
|---|---|---|---|
| `fly.py` dry run | 29.1 | 19.8 ms | 44.1 ms mean, 45.5 ms 95%, 49.9 max |
| same + `--learned` | 29.0 | 19.4 ms | 43.5 ms mean, 44.3 ms 95%, 46.8 max |

So the camera itself (sensor readout + image processing) is ~24 ms of that;
while tracking (9 ms per step, below) it should be ~33 ms.

**flight08 replayed at 30 fps through `fly.py`** (release at 1.8 s, 270 frames
to the end of the run timer; 224 px model that never saw flight08):

| | Tracker per frame | Frame -> DAC command | YOLO answers late (frames) | On plane / wrong |
|---|---|---|---|---|
| no YOLO | 9.0 ms | 9.0 ms (max 26.5) | | 99.1% / 0 |
| YOLO | 9.2 ms | 9.2 ms (max 23.2) | 1.0 (max 2) | 99.1% / 0 |
| no YOLO, live camera tracker running too | 18.2 ms | 18.3 ms (max 39.8) | | 99.1% / 0 |
| YOLO, live camera tracker running too | 19.5 ms | 19.6 ms (max 41.2) | 3.9 (max 7); only 36 calls | 99.1% / 0 |

The last two are a deliberate overload (two full trackers + the camera on one
Pi), harsher than a real flight. YOLO is the first thing to suffer: its
answers come 4-7 frames late, past what the tracker can use (3.10e), and the
oldest are dropped by `learned_max_age_s`. In the normal case it is 1 frame.

**Bug found and fixed:** at exit the program sometimes printed `terminate
called without an active exception`: `AsyncLearned.close()` didn't wait for a
YOLO call in progress. It now waits up to 2 s (0 of 4 runs, was 2 of 3).

**Found:** pi5's camera reports `imx708`, the **standard** Camera Module 3
(~66 deg across), not the Wide (`imx708_wide`, ~102 deg) that all clips and
`camera.focal_px` = 933 assume. If it stays, the plane looks ~1.9x bigger and
the focal length is ~1770 px; see README "On the Pi".

**Hailo-8 installed** (5 Nov, `sudo apt install hailo-all` + reboot, done
by the user): hailo-all 5.1.1, HailoRT 4.23.0, firmware 4.23.0; `/dev/hailo0`
present, `hailortcli fw-control identify` answers, Python `hailo_platform`
imports. Speed check with a stock model (`hailortcli benchmark
/usr/share/hailo-models/yolov8s_h8.hef`): YOLOv8s at 640 px, 6.7 ms per image,
310 images/s. Ours (YOLO11n, 224 px) is far smaller, so it should be a few
ms or less (15.3 ms on the CPU). Not usable yet: our model must first be
converted to a `.hef` with Hailo's Dataflow Compiler (x86 Linux; WSL on the
laptop). Camera and all 76 tests fine after the reboot.

### 3.10g YOLO on the Hailo-8 (5 Nov 2026)

**Converted on the Ultralytics Platform** (web, no Hailo account or Linux
needed): `last.pt` of fold_flight08 uploaded, Export -> Hailo, Hailo-8, imgsz
224. Gives a folder (`last.hef`, `metadata.yaml`, `nms_config.json`) with the
box filtering (NMS) built in at score 0.25 / overlap 0.7. Kept in
`results/yolo/hailo_platform/last_hailo_model/`. It was calibrated on the
default COCO128 photos (no planes in them): no dataset was given.

`vision/learned.py` runs it straight through HailoRT (`python3-hailort` from
`hailo-all`): weights = the .hef or the export folder. No ultralytics or
PyTorch on the Pi. The board is opened when the detector is made (it takes
~80 ms; opening it at the first YOLO call put an 87 ms frame mid-flight).

**Speed on pi5:**

| | Per YOLO call |
|---|---|
| CPU, OpenCV, 224 px | 15.3 ms |
| Hailo-8 on the board (`hailortcli benchmark`) | 3.0 ms |
| Hailo-8 from Python (letterbox + send + NMS) | 4.5 ms |

**flight08 at 30 fps through `fly.py` (background YOLO):**

| | Frame -> DAC command mean / max | YOLO answers late (frames) | On plane / wrong |
|---|---|---|---|
| CPU YOLO | 9.2 / 22.4 ms | 1.0 (max 2) | 99.1% / 0 |
| Hailo YOLO | 9.0 / 22.8 ms | 1.0 (max 1) | 99.1% / 0 |
| CPU YOLO, live camera tracker running too (3.10f) | 19.6 / 41.2 ms | 3.9 (max 7) | 99.1% / 0 |
| Hailo YOLO, live camera tracker running too | 18.1 / 42.1 ms | **1.0 (max 1)** | 99.1% / 0 |

So with the board the answers are never late by more than a frame, even with
the Pi overloaded: the lateness problem of 3.10d/e is gone.

**But detection got worse** (flight08 held-out crops, threshold 0.25):

| Plane size | CPU (.onnx) | Hailo (COCO128 calibration) |
|---|---|---|
| 10-20 px | 101 / 207 | 70 / 207 |
| 20-40 px | 117 / 135 | 96 / 135 |
| 40+ px | 270 / 270 | 270 / 270 |
| false boxes on negatives | 0 / 402 | 0 / 402 |

Where both find the plane the boxes agree (centres 0.4 px apart, median),
but Hailo's scores are lower (0.63 vs 0.76 mean), so faint small planes fall
under 0.25. That's the 8-bit rounding set from photos with no planes in
them. **Next:** re-export calibrated on our own crops:
`results/yolo/hailo_calib_no_flight08.zip` (2273 train + 401 val crops from
the other flights; flight08 left out so this test stays fair), uploaded to
the Platform as a dataset and chosen as the export's `data`.

**The Platform's export dialog has no calibration setting** (only image size,
INT8, simplify, confidence, IoU, accelerator), so that wasn't possible. Tried
instead: the same model exported again with the board's cutoff at 0.10, to
pick our own cutoff afterwards. Found (flight08 held-out crops, each export
tested on its own; only one program can open the board at a time):

| Cutoff | Export 1 (cutoff 0.25): 10-20 px / 20-40 px | Export 2 (cutoff 0.10) | CPU .onnx |
|---|---|---|---|
| 0.10 | - | 36 / 77 | 109 / 127 (1 false box) |
| 0.15 | - | 31 / 69 | 105 / 126 |
| 0.20 | - | 26 / 65 | 102 / 120 |
| 0.25 | 70 / 96 | 20 / 58 | 101 / 117 |

(out of 207 / 135; 40+ px planes all found and 0 false boxes on negatives
in every Hailo case.) So the conversion **isn't repeatable**: the same model
with the same settings came out clearly worse the second time, and a lower
cutoff doesn't win the small planes back. The 8-bit rounding, set from
photos with no planes, is what loses faint small planes; it needs our own
crops for calibration. Two ways left: (1) train the model on the Platform on
the uploaded crop dataset and see whether its Hailo export then calibrates
on that (not documented; `metadata.yaml` `args.data` shows which was used);
(2) convert locally with Hailo's Dataflow Compiler (x86 Linux / WSL, free
Hailo account), passing our crops as `data`. Until then: Hailo export 1 is
the one to use, and the CPU .onnx finds more small planes.

**Then: trained on the Platform.** The crop dataset (flight08 left out)
uploaded as `plane-calib`, a fresh YOLO11n trained there with our recipe
(320 px, 40 epochs, `fliplr` 0, seed 0; the Platform chose batch 1024, we use
64; RTX PRO 6000, $0.07), its `best.pt` exported to Hailo-8 at 224 px. Its
`metadata.yaml` still says `data: coco128.yaml`: training on our data does
**not** make the export calibrate on it. Kept in
`results/yolo/hailo_platform3/best_hailo_model/`, the .pt and a CPU .onnx in
`results/yolo/platform_exp/`.

But this model converted much better. flight08 held-out crops, 0.25:

| Plane size | Our CPU .onnx | Hailo export 1 | Platform-trained, Hailo |
|---|---|---|---|
| 10-20 px | 101 / 207 | 70 | **117** |
| 20-40 px | 117 / 135 | 96 | **120** (1 box off the plane) |
| 40+ px | 270 / 270 | 270 | 270 |
| false boxes on negatives | 0 / 402 | 0 | 0 |

(Same at every cutoff 0.10-0.25.) Timing as before: answers always 1 frame
late, even with the Pi overloaded.

**flight08 tracking, 30 fps, background YOLO, on pi5** (on plane / wrong):

| Model | current colours | old saturation |
|---|---|---|
| none | 99.1% / 0 | 99.1% / 0 |
| our CPU .onnx | 99.1% / 0 | 99.1% / 0 |
| Hailo export 1 | 99.1% / 0 | - |
| Platform-trained, CPU .onnx | 97.0% / 5 | - |
| Platform-trained, Hailo | 97.0% / 5 | 97.0% / 5 |

The 5 wrong frames are the new *model*, not the conversion (same on the
CPU). Frames 211-217: the far plane (~12 px) passes just in front of the
edge of a yellow object; the new model still sees it (the old one sees
nothing there and motion carries the track) but its box stretches left over
the yellow edge (37x9 px instead of ~14x7), centred 12 px off, and the track
drifts 16-22 px before motion pulls it back at frame 218. Small (about 1 deg
at that range), but over the 10 px hit gate.

**Also fixed:** the first run on the board sets up buffers (~70 ms) and
stalled the frame loop the first time the plane was tracked (an 80 ms
frame). `_HailoRunner` now does one dummy run at start-up: max 24 ms.

**Decision:** YOLO stays **off** by default. For the Hailo board, use the
Platform-trained model (`hailo_platform3`): it finds the most small planes of
all and costs the tracker nothing; its one weakness on flight08 is the brief
pull towards a colourful object right next to a tiny plane. The real test is
live flights; more labelled flights would show whether that pull matters.

### 3.10h Converting for the Hailo-8 ourselves, calibrated on our crops (5 Nov 2026)

**Question:** if we convert the model to a `.hef` ourselves and calibrate the
8-bit rounding on our own plane crops instead of COCO photos, do the small
planes survive, and does the same model give the same answer when it is
converted twice?

**Setup:** Hailo's Dataflow Compiler 3.33.0 for Hailo-8
(`hailo_dataflow_compiler-3.33.0-py3-none-linux_x86_64.whl`, the version that
goes with the Pi's HailoRT 4.23) on an x86_64 Ubuntu 24.04 machine, CPU only.
It uses Python 3.12, in its own venv. Calibration crops:
`hailo_calib_no_flight08.zip` (no flight08, so flight08 stays a fair test).
Ultralytics' export by default uses the `val` split (401 crops). Hailo sets
the ranges from 64 of them, then fine-tunes on all 401. New script:
`tools/hailo_export.py`. Exports in `results/yolo/hailo_local/`, and each
one's `metadata.yaml` says `data: .../plane_calib/data_local.yaml`, not
`coco128.yaml`. Each took ~8.5 min (exp.pt) to ~33 min (last.pt) on the CPU.

**Install snags** (none needed sudo):
- Ultralytics 8.4.202 pulls in packages too new for the compiler, so they were
  pinned back: numpy 1.26.4, typing-extensions 4.12.2, torch 2.5.1 (CPU),
  opencv-python 4.11, onnxslim 0.1.82, sympy 1.13.1. The compiler also needs
  typeguard (4.3.0), which its wheel doesn't list.
- `pygraphviz` (only used to draw diagrams of the network) needs a sudo
  package to build. It was replaced by a 5-line stand-in inside the venv,
  which makes the compiler skip the diagrams.

**First try failed:** "Quantization failed in layer conv80 ... Desired shift
is 9.0, but op has only 8 data bits". conv80 is the "is there a plane here?"
score output on the coarsest grid (7 x 7 cells, meant for big objects). On
our crops it almost never fires, so the range measured from them is tiny,
and the scaling can't be done in 8 bits. COCO photos make it fire a bit,
which is probably why the Platform never hit this. **Fix:** the three score
outputs are sigmoids, so their range is always 0 to 1. Giving them that fixed
range (`force_range_out=[0, 1]`, steps of 0.004) avoids the problem. Every
other layer is still calibrated on our crops.

**flight08 held-out crops** (cutoff 0.25, found / total; 40+ px: 270 / 270 and
0 / 402 false boxes on negatives in every row. The box filter's cutoff is
built into the export at 0.25, so 0.10 gave the same counts):

| Model, conversion | 10-20 px (of 207) | 20-40 px (of 135) |
|---|---|---|
| fold_flight08 `last.pt`: CPU .onnx (no conversion) | 101 | 117 |
| same, Platform export 1 (COCO) | 70 | 96 |
| same, Platform export 2 (COCO) | 36 | 77 (cutoff 0.10) |
| **same, converted here** | **98** | **118** |
| Platform-trained `exp.pt`: CPU .onnx (no conversion) | 115 | 119 |
| same, Platform export (COCO, `hailo_platform3`) | 117 | 120 |
| **same, converted here, 1st** | **112** | **119** |
| **same, converted here, 2nd** | **112** | **119** |
| same, converted here, 3rd (`tools/hailo_export.py`) | 111 | 120 |

**Converted here, it loses almost nothing, and the result repeats.** Our
fold model keeps 98 of its 101 small planes (the Platform kept 70, then 36).
The Platform-trained model keeps 111-112 of 115. The three `.hef` files aren't
byte-identical (the fine-tuning step has some randomness), but they agree to
within one plane per size group (the Platform's two exports differed by 34). The Platform's 117 for `exp.pt` is slightly *above*
the unconverted model, which is rounding luck, not something it could repeat.

**flight08 tracking at 30 fps on pi5** (`fly.py` replay / `pi_yolo_bench.py
--thread`; on plane / wrong):

| Model | `fly.py` replay | bench, current colours | bench, old saturation |
|---|---|---|---|
| fold `last.pt`, converted here | 99.1% / 0 | 99.1% / 0 | 99.1% / 0 |
| `exp.pt`, converted here, 1st | 96.4% / 6 | 96.6% / 6 | 96.2% / 7 |
| `exp.pt`, converted here, 2nd | 96.4% / 6 | 96.6% / 6 | 95.7% / 8 |
| `exp.pt`, Platform (3.10g) | 96.9% / 5 | 97.0% / 5 | 97.0% / 5 |

The wrong frames are 213-218, the same yellow-object spot as in 3.10g: that's
the `exp.pt` model, not the conversion. Speed is the same for every export:
4.5 ms per call, tracker step 8.7-9.0 ms, 0 frames over 33 ms, every YOLO
answer exactly 1 frame late.

**Also fixed:** `pi_yolo_bench.py --part detector` crashed (segmentation fault)
on every Hailo model, the Platform's included. It never closed the
detector, and Python crashed at exit with the board still open, before
its printout reached the screen. It now closes it.

**Decision:** convert `.hef` files ourselves with `tools/hailo_export.py`
from now on, not on the Platform. The result is repeatable, it's known what
it was calibrated on, and it keeps what the model can do. Choosing *which
model* is now a model question, not luck in the conversion: the fold model
(98 small planes, 0 wrong frames on flight08) or the Platform-trained one
(112, but 6 wrong frames next to the yellow object). YOLO stays **off** by
default; `config/detector.json` is unchanged.

### 3.10i Roll from YOLO: a wing-pair model (5 Nov 2026, laptop GPU, first try)

**Question:** colour only gives roll when it sees both wings, which mostly
fails for far planes. Can a YOLO that finds each wing (two classes) give
roll there, and how accurate is it?

**Setup:** `tools/yolo_dataset.py --wings` labels the same crops (same seed)
with two boxes, 0 = left wing (pink) and 1 = right wing (teal), taken from the
wing labels. `--images-from results/yolo/data` reuses the crop images, so no
videos are needed; they are hard-linked, because ultralytics follows symlinks
and would read the old plane labels (a first run did exactly that and was
thrown away). `tools/yolo_train.py --wings` then trains YOLO11n with the same
recipe, flight08 fold only (2.5 min on the RTX 4060). Roll = angle of the
line between the two box centres, as colour and the labels define it.

**How it's scored** (`tools/yolo_roll_eval.py`, flight08 plane crops, which
the model never saw):
- *Has roll:* it gives a roll whose midpoint is on the plane.
- *Error vs labels:* the hand labels themselves are only good to a few
  degrees. Even close up, colour is 4 deg "off" while its jitter is 0.7 deg
  (3.1), so this column mostly measures the labels.
- *Rotation error:* each crop is also rotated by -30/-15/+15/+30 deg. The true
  roll changes by exactly that, so |measured change - true change| is a
  label-free measure of how well a method measures angles.

| Plane size | Colour: has roll | rotation err mean / median | Wing YOLO: has roll | rotation err | + trained with +-30 deg rotations: has roll | rotation err |
|---|---|---|---|---|---|---|
| 10-20 px | 36 / 207 | 3.1 / 2.3 | 52 | 15.5 / 14.9 | **82** | 7.1 / 4.7 |
| 20-40 px | 90 / 135 | 1.2 / 0.9 | 99 | 7.7 / 6.8 | 74 | 5.4 / 3.6 |
| 40+ px | 270 / 270 | 0.2 / 0.2 | 270 (594 / 1080 rotated) | 3.9 / 3.9 | 269 (1077 / 1080 rotated) | 0.8 / 0.6 |

(Error vs labels, rotation-trained model: 18 / 11 / 4 deg; colour 8 / 13 / 4.)

- **Without rotation training it can't really measure tilt.** The four
  training flights hardly bank: median |roll| 2-3 deg, and only 33 labelled
  frames over 20 deg (flight08 has 57). It finds the wings when level, but
  often misses them on a tilted crop, and is 4-15 deg out.
- **With rotation training it measures tilt, but colour is still better
  wherever colour works:** 0.8 vs 0.2 deg close up, 5 vs 1 deg at 20-40 px.
- **For far planes it doubles the coverage** (82 vs 36 of 207 small crops have
  a roll), at about 5 deg median (7 mean, with some big misses: max 79 deg).

**Decision:** not adopted; this is a first look. As a backup roll for far
planes, only where colour has none, it could be worth it. But the rotation
test flatters the rotation-trained model (it trained on rotated pictures
too), it's one fold, and it would need `vision/learned.py` to keep the class
of each box plus a Hailo export before the tracker could use it. The proper
check is a real clip of the plane held at known angles (a phone spirit-level
app on the wing) at about 3 / 8 / 15 m. The controller doesn't use roll yet
(`control/controller.py`), so nothing depends on this today.

### 3.10j Re-finding a lost plane with YOLO (5-6 Nov 2026, laptop GPU)

**Question:** once the track is dropped, only colour can start it again
(3.10e), so a far or faded plane is lost for good. Can YOLO find it again
near where it was last seen, and how often does that matter?

**Change** (tracker setting `reacquire_s`, default 0 = off; needs
`learned_weights`): after a drop, for `reacquire_s` seconds and while colour
finds nothing, YOLO looks in a window around the last good position plus
velocity x time. Two boxes in a row that agree restart the track. The window
grows by `reacquire_grow_px` (50) per second but stays under
`reacquire_widths` (12) x the plane's last width. YOLO sees the window shrunk
to 224 px, so a wide window makes a far plane too small to see: with the
first rule (growing 300 px/s up to 480 px) a 12 px plane became ~5 px, and
no far plane was ever found again. In background mode it uses the same
thread, and late boxes are moved on by the last velocity. With it off, the
tracker is unchanged (all tests; 4 new ones).

**How it was tested** (`tools/reacquire_test.py`; only flight08's video is on
this machine): the plane is made to vanish for 20 frames (longer than the
15-frame coast), at 14 points of the flight, each a full replay from the
start, using a "background plate" (per-pixel median of the clip, which has no
plane in it). Then it reappears, and we count frames until the tracker is on
it again. The flight08-fold model (never saw flight08), 224 px, in-line.

**Most losses aren't drops.**
- Hiding only the plane (`--hide-mode plane`): the tracker slides onto the
  plane's shadow and keeps "tracking" it, with no drop. Wrong-place frames
  after the plane comes back: 184 (current colours); with weak colours 332,
  or 210 with YOLO as a candidate while tracking.
- Hiding the whole picture (`--hide-mode frame`, like a camera dropout):
  still only 6 of 14 trials dropped. The swapped picture differs slightly
  from the live ones (people vanish), and motion grabs those blobs.
- Re-finding only acts after a real drop, so it can't help either case.

**Real drops** (whole picture hidden):

Frames from the plane reappearing until the tracker is on it again (0 wrong
frames in every case except those noted):

| Start frame | Plane | Current colours: colour only | + YOLO re-find | Weak colours: colour only | + YOLO re-find |
|---|---|---|---|---|---|
| 0 | 135 px | 2 | 2 | 2 (27 wrong) | 2 |
| 15 | 135 px | 2 | 1 | 2 (101 wrong) | 1 |
| 150 | 11 px | 19 | **10** | never | **10** |
| 194 | 14 px | never | never | never | never |
| 228 | 11 px | never | **20** | never | never |

(Start 262 left out: the plane leaves the picture, so there's nothing to find.
At 194, YOLO can't see the plane even with a perfect window centred on it:
it's the yellow-object spot of 3.10g. At 228 with weak colours, a fixed
160 px window found it after 17 frames in a separate try, and the width
rule didn't.) Over all 14 trials, including the ones that weren't drops:
back on the plane in 10 (colour only: 8); with weak colours in 7 (5).
Re-finding added no wrong-place frames anywhere. The wrong frames removed
with weak colours come from YOLO as a candidate while tracking (3.10),
not from re-finding.

**Decision:** keep it, **off**. It does what it should where it can: close up,
colour already finds the plane again in 1-2 frames, and far away it finds
2 of the 3 far planes it could have found (current colours), sooner or where colour never does, with no wrong frames. But on flight08 the common failure isn't a drop: when the
plane disappears, the tracker follows its shadow or other movement, which
gives wrong-place frames (the dangerous kind for the controller). That's
worth more attention than re-finding. Next idea to test: use YOLO as a check
while motion alone is holding the track. If YOLO keeps seeing nothing in the
window for several frames, stop trusting motion and drop the track, which
re-finding can then pick up. Only flight08 could be tested here (the other
videos are on the laptop), and on the Pi with the Hailo it is untested.

### 3.10k YOLO veto: dropping a track only motion is holding (6 Nov 2026, laptop GPU)

**Question:** 3.10j showed the dangerous failure: when the plane vanishes,
the tracker follows its shadow or other movement and reports the wrong
place. If YOLO keeps looking and seeing nothing there, can it tell the
tracker to let go, so re-finding can pick the plane up again?

**Change** (tracker setting `learned_veto_frames`, default 0 = off; needs
`learned_weights`): count the frames in a row where YOLO looked and found no
plane that fits, while only motion (or nothing) kept the track going. A
colour or YOLO fix sets the count back to 0. At `learned_veto_frames` the
track is dropped, and re-finding (if on) starts from the last colour or YOLO
fix, not from where motion wandered to. Only for planes at least
`learned_veto_min_width` (20) px wide: YOLO misses many smaller planes
(3.10f), and without this rule the veto dropped good far tracks on normal
flight (99.1% -> 72.2% with veto 5, 78.2% with veto 10; every drop at
<= 19 px). With it off, the tracker is unchanged (all tests; 4 new ones).

**How it was tested:** as 3.10j (`tools/reacquire_test.py`, flight08 only,
flight08-fold model, 224 px, in-line, re-finding on with `reacquire_s` 2),
plus a run with nothing hidden ("normal flight"). Results in
`results/yolo/veto_flight08_frame.txt` and `veto_flight08_plane.txt`.

| | Normal flight: on plane / wrong | Whole picture hidden: back on plane / wrong after | Only plane hidden: back on plane / wrong after |
|---|---|---|---|
| Current colours, colour only | 99.1% / 0 | 8 of 14 / 250 | 10 of 14 / 184 |
| + YOLO re-find | 99.1% / 0 | 10 of 14 / 177 | 10 of 14 / 184 |
| + re-find + veto 5 | 97.0% / 0 | 11 of 14 / **0** | 12 of 14 / **0** |
| + re-find + veto 10 | **99.1% / 0** | **12 of 14 / 0** | **12 of 14 / 7** |
| Weak colours, + YOLO re-find | 99.1% / 0 | - | 8 of 14 / 210 |
| Weak colours, + re-find + veto 10 | 84.6% / 0 | - | 7 of 14 / 159 |

- With the current colours, veto 10 removes almost all the wrong-place
  frames (250 -> 0 and 184 -> 7) and doesn't hurt normal flight. Veto 5
  also drops the real track sometimes on normal flight (97.0%).
- Where the plane is under 20 px (starts 135-262) the veto doesn't act, so
  those trials are the same as re-finding alone (the 7 wrong frames are at
  start 194, the 14 px yellow-object spot).
- With weak colours it's worse: after a veto drop, colour often can't start
  the track again, and the far plane stays lost (normal flight 84.6%, same
  for veto 5). It still leaves 159 wrong frames, because weak colour fixes
  keep resetting the count.

**Decision:** keep it, **off** (YOLO is off by default anyway). If YOLO is
switched on with the current colours, use `learned_veto_frames` 10 together
with `reacquire_s` 2: on flight08 that's the first setting that removes the
shadow-following without costing anything on normal flight. Not with weak
colours. Only flight08 was tested, in-line; on the Pi the YOLO answers are
1 frame late (3.10h) and only every other frame or so is fresh, so 10
"looked" frames take longer there. Test it on the other flights and on the
Pi with the Hailo before relying on it.

**On the Pi** (pi5, Hailo export of the same model, `fold08_a`, 224 px; YOLO
in its background thread and frames fed at their real times,
`reacquire_test.py --thread`; results in `results/yolo/pi_veto/`):

| Current colours | Normal flight | Whole picture hidden: back / wrong after | Only plane hidden: back / wrong after |
|---|---|---|---|
| colour only | 99.1% / 0 | 8 of 14 / 241 | 10 of 14 / 199 |
| + YOLO re-find | 99.1% / 0 | 8 of 14 / 241 | 10 of 14 / 233 |
| + re-find + veto 5 | 96.6% / 0 | 11 of 14 / **0** | 12 of 14 / **0** |
| + re-find + veto 10 | **99.1% / 0** | 11 of 14 / **0** | 12 of 14 / 40 |

- The veto works on the Pi too, but veto 10 is slower to let go there. The
  40 wrong frames are all one trial (start 90, a 39 px plane), which the
  laptop got right. On the Pi the answers come late and not every frame gets
  a fresh one, so 10 "looked and saw nothing" frames take longer in real time.
  Veto 5 has no wrong frames at all, but it still sometimes drops the real
  plane in normal flight (96.6%). Something in between, or a count in
  seconds instead of frames, is the next thing to try.
- Re-finding alone found none of the far planes here (8 of 14, same as
  colour only, in frame mode); on the laptop it found 2.
- Weak colours: the veto barely helps (199 wrong frames with veto 5 or 10,
  220 colour only).
- The Pi and the laptop decode the same video slightly differently (same
  OpenCV 5.0.0 and ffmpeg, but the colour conversion rounds differently on
  ARM: 96% of pixels differ by 1-2 levels, saturation by up to 17). That's
  enough to move the old, borderline saturation settings a lot: colour only,
  weak colours, normal flight is 99.1% / 0 on the Pi and 86.3% / 30 on the
  laptop. The current colours give the same normal-flight score on both.
  In flight the Pi reads the camera directly, so this only affects replays.

**Pi decision:** still off. Use `learned_veto_frames` 5-10 with
`reacquire_s` 2 if YOLO is switched on. Pick the exact number after a test
of the values in between (or a time-based count), and on other flights.

**Veto 6-8 on the Pi, then a fix to the width rule.** Vetoes of 6, 7 and 8
on the Pi (`results/yolo/pi_veto/veto678_*.txt`) didn't settle it either:
6 dropped the real plane in normal flight (97.0%), and 7 and 8 kept the
40 wrong frames at start 90. The normal-flight drop was at frame 136. There
the filter's width said 27 px, but the plane was ~19 px. The filter's width
only follows colour, so it was stale (from when the plane was closer) while
the learned detector held the track. Now `learned_veto_min_width` is
checked against the width colour or the learned detector measured last (new
test `test_veto_min_width_uses_the_newest_measured_width`, which the old rule
fails). All the tables above were made with the old rule.

With the newest-width rule (current colours; laptop
`results/yolo/surew_flight08_*.txt`, Pi `results/yolo/pi_veto/surew_*.txt`):

| | Normal flight | Whole picture hidden: back / wrong after | Only plane hidden: back / wrong after |
|---|---|---|---|
| Laptop, re-find only | 99.1% / 0 | 10 of 14 / 177 | 10 of 14 / 184 |
| Laptop, veto 5 or 10 | **99.1% / 0** | 12 of 14 / **0** | 11 of 14 / 75 |
| Pi, re-find only | 99.1% / 0 | 8 of 14 / 241 | 10 of 14 / 233 |
| Pi, veto 5, 6, 7 or 10 | **99.1% / 0** | 11 of 14 / **0** | 11 of 14 / 76 |

- No veto setting drops the real plane in normal flight any more, on either
  machine, and the frame count barely matters: 5, 6, 7 and 10 give the same
  results.
- The 75-76 wrong frames left are all in two trials with small planes,
  19 px (start 135) and 14 px (start 194). The veto now leaves those alone
  by design. The old rule only acted there by mistake (the stale width),
  which is the same mistake that dropped the real plane in normal flight.
- The Pi's 40 wrong frames at start 90 with veto 10 are gone too. The width
  rule can't change the count, so that was the real-time timing of the
  background thread; Pi runs aren't exactly repeatable.
- Weak colours (laptop): the veto now doesn't hurt normal flight (99.1%,
  was 84.6%) and cuts the wrong frames from 210 to 82 (veto 5) or 92 (10).

**Updated decision:** still off by default. If YOLO is switched on, use
`learned_veto_frames` 5 with `reacquire_s` 2, on the laptop and on the Pi.
Planes under 20 px that vanish can still leave the tracker on their shadow.

**The other labelled flights** (7 Nov; videos now on this machine). Each
flight was tested with a model trained without it (new fold models
`results/yolo/runs/fold_flight01/02/06/07`, trained here the same way as
flight08's: YOLO11n, 40 epochs, 320 px). Current colours, newest-width rule,
`reacquire_s` 2, laptop in-line. Results in `results/yolo/veto_<flight>_*.txt`.

| Flight | Normal flight (all three) | Whole picture hidden, wrong after: colour only / re-find / veto 5 | Only plane hidden, wrong after: colour only / re-find / veto 5 |
|---|---|---|---|
| flight02 | 99.2% / 0 | 143 / 143 / **0** (back in 9, 12, **14** of 15) | 123 / 123 / **0** (back in 11, 11, **14** of 15) |
| flight07 | 99.1% / 0 | 8 / 8 / **0** | 56 / 56 / **0** |
| flight01 | 99.5% / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| flight06 | 97.8% / 0 | 0 / 0 / 0 | 12 / 12 / **0** |

- On flight02 and flight07 (the plane flies across the picture, like
  flight08) the veto removes every wrong-place frame, and on flight02 it
  also gets the plane back in more trials.
- In flight01 and flight06 the plane hardly moves in the picture (under
  30 px), so the background plate still has the plane in it, and "hiding"
  it doesn't really hide it. Those two show only that nothing gets worse.
- Normal flight is the same with and without the veto on all four.

So, across flight02, 07 and 08, veto 5 with re-finding removes the
wrong-place frames whenever the plane is at least 20 px wide, and never
costs normal-flight tracking. Not yet tested on the Pi for these flights.

### 3.11 Colours for three kinds of light, a plane checker and a faster search (13 Nov 2026)

**Why.** The venue's light changes through the day: daylight from the glass
roof, dim dusk, then the hall's lamps at night. One colour file can't suit all
three, and the 13 Nov flights showed two other problems: the tracker sometimes
locked onto posters/lettering/people in the plane's colours, and while
waiting for the plane the whole-picture search took ~27-30 ms on the Pi (36-40
wing-coloured blobs per frame), so frames queued and picture-to-DAC reached
62-72 ms.

**Data.** Every plane-2 recording on pi5 (57 videos, 26 Oct - 13 Nov), grouped
by the camera settings saved with each one:

| Group | Rule | Videos |
|---|---|---|
| daylight | gain 2.59 and median brightness >= 108, plus 26 Oct | 26 |
| lowlight | gain 2.59 and median brightness < 108 (13 Nov ~16:20-17:05) | 11 |
| artificial | gain >= 10 (7 Nov evening, 13 Nov after 17:13) | 20 |

No hand labels: "true" plane paths are fast, straight moving-colour trails,
each checked by eye (21 flights). Frames with no plane give the not-plane
examples.

**Measure.** A tracker replay over every video of a group:
*found* = a checked flight where the tracker follows the plane by colour for
3 frames in a row; *wrong-follows* = 3+ colour frames in a row on something
away from a checked path. Every wrong-follow was then looked at:

- Almost all were **the real plane** where no path had been checked: held in
  a hand before a throw (walk01, fly_164214), parked or rolling on the runway
  (all of 7 Nov), flying high or lying on the floor after landing
  (fly_161917, fly_165314). The coordinate-descent colour tuning (scored on
  this) had therefore been pushed too strict: e.g. the artificial file needed
  green brightness >= 145 while the green wing measured ~100 under the lamps.
- So the final comparison counts a wrong-follow only if the plane checker
  (below) also says it isn't the plane, and the rest were looked at by eye.
  With the chosen files no real wrong-follow (poster, person) was left.

**Results** (found / checked flights; the "wrong" column is real ones, after
looking):

| Light | Old `detector_bright.json` | `detector_plane2.json` | Chosen file | Chosen |
|---|---|---|---|---|
| daylight (10) | 8, 2 flagged | 8, **28 wrong** ("CAMPUS CENTRE" lettering, glass doors) | `detector_daylight.json` | **8, 0 wrong** |
| lowlight (6) | 3 | 2 | `detector_lowlight.json` | **4, 0 wrong** |
| artificial (5) | 3 | 3, 32 flagged (not all looked at) | `detector_artificial.json` | **4, 0 wrong** |

`detector_bright.json` is the colour file the 13 Nov flights used (kept on
the Pi, not in git): pink hue 150-176, saturation >= 70, brightness >= 110;
green hue 48-92, saturation >= 60, brightness >= 125; `sep_ratio_hi` 2.0.

What changed in each (vs `detector_bright.json`):

- **daylight**: higher saturation needed for both wings (pink 120, green
  110) and a slightly lower brightness limit (90 / 110): fewer blobs from the
  pale, sunlit hall, same flights found, faster search.
- **lowlight**: lower brightness and saturation limits (pink v 70 s 70,
  green v 60): the wings are dim. The tuned file had *raised* the pink limit
  to 130 and found only 1 of 6.
- **artificial**: green brightness down to 85 (the lamps make the green
  wing ~100), wider pink hue 140-178 and saturation 40: the runway runs of
  fly_220756/220859 had no green wing found at all before.

The flights still missed are a small, motion-blurred plane seen edge-on
(fly_160533, fly_163357): the wing colours smear into the background.

**Plane checker** (`vision/verifier.py`, `--verify`). A tiny YOLO11n
classifier (96 px) that looks at each colour wing pair and says plane / not
plane: YOLO used as a *checker* of colour, not as the tracker. Trained on
crops of the colour detector's own candidates (705 plane, 4032 not plane,
all three lights), then again with 873 runway crops added. Held out
(whole videos the model never saw, incl. three runway videos):

| Checker | Planes accepted | Planes on the runway accepted | Not-planes rejected |
|---|---|---|---|
| first version | 72.4% (205/283) | 63.0% (97/154) | 99.0% (1232/1245) |
| with runway crops | **93.3%** (264/283) | **99.4%** (153/154) | 98.1% (1221/1245) |

The model used (`plane_checker.*`) is the second one trained on everything.
On the Pi's Hailo-8 it takes 0.9 ms per pair (`plane_checker.hef`, compiled by
`tools/hailo_export_checker.py`, calibrated on our crops). Findings:

- On a real plane it scores ~1.0; it rejects the posters and lettering.
- The first version didn't know the plane sitting or rolling on the runway
  (it was trained on flying planes) and scored it 0.0-0.4, so it would
  have blocked a runway take-off: fixed by adding 873 runway crops from the
  7 Nov videos (checked by eye), table above.
- If the colour detector pairs the pink wing with the wrong green (a "plane"
  300 px wide), the crop is mostly background and the checker rejects it.
- On these recordings it didn't change how many flights were found or
  remove real mistakes (the chosen colour files make none here). It's a
  safety net for a new place or new posters, off by default.

**Scenery mask** (`--static-mask S`). Colour pairs that stay in one spot for
S seconds are skipped while searching. First version also masked during
tracking: that lost the plane whenever it flew straight away from the camera
(it hardly moves in the picture) - low-light found flights fell 4 -> 1. Now:
search only, never drops a plane being tracked, and for its first S seconds it
only learns the scene. So the plane must be out of view at the start:
**throw-in launches only** (`fly.py` turns it off for the others).

**Faster search** (`--search-scale 0.25`): while waiting, the whole picture
is searched at quarter size instead of half. On the Pi, replaying recorded
flights at the camera's size and real speed (`fly.py --video ... --pace`),
with the final colour files:

| Clip (light, launch) | Colour only: tracker / picture-to-DAC mean | + `--verify` `--search-scale 0.25` (+ `--static-mask 1` on throw-in) |
|---|---|---|
| fly_164214 (low light, plane held in a hand) | 14.0 / 15.4 ms | 16.8 / 18.3 ms (19.4 / 20.9 with the mask) |
| fly_171316 (artificial, throw-in) | 13.7 / 15.8 ms | 14.0 / 16.1 ms |
| fly_155638 (daylight, throw-in) | 16.8 / 20.1 ms | 12.3 / 15.6 ms |
| fly_220859 (artificial, runway roll) | 10.2 / 13.0 ms | 12.3 / 15.1 ms |

The checker itself is ~1 ms on the Hailo, but cutting out a big close-up
crop took ~12 ms on the Pi's CPU: the crop now pads only its own window and
shrinks big crops in two steps (same pixels for normal sizes, scores within
0.03 for close-ups). On its own, `--verify` can make the tracker search more
(it rejects odd pairs, e.g. a plane held in a hand: 14 -> 29 ms on fly_164214),
so use it together with `--search-scale 0.25`.
(Loading the checker mid-run first stalled one frame ~100 ms; it now loads
when the tracker starts.)

**Choosing the file at the venue.** `pi/pick_config.py` looks at the live
camera for 3 s with the plane out of view (and, with `--with-plane`, 4 s with
it held in view), says which light it looks like (camera gain, colour gains,
brightness), counts false planes for each file and recommends one. It also
warns when the picture is far too bright or dark for the locked camera
settings (redo `record.py check`).

Data, scripts' outputs: `results/lighting/` (test sets, replays, cfg/),
`results/verifier/` (crops, runs, models).

### 3.12 Far planes: look at the window at full size (14 Nov 2026)

**Question.** Does the tracker still find the plane when it is far away?

**On the recordings** (463 checked plane positions, each frame on its own,
widths in camera pixels, 2304 across):

| Plane width | Frames | Waiting, quarter size | Waiting, half size | Following (window, half size) | Checker keeps |
|---|---|---|---|---|---|
| under 30 | 12 | 0% | 0% | 0% | - |
| 30-45 | 18 | 17% | 17% | 22% | 100% |
| 45-60 | 22 | 9% | 14% | 27% | 100% |
| 60-90 | 113 | 36% | 36% | 43% | 100% |
| 90-130 | 148 | 61% | 63% | 66% | 100% |
| over 130 | 150 | 69% | 70% | 69% | 99% |

Colour finding fails on far planes, as it did before 3.11: at half size
(`process_scale` 0.5) a far wing is a pixel or two and mixes with the
background. The quarter-size search costs little here (45-60 px: 14 -> 9%).

**Full size inside the window.** The live camera gives full-size frames, but
36 of 40 recordings are half size (`fly.py --save-video`), so they can't test
it. Instead, 32 close-up frames from the 4 full-size clips (walk01/02,
paper01, colour01) were shrunk 2-8x so the plane looked far, then searched
in the tracker's window at half and at full size:

| Plane width | Sharp: half / full size | Slightly blurred (sigma 1): half / full size |
|---|---|---|
| under 15 | 0% / 13% | 0% / 0% |
| 15-22 | 9% / 36% | 0% / 0% |
| 22-30 | 17% / 59% | 0% / 0% |
| 30-45 | 37% / 76% | 3% / 13% |
| 45-60 | 40% / 87% | 13% / 33% |
| 60-90 | 55% / 64% | 27% / 55% |

Full size about doubles how often a far plane is found; below ~30 px it only
helps if the plane is sharp. Shrinking makes a sharper plane than a real far
one, so real results lie between the two columns. Cost on the Pi (colour
only, one window): 120 px window 0.15 -> 0.27 ms, 200 px 0.25 -> 0.57 ms.

**Added** `tracker.full_size_below` (`--full-size-below 60`, off by default):
while following a plane narrower than that, the window is searched at full
size. Still to do: a full-size `record.py` clip of the plane far away, to
measure it on real pictures.

**Speed on the Pi with the 3.13 settings** (14 Nov, pi5, paced `fly.py`
replays, `--search-scale 0.25 --verify` (Hailo) `--motion-leash 8
--colour-rescue`; tracker ms on tracked frames only, by plane width;
fly_171316 / fly_164214):

| `--full-size-below` | under 60 px | 60-120 px | over 120 px | 95% of tracked frames |
|---|---|---|---|---|
| 0 (off) | 10.0 | 11.0 | 12.8 / 19.5 | 13.5 / 28.4 |
| 60 | 11.0 | 11.0 | 12.8 / 19.5 | 13.8 / 28.6 |
| 120 | 11.1 | 12.2 | 12.7 / 19.4 | 17.6 / 28.5 |
| 9999 (always) | 11.1 | 11.8 | 14.3 / **25.5** | 16.6 / **37.9** |

60 and 120 cost about 1 ms on the frames they apply to; picture-to-DAC
stayed 16.6 / 23.2 ms mean. Always full size puts the slowest close-plane
frames over the 33 ms budget (fly_164214, plane held close to the camera),
for no gain since a close plane is found at half size: don't. The
recordings are half size scaled up, so real full-size frames (more fine
detail, maybe more blobs) may cost a little more; only 21 frames were
60-120 px. Speed only, not accuracy. Suggested for the next flight:
`--full-size-below 120` (also covers the edge-on plane, 70-130 px wide
with thin wings, 3.13).

**Saving whole full-size pictures** (`fly.py --save-frames N`, 15 Nov). The
patches only cover the plane while it is tracked; the first lock-on and the
frames after a loss need the whole picture. Full-size video is too slow
(software H.264, README "Recording the flight"), so instead every N-th frame
is saved as a JPEG in a background thread (~16-17 ms CPU each at 2304x1296;
every frame would be ~half a core). On pi5, 3.13 settings +
`--full-size-below 120`:

| | Replay fly_164214 (paced): tracker / camera-to-DAC | Live camera dry run, with `--save-video --save-patches`: tracker / camera-to-DAC | Saved, dropped | Size |
|---|---|---|---|---|
| none | 22.6 / 23.3 ms | 13.2 / 40.7 ms | - | - |
| N = 3 | 22.8 / 23.5 ms | 13.1 / 41.9 ms | all, 0 | ~3 MB/s |
| N = 2 | 23.0 / 23.7 ms | 13.3 / 41.5 ms | all, 0 | ~5 MB/s |
| N = 1 | 23.3 / 24.0 ms | 13.3 / 41.5 ms | all, 0 | ~9 MB/s |

(The live run's camera-to-DAC includes the camera's own pipeline, so it is
higher than a replay's; compare rows, not columns. Live frames ~0.3 MB.)
Even every frame kept up with no drops, but the live run had no plane in
view (the tracker only searched) and a replay's frames are smoother than real
ones, so the margin while tracking a real plane is not measured. Default
suggestion: `--save-frames 3`. Recordings moved to
`~/recordings/dryrun_timing_15nov/` on pi5.

### 3.13 Losing the plane in turns, and motion wandering off (14 Nov 2026)

**Question.** Why are long flights lost, and why does motion lock onto other
things? Can YOLO help?

**Where flights are lost.** Along the 21 checked flights the pattern was the
same: colour, then a few motion frames, then the tracker only guesses and
drops the plane. Looking at those frames (fly_171316 192-208, fly_155208): the
plane is still 100-150 px wide with both wings plainly coloured, but it is
banking into a turn. Colour still finds the pair in most frames; the tracker
ignores it because the straight-line prediction (pulled further off by a
motion blob or two) is outside the gate. So it is the tracker, not the colour
finder, and not distance.

**Motion's wrong locks.** Every place the tracker held something away from
the checked paths for 10+ frames was looked at. Colour: all 21 were the real
plane (parked on the runway, on the floor after landing). Motion: ~17 of 19
were wrong - floor glare, walls, a door, a person's shirt - mostly after the
plane had landed or left the picture.

**Tried** (each alone, all 57 videos, colour file + checker + search 0.25 as
the base; "wrong motion runs" = 10+ frames held by motion or a single wing
away from any possible plane):

| Option | On the plane (checked paths) | far <60 px | 60-100 px | Wrong motion runs | Motion frames off the plane |
|---|---|---|---|---|---|
| base | 46% | 25% | 40% | 18 | 987 |
| motion leash 8 frames | 48% | 30% | 44% | **3** | 178 |
| leash 5 / 12 frames | 45% / 46% | 23% / 23% | 34% / 40% | 2 / 7 | 146 / 265 |
| YOLO checker on motion blobs | 46% | 25% | 40% | 17 | 644 |
| motion blob must hold some wing colour | 50% | 38% | 43% | 18 | 826 |
| colour rescue (wider look, checker-approved) | **56%** | 38% | **56%** | 20 | 976 |
| duller colours when small (3b) | 48% | 25% | 42% | 15 | 817 |
| one wing is enough when far (3c) | 47% | 30% | 40% | 23 | 1015 |
| guess longer when far (3d) | 46% | 25% | 40% | 18 | 987 |
| full size when small (3.12) | 46% | 25% | 40% | 18 | 971 |
| **leash 8 + rescue** | **56%** | 38% | 56% | **5** | 213 |
| leash + rescue + wing colour on motion | 57% | 39% | 55% | 4 | 200 |

- **Motion leash** (`--motion-leash 8`): motion may hold the track for at most
  8 frames after colour last saw the plane. Cuts motion's wrong runs 18 -> 3
  and helps a little. 5 frames loses the plane more; 12 lets more wrong runs
  through.
- **Colour rescue** (`--colour-rescue`, needs `--verify`): on a frame where
  only motion or nothing held the track, look in a square 4x the plane's width
  each way (200-450 px) for a colour pair the plane checker accepts, and jump
  to it. Follows sharp turns: on-the-plane 46% -> 56%. Its one new colour lock
  in all the videos was the real plane, far away, on a flight nobody had
  checked.
- **YOLO on motion** (the checker on motion blobs) removes a third of motion's
  wrong frames but not the runs, and adds nothing once the leash is on. YOLO
  helps more as the checker of the rescue's colour pairs.
- One wing (3c) made more wrong locks, guessing longer (3d) changed nothing
  (the track is dropped for being unsure, `max_pos_std`, before `max_coast`),
  duller colours (3b) and the wing-colour test on motion helped little on top.
- Full size for far planes (3.12) can't be scored on these recordings (36 of
  40 are half size); `--save-patches` records what is needed.
- None changed how many flights were first caught (13/21 here): the misses are
  the small edge-on blurred plane before it is ever locked.
- Not fixed by rescue (fly_155208, fly_155638, fly_155936): the plane flies
  at the camera's height, so its wings are seen edge-on as 2-3 px lines; at
  half size only the upturned wingtips survive (~10 px blobs ~80 px apart,
  separation 6-10x their length, rule max 2), so no pair is formed; then it
  rolls past vertical and crashes. Letting the rescue pair such wingtips
  (separation up to 12x, pair 0.65-1.5x the plane's width, checker-approved)
  held fly_155638 by colour throughout but jumped onto wrong pairs in
  fly_163357 and lost fly_155936 sooner: not kept. Full-size pictures
  (`--save-patches`) should show the thin wings; test on those.
- Turn-aware prediction (tried on a branch, not kept). The filter predicts
  a straight line; three ways of predicting turns were added on top of
  leash + rescue and replayed on all 57 videos: "roll" (turn the velocity by
  0.016 rad/s per degree of roll, fitted on the recordings), "rate" (keep
  turning at the recently measured rate) and "boost" (straight, but up to 3x
  the allowed acceleration while banked). On the plane 55-56% for all three
  vs 56%, wrong motion runs 3-4 vs 5 (noise), far planes unchanged. Why: roll
  only weakly predicts how the path bends in the picture (correlation
  0.2-0.3, 97 flying frames; the bend also depends on whether the plane
  flies away, across or towards the camera), and predicting 6 frames ahead
  all models missed by the same ~25 px median - the pair position jitters by
  ~10 px, more than the curve over a few frames. Colour rescue already
  catches the plane after the straight-line guess fails in a turn.
- Kalman noise re-checked on plane 2 (the 3.4 values came from flight02):
  16 combinations replayed on all 57 videos with leash + rescue - `accel_px`
  600 / 1200 / 2000 / 3000, `colour_pos_px` 1.5 / 4 / 8, `motion_pos_px`
  4 / 8, `gate` 9.21 / 16. All within 53.5-57.1% on the plane (current
  55.8%; best, motion 8 + gate 16, 57.1% = ~7 of 527 frames), far planes and
  wrong motion runs unchanged. Colour trust made no difference; only
  `accel_px` 600 was clearly worse (low light 27% -> 21-23%). Kept as is: the
  plane is lost where colour stops seeing it, which no filter setting fixes.

**Tracker options** (both off by default): `tracker.motion_leash` (8) and
`tracker.colour_rescue` (true, with `rescue_widths` 4, `rescue_min_px` 200,
`rescue_max_px` 450). The tracker's own versions replayed the same as the
experiment (56%, 5 wrong runs). On the Pi (paced replays with checker and
search 0.25): fly_164214 tracker 18.5 -> 22.5 ms/frame (95%: 27.4 -> 26.0),
picture-to-DAC 19.2 -> 23.2 ms; fly_171316 13.8 -> 15.1 ms (95% unchanged).

**Full-size patches** (`fly.py --save-patches`): saves a full-size square
around the plane each frame it is tracked, so far planes can be measured
properly next time (+0.3 ms on the Pi, ~14 MB per 20 s).

### 3.14 How close the Kalman filter is to the hand labels (16 Nov 2026)

**Question.** While the tracker is following the plane, how far is the
filter's position from the truth, and does it know how unsure it is?

**Method.** The only hand-labelled flights are plane 1's flight02/06/07/08
(both wings boxed; truth = midpoint of the two wing boxes, `scoring.py`).
Each was replayed through the current tracker (`config/detector.json`,
default settings), logging on every tracked, labelled frame: the measurement
used, the filter's prediction (before that frame's update), the estimate
(after), and the filter's 1-std position uncertainty. 779 frames, all on the
plane. (Plane 2 has no hand labels; its checked paths come from the detector,
so they can't test it.)

**Error vs the labels (px):**

| Cue that frame | Measurement | Prediction | Estimate |
|---|---|---|---|
| colour (576) | median 7.8, 95% 11.5 | 7.8, 11.5 | 7.8, 11.5 |
| motion (203) | 2.7, 6.5 | 3.4, 8.0 | 2.9, 7.3 |

(Motion looks better only because it was mostly used on small, far planes.)

**Most of colour's error is a fixed offset**, not noise: per flight and size,
the mean (estimate - label) offset vs the scatter left after removing it:

| Plane width | Offset | Scatter left (median) |
|---|---|---|
| under 40 px | 1-2 px | 1.8-3.1 px |
| 40-80 px | 3-5 px | 0.5-1.6 px |
| 80-140 px | 7-9 px | 0.3-1.6 px |
| over 140 px (parked) | 11 px | 0.2 px |

The offset (~6-8% of the width, same direction throughout a flight) is the
difference between the labels' centre (middle of the two wing boxes) and
colour's (middle of the pink and green patches). The raw detector has the
same offset, so the filter neither adds it nor can remove it; for aiming it
shifts the aim point by a constant few % of the span.

- **Filter vs raw measurement.** With colour the estimate is almost exactly
  the measurement: colour is precise, so the gain is near 1. With motion it
  smooths a little (2.9 vs 2.7 px median).
- **Prediction** one frame ahead is only ~0.5-1 px worse than measuring.
  That is what makes the small search window and the gate work.
- **Does it know how unsure it is?** Fraction of errors within the filter's
  own 1 / 2 std (ideal 68% / 95%): prediction (median 4.5 px) 68% / 98%;
  after a motion update (3.0 px) 74% / 97%; after a colour update (4.2 px)
  43% / 83%. Colour only looks overconfident because of the offset. Without
  it, the real scatter (0.2-3 px) is below the claimed 4.2 px, so it is
  slightly under-confident, which only keeps the window a little larger.
- **Roll** when reported: median 1.6 deg, mean 4.4, 95% 17 (the misses are
  just after the wings stop being seen and roll is extrapolated).

**Limits.** Plane 1, October, mostly slow and gentle flights; flight02 is the
one the filter was tuned on. Only frames the tracker held are measured
(e.g. flight08's lost far section is not). The labels themselves are good to
a pixel or two. **Conclusion:** while it has the plane, the filter is
accurate to a few px. Losses come from colour not seeing the plane (3.13),
not from the filter.

### 3.15 Bright daylight at the venue, camera on the floor (16 Nov 2026)

**Problem.** At the venue (bright daylight from the roof, `record.py check`
gain 4.8-7.1) `pick_config.py --with-plane` found the plane in 6-8/41 frames,
then 0/41. Two causes, found on a 5 s clip of the plane held still:
- **The plane checker** rejected it (scores 0.03-0.18, needs 0.5). Its runway
  crops were all from the 7 Nov evening under the lamps. Not the picture size
  (half size / blur: 0.13) or crop size (0.00-0.08). The same checker scores
  the parked plane in fly_220859 / 220756 1.00.
- **The colours.** Far away the green wing looks pale (saturation ~46 vs ~92
  close, the files need >= 60) and the pale grey-green floor (hue 53-64,
  saturation 19-27, brightness 180-210) is almost the same colour; allowing
  paler green merged wing and floor into one blob and lost even close planes.
  The daylight file also misses today's pink (only a 6 px scrap).
  Full-size search did not help on these clips.

**Data** (`data/venue_16nov/`, full size, locked camera): the plane parked on
the floor at 11 spots, 2-15 m, straight, turned 45/90 deg, one facing the
camera (`spot01-10`, `floor01`, `held01`; positions in
`plane_positions.json`).

**Colours: `config/detector_daylight2.json`.** ~9,000 combinations of the
colour limits and pairing rules scored on the clips (plane found near its
spot / pairs anywhere else). Kept: green hue 63-92, brightness >= 160,
saturation >= 55 (only bright green, clear of the floor); pink hue 140-178,
saturation >= 40, brightness >= 140; pairs up to 2.5 wing-lengths apart
(far away the green shows mostly as its upturned winglet) and size ratio up
to 15. Plane found (frames, half and quarter size alike):

| Clip | artificial (best old file) | daylight2 |
|---|---|---|
| close spots 05, 06, 09, 10, floor01 | all | all |
| spot01 (~8-9 m) | 2/30 | 30/30 |
| spot03 (~15 m) | 0/30 | 30/30 |
| spot04 (5-6 m, turned) | 2/30 | 30/30 |
| spot07 (facing the camera) | 0 | 0 |
| pairs elsewhere in the clips | 3 | 0 |

Facing the camera green is left of pink, which the pairing rule rejects.
On the first 40 frames of 24 older recordings daylight2 made pairs in 15/121
vs 27/121 for artificial (some of those frames show the plane). Added to
`pick_config.py`'s choices.

**Plane checker v3.** New tool `tools/checker_train.py`: crops of the colour
candidates near the known spot = plane (1,011), others plus random crops of
the scene (floor, pillars, posters, people) = not plane (871); the random
crops are needed because this hall has almost nothing else pink or green.
Same training settings as 3.11. Held-out test (spots 03, 06, 09 never seen):

| Test crops | v2 (in use) | v3 trained without those spots |
|---|---|---|
| today's plane accepted | 57.7% (169/293) | 99.3% (291/293) |
| today's not-plane rejected | 64.2% (138/215) | 100% (215/215) |
| older test set: plane accepted | 93.3% | 93.3% |
| older test set: not-plane rejected | 98.1% | 97.8% |
| older runway test: plane accepted | 99.4% | 100% |

The final v3 is trained on all of it (`plane_checker.*`; v2 kept as
`plane_checker_v2.*`), compiled for the Hailo (2.5 MB, calibrated on old +
new crops). With daylight2 at quarter size it keeps the plane in every
frame of every clip but spot07 and passes nothing else (v2: 0/43 on floor01,
0/21 on spot05 and spot09). **Not yet tested** with the plane flying, nor on
the Pi (it was unreachable); the .hef's 8-bit version is only tested by the
compile.

### 3.16 Keeping the wing pair in a bank, and holding width while coasting (16 Nov 2026)

**Problem** (venue flights fly_182024, fly_182709, fly_183214, evening lamps,
`detector_artificial.json`). As soon as the plane banks the tracker loses the
wing pair, so roll is never reported in a turn and the guidance bank limit
can't act. On the full-size saved frames: first only the upturned wingtips
show (blobs 8-13 px long, 67-91 px apart: separation 6-12x their length, the
file allows 1.6); then the line between the wings passes 75 deg
(`max_roll_deg`) and vertical (the left wing ends up right of the right one).
Second, while nothing measured the width (motion or coasting) it ran on at
its last rate: fly_182024 120 -> 16 px in 15 frames, so the next colour pair
was judged against a far-too-small width and range-from-width jumped.

**Added** (both off by default; settings in `vision/tracker.py`):
- `tracker.bank_pairs` (`--bank-pairs`): when no ordinary pair fits while
  following the plane, pairs with separation up to 12x blob length, roll up
  to 120 deg and size ratio up to 12 are looked at in the search window. One
  is used only if: inside the gate and within 1.5 widths of the prediction;
  its span (separation + blob length) 0.4-2.5x the width colour last
  measured; a pair too far apart for the rules must be two short tips (each
  blob <= 0.6x the separation, >= 10 px); its roll within 10 deg + 300 deg/s
  x (time since the last pair) of that pair's roll, or, while roll is
  unknown, no steeper than 45 deg; the plane checker accepts it (crop =
  span). It measures position and roll, not width; with the option on, an
  ordinary pair steeper than 45 deg doesn't measure width either (its box
  shrinks with the bank). `--bank-rescue` lets the colour rescue take them too.
- `tracker.width_hold` (`--width-hold`): on frames that don't measure width,
  the width stays where it was.

The roll-rate, tip and unknown-roll tests were added after replays showed
wrong pairs: a chain of whole-wing + scenery pairs "rolling" 15-30 deg a frame
(fly_163211, low-light green scenery), a wing paired with something 130 px
above it at -74 deg (walk01), roll swinging +25..+76 on a level plane
(fly_165839, first version with a 60 deg jump limit).

**Banked frames** (full-size JPEGs, every 3rd frame, tracker run on them at
10 fps with the flight's flags):

| Frame | True bank | Flight flags | + `--bank-pairs --width-hold` |
|---|---|---|---|
| fly_182024 174 | -10 | motion, no roll | pair, -10 (filter -9) |
| 177 | | motion, no roll | pair, -21 |
| 180 | -44 | coasting | pair, -44 (filter -42) |
| 183 | | coasting | pair, -67 |
| 186 | -82 | coasting | pair, -82 (filter -83) |
| 189 | past vertical | lost | pair, -97 (reported -90: `max_roll`) |
| 192 | | lost | pair, -104 (reported -90) |
| fly_182709 111 | -12 | pair, no roll yet | pair, -13 |
| 114 | | motion | pair, -24 |
| 117 | -50 | motion | pair, -50 (filter -47) |
| 120 | | coasting | pair, -73 |
| 123 | -95 | coasting | coasting (checker rejects, 0.04) |

12 of 13 banked frames give a pair (0 before), roll within 3 deg of the
listed truth. Width stays 86 / 87 px instead of falling to 4.

**Replays** (videos scaled to 2304x1296; the older recordings with their
light's colour file + checker + search 0.25 + leash 8 + rescue, today's with
the flight's flags). The checked paths used in 3.13 were no longer available,
so options were compared with the same replay without them, and every place
they differ by more than 30 px or in tracked / not tracked was looked at by
eye:

| | gained frames | lost frames | moved | banked-pair frames | extra roll frames |
|---|---|---|---|---|---|
| 57 old videos, `--width-hold` | 61 | 24 | 92 | - | 32 |
| `--bank-pairs` | 81 | 81 | 139 | 171 | 48 |
| **`--bank-pairs --width-hold`** | **192** | **10** | 158 | 244 | 233 |
| + `--bank-rescue` | 217 | 20 | 184 | 307 | 225 |
| today's 4 flights, `--width-hold` | 3 | 0 | 8 | - | 0 |
| **`--bank-pairs --width-hold`** | **58** | **0** | 38 | 43 | 72 |

With both, every changed stretch looked at was the plane (banking, crashing,
far away, or on the floor after landing): fly_155208 rolling -36 -> -90 into
the crash, fly_155936 banking +30/+40, fly_173402 / fly_160533 / fly_165314
on the floor, fly_221925 followed far for 90 more frames. The 10 lost frames
are coasting frames at the end of tracks (walk01, fly_163211 where the old
run followed motion off the plane). `--bank-pairs` alone is worse: width
still collapses while coasting, which then fails the rescue's width test
(fly_173402 lost the plane). Default settings replay identically (all 61
videos byte-identical).

**Use:** `--bank-pairs --width-hold` together. `--bank-rescue` adds a little
and moves the track more: not recommended until checked on more flights
(3.13's wingtip rescue made wrong locks).

### 3.17 Plane checker v4: the plane flying in the evening (16 Nov 2026)

**Problem.** Checker v3 (3.15) was trained on the plane parked on the floor
in daylight and on older flights; it had never seen today's evening
flights under the lamps: the plane small and far, banked, from below, in
the shade of the upper floors, with crowds behind. A tracker change
(another branch) will soon ask the checker about banked wing pairs that are
further apart than normal, so it must say "plane" for those.

**Data** (`data/venue_16nov/`): the four guided flights `flights/fly_181924,
182024, 182709, 183214` (full-size frames every 3rd frame in
`fly_*_frames/`, which is what the live checker sees) and the six manual
flights `manual/manual01-06.mp4` (full size). Plane positions per frame,
x, y and width (full-size px), are in
`results/verifier/venue16_flying_positions.json` (data/ left as recorded):
- Proposals: the flight log's tracker positions (fly_181924, plane held
  in a hand close to the camera), wing pairs from a dim-colour version of
  the lamp file (the plane high up in the shade has pink brightness 55-80,
  below the file's 90) linked into tracks after dropping pairs that stay
  in one place (posters, chairs), and a small colour + motion follower to
  extend a track into frames the pairing missed (banked frames, e.g.
  fly_182024 177-195 and fly_182709 114-126, one wing hidden).
- Every proposal checked by eye on crop sheets; wrong / unclear frames
  dropped, centres and widths of the followed frames refined (colour
  pixels that moved) and widths smoothed, widths set by hand where the
  follower saw only one wing (manual03 369-379, manual06 312-320,
  338-346). Not used: the plane carried around by people after a flight
  (manual03, 05), frames with the plane among legs where it can't be seen.
- 321 frames: fly_181924 16 (held), fly_182024 24, fly_182709 21,
  fly_183214 28 (launch, flight, bank, landing slide), manual01 26,
  manual02 47, manual03 69, manual04 45, manual05 12, manual06 33.
  The manual flights are short passes (the plane is in view ~1 s).

**Tool.** `tools/checker_train.py crops` now also takes positions per frame
(`{"clip": {"frame": [x, y, w], ...}}`; null = plane not in view; frames
not listed are skipped; the old `{"clip": [x, y]}` works as before) and
reads `<clip>_frames/*.jpg` instead of the half-size video when present.
New options: `--force-plane` (a crop centred on the true position with the
true width in every frame, for banked planes the colour pairing misses),
`--dark` (candidates from the dim-colour file too), `--random-y` (height band
of the random crops), `--videos`; `train` has `--seed` and `--results`.
For moving planes the "near the plane" test scales with the plane's width
(and the candidate's width must be 0.25-3x the plane's), candidates half on
the plane are used for neither class, and scenery candidates seen in every
frame are kept at most twice per place.

**Crops** (`results/verifier/crops_venue16_flying/`, `--every 1 --dark
--force-plane --random-not 1`): 797 plane (321 centred on the true
position, 476 colour candidates near it) and 270 not plane (201 random
crops of the evening hall: people, crowd, floor, lamps, pillars; 69 other
colour candidates). Per clip, plane / not plane: fly_181924 96/4,
fly_182024 73/20, fly_182709 64/18, fly_183214 87/21, manual01 74/28,
manual02 103/33, manual03 168/59, manual04 77/41, manual05 19/15,
manual06 36/31.

**Held-out test.** fly_182709, fly_183214, manual04 and manual06 kept out
(`ds_held4/test_new`: 264 plane, 111 not plane; `ds_held4/test_banked`: the
24 plane crops of the banked frames fly_182709 114-126 and fly_183214
99-111). The held model `held4` is the v3 recipe without spots 03/06/09
(`ds_held3`) plus the other six evening clips; `held3` is the same without
the evening clips. The same training settings as 3.11, but training is
noisy (best.pt picked on a val set that overlaps train): the same data
with another seed moved some scores by 10-40 points (spot06, one clip of a
far plane in front of the red CENTRE pillar, swung 0-100%). So every recipe
was trained with 5 seeds; mean (lowest) over the 5:

| Test crops | v3 (in use, 1 model) | held3: v3 recipe | **held4: + evening** |
|---|---|---|---|
| evening flying plane accepted | 81.8% | 69.5% (64.8) | **94.7% (93.2)** |
| evening banked plane accepted | 79.2% | 70.0% (58.3) | **89.2% (79.2)** |
| evening not plane rejected | 100% | 99.3% (98.2) | 96.6% (95.5) |
| afternoon spots (ds_held3/test_new) plane | (trained on) | 97.7% (94.9) | 96.8% (92.2) |
| afternoon spots not plane | (trained on) | 100% | 99.7% (99.1) |
| older test: plane accepted | (trained on) 97.2% | 91.9% (90.1) | 92.7% (90.5) |
| older test: not plane rejected | (trained on) 99.4% | 98.3% (97.8) | 98.2% (97.8) |
| older runway test: plane accepted | (trained on) 99.4% | 98.7% (96.1) | 98.7% (96.8) |

The evening not-plane losses are all random crops of the empty hall
(ceiling, stairs, crowd in the dark) - places where the training plane
often is; the live checker is only asked about pink-green colour pairs,
and every held-out evening colour candidate that wasn't the plane was
rejected. Two other recipes were tried and dropped: 2 random crops per
frame and less scenery de-duplication (afternoon spots 83.2% mean, as low
as 59%: crops of the hall's left side next to spot06 as not-plane), and 3
random crops reaching the top of the picture (evening not-plane 99.1%,
but spots 83.6%). Not tested: the plane far away and flying in daylight.

**v4** (`results/verifier/models/plane_checker_v4.{pt,onnx,hef}`, not copied
over `plane_checker.*`): trained on everything (`ds_all4` = `ds_all3` +
all ten evening clips), seed 1 of 3 (the one best on the older sets, which
are training data here: seed 0 had runway 96.8%); compiled for the
Hailo-8, calibrated on `crops_calib4` (`crops_calib3` + the evening crops).
On the older test sets (all training data, like for v3): plane 97.5%
(v3 97.2%), not plane 99.0% (v3 99.4%), runway 100% (v3 99.4%); evening
and afternoon crops 100%.

### 3.18 The pink-cyan plane in the hall: lamps, evening, far planes (17-18 Nov 2026)

New plane: pink left wing, cyan right wing (both sides coloured), launched
from a rubber-band rail as a throw-in. Data: `data/venue_17nov` (daylight:
pbspot01-15, pbempty01, 16 flights, 4 manual clips) and `data/venue_18nov`
(hall lamps with fading daylight: crowd0101/0102, hold0101/0201, 33
flights 16:00-17:42). Replays use `fly.py --video` on the half-size flight
videos; colour measurements use the full-size `_frames` pictures, which is
what the Pi sees.

**Floor turns cyan under the lamps.** With the camera locked under the lamps
the white balance came out blue (red 1.73 / blue 2.21), so ~40% of the pale
floor fell in the cyan hue at saturation up to ~55. With the daylight file's
cyan s >= 40 the floor merged with the cyan wing: crowd0102 (plane on the
floor) 0/199 frames. Cyan s >= 70 -> 199/199, true width ~190 px, no false
planes in the crowd (teal vests, maroon shirts). -> `detector_pinkblue_lamps.json`.

**Far plane loses its colour; `--motion-colour` blocked the fallback.** A far
(<= ~50 px), banked plane seen from below shows almost no pink or cyan. The
motion fallback should follow it, but `--motion-colour 15` (a motion blob
must show 15 px of wing colour) rejected it. Replays without it, after the
colour went (4.5-7 s): fly_170512 3 -> 57 of 75 frames, fly_171802 3 -> 22,
on the plane where checked by eye (5 more flights: more frames, no jumps).
fly_172523, flown without it: tracked from launch to landing, passed within
~10 px of the target cross. Keep `--verify-motion`, drop `--motion-colour`.

**Evening: the wings get darker than the lamp file's limits.** On a camera
lock from 17:05 the picture went from brightness 161 to 99 by 17:33 as the
daylight faded, with no warning (fly.py only warns for a too-bright
picture). fly_173127 and fly_173312: the plane flew through the picture with
strong colour (s 140-190) but pink v ~90-105, cyan v ~70-83, and was never
found. Re-locking at 17:38 (gain 11.5, blue 2.96) brought the wings back to
v ~115-145, still under cyan 160. Limits tested on the full-size frames of
the late flights (81 frames with the plane; 70 empty frames before the
throws; crowd0101 = people and bags at the CAMPUS CENTRE pillar, full
tracker with `--static-mask 1`):

| pink v / cyan v | plane found (checker ok) | empty: false pairs | crowd0101: false tracker locks |
|---|---|---|---|
| 120 / 160 (lamps) | 32 (31) | 0 | 0 |
| 80 / 90 | 62 (61) | 0 accepted | 4-5 |
| 90 / 75 | 69 (67) | 0 accepted | 6 |
| **100 / 75** | **65 (64)** | **0** | **0** |
| 70 / 75 | 72 (70) | 0 accepted | 1 |

Pink below 100 pairs the red bag / red "CENTRE" letters (h ~172, s 63-79,
v 101-125) with the tinted glass door (h ~95, s 74-99) at (213, 669), and the
checker accepted some. -> `detector_pinkblue_evening.json` = lamps with pink
v >= 100, cyan v >= 75 (relaxed tracking colours v >= 60). fly_173127 is
still missed: it was flown on the stale lock; re-lock instead.

**All three files on all the pink-cyan recordings** (3 subagents, checked by
eye on contact sheets):

| Recordings | daylight | lamps | evening |
|---|---|---|---|
| 17 Nov, 12 spots with known position | 1168 frames, 0 off the plane | 1152, 0 | 1152, 0 |
| 17 Nov, 16 flights (frames tracked) | 801 | 804 | 796 |
| 17 Nov, manual clips | 23 | 22 | **101** (pbmanual02 against the shaded balconies) |
| 18 Nov afternoon, 25 flights (tracked while guided) | 905 / 1325 | 985 / 1439 | **1006 / 1549** |
| 18 Nov, crowd0102 (plane on the floor) | **0 / 596** | 594, 0 off | 594, 0 off |
| 18 Nov evening, 7 flights | misses the dark wings | misses the dark wings | best |

False locks were single frames only: the daylight file on the red shirt and
teal-tinted glass (fly_133413, after the flight; v5 no longer accepts it
during the launch wait, v4 did), the evening file on a cleaning robot's red
bumper (fly_131956, before launch). Where the lamp and evening files
disagreed by > 100 px on six re-checked flights, the evening file was on the
plane every time.

**Motion leash** (with `--verify-motion`): afternoon flights 30 -> 60 gave
984 -> 1023 tracked frames, all 39 extra on the plane (a far pale plane by the
stairs); 90 and unlimited the same as 60. Evening flights: no change.

**Why planes were still lost early:** climbing over the top edge after the
launch (aim lower); never in the picture (9 runs); a fast close pass where
the prediction lags (recovers in a few frames); a far parked plane under
40 px; the plane landing (real). The plane sinks to the floor line within
2-3 s of guidance at full throttle: steering now gets it to the target's
column, height is the limit.

Other: the Hailo-8 hat went to sleep and couldn't wake (driver: "Unable to
change power state from D3hot to D0") and needed a reboot; keep it awake with
`echo on | sudo tee /sys/bus/pci/devices/0001:01:00.0/power/control`.

---

## 4. Final settings and where each came from

| Setting | Value | Source |
|---|---|---|
| Wing / target hue, value ranges | human's values | hand-tuned, `tune_detector.py` |
| `wing_left.colour.s_lo` | 80 | 3.6 (was 96, human) |
| `wing_right.colour.s_lo` | 85 | 3.6 (was 130, human) |
| `process_scale` | 0.5 | default, unchanged |
| `motion.scale` / `open_px` / `close_px` | 0.25 / 0 / 1 | 3.7 |
| `motion.ignore_shadows` | false | 3.6 (rejected) |
| `tracker.accel_px` | 1200 | 3.4 sweep |
| `tracker.motion_pos_px` | 4 | 3.4 sweep |
| `tracker.gate`, `max_coast` | 9.21, 15 | defaults (sweep showed no effect) |
| `tracker.colour_pos_px`, `roll_deg` | 1.5, 3 | 3.1 (measured jitter, loosened) |
| `tracker.motion_size_factor/floor`, `motion_max_tall` | 2.5, 40, 2.0 | 3.3 (failure-driven, not swept) |
| `tracker.roll_max_std`, `roll_rate_decay`, `max_roll` | 15, 0.7, 90 | 3.3 (failure-driven, not swept) |
| everything else in the tracker | defaults | reasoning, not swept |
| `config/detector_{daylight,lowlight,artificial}.json` colours | per light | 3.11 (pick with `pi/pick_config.py`) |
| `config/detector_daylight2.json` colours | bright daylight, camera on the floor | 3.15 |
| plane checker `plane_checker.*` | v3 (+ 16 Nov floor crops) | 3.15 |
| plane checker `plane_checker_v4.*` | built, not in use yet: + 16 Nov evening flights | 3.17 |
| `tracker.verify_*`, `static_mask_s`, `search_scale` | off (flags `--verify`, `--static-mask`, `--search-scale`) | 3.11 |
| `tracker.full_size_below` | off (flag `--full-size-below 60`) | 3.12 |
| `tracker.motion_leash`, `colour_rescue` | off (flags `--motion-leash 8`, `--colour-rescue`; 60 since 3.18) | 3.13 |
| `tracker.bank_pairs` (+ `bank_*`), `width_hold` | off (flags `--bank-pairs`, `--width-hold`, `--bank-rescue`) | 3.16 |
| `config/detector_pinkblue{,_lamps,_evening}.json` | pink-cyan plane: daylight / lamps / evening | 3.18 |
| plane checker `plane_checker_v5.*` | use it (`--verify ...v5.hef`), re-converted with `--all-calib --opt-level 1` | 3.18 |
| `tracker.verify_motion`, `relax_tracking`, `motion_leash` | flags `--verify-motion`, `--relax-tracking`, `--motion-leash 60`; `--motion-colour` off | 3.18 |
| `guidance.lost_grace_s` | `--lost-grace 2` | 3.18 |
| plane checker `plane_checker_v7.*` | **default in `pi/fly.py`** (20 Nov flights incl. the launcher's close pass; `--no-verify` = off) | 20 Nov |
| auto gain (`pi/light_check.py` AutoGain) | **on by default in `pi/fly.py`** (`--no-auto-gain` = off) | 20 Nov |

Resulting scores (tracker, final config): flight01 99.5%, flight02 99.2%,
flight06 97.8%, flight07 99.1%, flight08 99.1%; zero wrong-place frames on
all five.

---

## 5. How to repeat or extend this

From the repo folder on the laptop:

```
.venv\Scripts\python tools\run_detector.py data\flight02.mp4    # detector baseline + score
.venv\Scripts\python tools\run_tracker.py data\flight02.mp4     # tracker + score
.venv\Scripts\python tools\tune_tracker.py data\flight02.mp4 data\flight07.mp4
.venv\Scripts\python tools\view_tracker.py data\flight08.mp4    # watch a failure
```

- To sweep different settings or ranges, edit `GRID` at the top of
  `tools/tune_tracker.py`. Each combination re-runs the tracker over every
  flight given, so cost = combinations x flights x ~10 s on the laptop.
- To compare detector variants (like 3.6 and 3.7), copy the config, change one
  setting, and run `run_tracker.py --config <copy>` on each labelled flight.
  (The one-off comparison scripts used for 3.6/3.7 weren't kept in the repo.)
- **Always** re-score every labelled flight after a change, and keep at least
  one flight out of any sweep to check on.
- Add new rows to this log when settings change.

---

## 6. Limitations and lessons

**Limitations**

- **Five labelled flights, one venue, one lighting condition.** The settings may
  suit these flights better than flights in general. Held-out checks reduce
  this but don't remove it. New footage (different weather, the camera on the
  actual dog mount) should be labelled and scored.
- **The sweep was small** (36 combinations of four settings, one flight). Many
  tracker settings were never swept; they were set from failures or reasoning.
- **Labels are imprecise** (roll ~3 deg jitter by hand), so roll scores are only
  meaningful to a few degrees.
- **Flight06 is a crash** (visible ~90 frames), so it mostly tests start-up.
- **No real plane has been tracked live yet** - live tests were an empty room and
  replayed footage.

**Lessons**

- An improvement on one flight can be a regression on another (shadow removal:
  +60 points on flight08, -11 on flight02). Score everything, every time.
- "Faster" changes can quietly cost accuracy (quarter-resolution motion: -17
  points on flight08 until the clean-up step was adjusted).
- Settings tuned on close-up frames can fail far away (wing saturation).
  Check tuning frames from the whole flight.
- Most of the biggest gains came from **looking at failing frames** and fixing
  the cause (person, shadow, faded colour, runaway roll), not from the sweep.
- Ground truth matters: scoring is only as good as the labels, and a few
  labelling conventions (what counts as "not visible") change the numbers.
