# Guiding a paper plane with a camera: detection, estimation and control

*30.114 controls presentation, SUTD, 21 Nov 2026. Everything here comes
from the flights of 20 Nov 2026 in the Campus Centre hall. Pictures are in
[img/](img/), labelled videos in [video/](video/), and raw flights you can
replay yourself in [clips/](clips/).*

![best flight](video/best_flight_fly_164853.gif)

*fly_164853, the best flight. The plane is thrown in from the launcher,
found by the camera, and steered to within **6 px** of the target (red +).
The bottom panel shows what the Pi sent to the transmitter every frame.
Full video: [video/best_flight_fly_164853.mp4](video/best_flight_fly_164853.mp4).*

---

## Contents

1. [The problem](#1-the-problem)
2. [The control loop](#2-the-control-loop)
3. [Sensor: detecting the plane in a picture](#3-sensor-detecting-the-plane-in-a-picture)
4. [Estimator: the Kalman filter](#4-estimator-the-kalman-filter)
5. [From pixels to errors in metres](#5-from-pixels-to-errors-in-metres)
6. [Controller: PD guidance and the flight sequence](#6-controller-pd-guidance-and-the-flight-sequence)
7. [Results: the best flights](#7-results-the-best-flights)
8. [What went wrong, and what fixed it](#8-what-went-wrong-and-what-fixed-it)
9. [All the videos](#9-all-the-videos)
10. [Playing the flights in the tracker yourself](#10-playing-the-flights-in-the-tracker-yourself)
11. [Limits and next steps](#11-limits-and-next-steps)
12. [Challenges, what we changed, and how much it helped](#12-challenges-what-we-changed-and-how-much-it-helped) (before/after data, the Kalman filter, the YOLO checker)
13. [Gallery: labelled flights, pictures and diagrams](#13-gallery-labelled-flights-pictures-and-diagrams)

---

## 1. The problem

- **The plane:** a 40 cm paper plane (pink left wing, cyan right wing) with
  two small motors and **no control surfaces**. It turns by running one
  motor faster than the other (differential thrust). It climbs or sinks by
  changing both together (collective throttle).
- **The input:** an ordinary RC transmitter. Its two sticks are driven by a
  DAC on a Raspberry Pi instead of a thumb: one stick for throttle, one
  for steering.
- **The sensor:** one camera on the floor, looking along the flight path.
  The plane carries no sensors at all.
- **The goal:** fly the plane to a target, a ball at the far end of the
  hall. The target is set as a pixel in the camera picture.
- **The launch:** a rubber-band launcher throws the plane in ("throw-in").
  The launch is repeatable, so what varies from flight to flight is the
  controller and the light.

![target and floor line](img/target_horizon.jpg)

*The camera's view. Red + / green circle = the target pixel (1152, 625).
Yellow = the floor line (y = 700), where the floor meets the far wall. The
target is a **direction**, not a point in the hall: 75 px above the floor
line is ~0.4 m up at 10 m and ~0.85 m up at 20 m.*

## 2. The control loop

One pass of this loop happens for every camera frame, 30 times a second.
From the moment a picture is taken to the moment the DAC changes the stick
voltage takes about **41-47 ms** (measured on the Pi).

```mermaid
flowchart LR
    R(["target pixel<br/>(reference)"]) --> E
    subgraph Pi["Raspberry Pi 5 + Hailo-8 AI hat"]
        CAM["camera<br/>2304x1296, 30 fps"] --> DET["detector<br/>wing colours,<br/>motion, plane checker"]
        DET -->|"x, y, width, roll<br/>(noisy, sometimes missing)"| KF["Kalman filter<br/>position + velocity"]
        KF -->|"estimate"| E["errors in metres<br/>ye sideways, ze height"]
        E --> PD["PD law<br/>+ limits + flight sequence"]
        PD --> DAC["DAC<br/>0-3.3 V"]
    end
    DAC --> TX["transmitter sticks"] -->|radio| RX["receiver"] --> MOT["two motors<br/>differential thrust"]
    MOT --> PLANE(["plane<br/>(the plant)"])
    PLANE -.->|light| CAM
```

| Controls block | Here |
|---|---|
| Plant | the plane: thrust and steering in, position out. Nonlinear, and it changes with the battery |
| Sensor | the camera and detector: position in **pixels**, no range sensor, and it can drop out (shade, distance, glare) |
| Estimator | constant-velocity Kalman filter: smooths the measurements, gives velocity, predicts through dropouts |
| Controller | two decoupled PD loops: sideways error → steering, height error → throttle |
| Actuator | DAC → transmitter → receiver → motors. Saturates; motors start at 15 % |
| Supervisor | the flight sequence: arm, wait, settle, guide, done; plus the landed and lost checks |

Hardware: Raspberry Pi 5 (8 GB), Camera Module 3 (focal ~1770 px), Hailo-8
AI hat (runs the plane checker in ~1 ms), GP8413 two-channel DAC over I2C.

## 3. Sensor: detecting the plane in a picture

### 3.1 The wing pair

The wings are painted two colours that are rare in the hall, so finding
the plane starts with colour:

1. Convert to HSV and keep the pixels inside each wing's hue / saturation
   / brightness range (pink: hue 140-178; cyan: hue 80-100). The colour file
   is picked for the light (daylight / lamps / evening).
2. Group them into blobs.
3. **Pair** a pink blob with a cyan blob, but only if they look like
   wings: similar size (area ratio < 15), spacing close to their length
   (ratio 0.3-2.5), and tilt within ±75°.
4. The pair gives the plane's **centre** (x, y), its **width** in pixels
   (later turned into range) and its **roll**, from the line between the
   wings.

Only a window around where the tracker expects the plane is searched.
That makes it faster, and it stops a pink shirt across the hall from being
picked.

![detection steps](img/detection_steps.jpg)

*Three distances: just after the launch (118 px wide), mid-range (53 px)
and far, banked 42° near the target (27 px). Columns: camera → pink pixels
→ cyan pixels → the pair (boxes, and the line that gives roll) → the crop
the plane checker sees, with its score.*

### 3.2 Motion

Far away, the wings are a few pixels wide and their colours wash out. A
second cue, **background subtraction**, finds things that move. It is
noisier: it measures position only, and could be a person walking. So it
may only hold the track for 60 frames after colour last saw the plane, and
only if the plane checker agrees that the blob looks like the plane.

### 3.3 The plane checker (a small neural network)

Colour alone is fooled by posters, red-and-blue clothes and lettering. Each
wing pair is cropped (2.6 × its width) and shown to a small image
classifier, **YOLO11n-cls** at 96 × 96 px, which runs on the Hailo-8 AI hat
in ~1 ms. It answers "plane" or "not plane". This is not YOLO as the
tracker: it is YOLO as a **check** on the colour detector.

![checker crops](img/checker_crops.jpg)

*Crops from fly_160112 and fly_161838. Scores are P(plane); accepted if
≥ 0.5; red = wrong. v6 never saw these flights. **v7\*** is a copy of v7
trained **without** these two flights, so this is a fair test. (The v7 that
flies was then trained on all 20 Nov flights, these two included.) v6
rejected many planes close up right after the launch; v7\* accepts them.*

On all the crops from those two flights: v7\* accepts **94 %** of the
plane crops (238/252) and rejects 100 % of the not-plane crops. v6
accepts about **57 %** of the plane crops (143 of 250 on the hat). Both
reject 100 % of a crowd clip. The flying v7 runs on the hat with the same
answers as on the laptop. On real flights this decides when guidance can
start:

![v6 vs v7 lock](img/checker_v6_vs_v7_lock.jpg)

*Orange = v6, green = v7 (trained without these two flights). fly_160112:
the plane appears at frame 110; v7 locks at 112, v6 at 114. fly_161838: v7
locks at 124; on the real flight, with v6, it never locked, so the plane
flew unguided.*

### 3.4 Light

The camera's exposure and colour balance are **locked**, so the wing
colours don't change when the picture changes. The cost: when the light
changes, the colours drift. Since 20 Nov, `fly.py` re-sets the camera gain
at the start of every flight so the picture is as bright as when it was
locked (**auto gain**). Picture brightness goes as gain^0.58 (measured).

One re-lock chose a slightly different white balance. The walls turned
cyan, and the cyan wing test failed on every flight until the old setting
was put back.

### 3.5 How a plane is recognised, step by step

The exact tests, with the flight settings (evening colour file, checker v7).
Colour hue is OpenCV's 0-179 scale (×2 for degrees); S and V are 0-255.

```mermaid
flowchart TD
    F["Camera frame<br/>2304 x 1296, 30 fps"] --> Q{"Is a track<br/>running?"}
    Q -->|"no: SEARCHING"| S1["Search the whole picture<br/>at quarter size"]
    Q -->|"yes: TRACKING"| T1["Search only the window around the prediction<br/>half-width = 4σ + 0.75 × width + 10 px, at least 80 px<br/>full size if the plane is under 120 px wide"]

    S1 --> C1
    T1 --> C1
    C1["1. Colour masks<br/>pink: H 140-178, S ≥ 40, V ≥ 100<br/>cyan: H 80-100, S ≥ 70, V ≥ 75<br/>while tracking, relaxed: pink S ≥ 25 V ≥ 60, cyan V ≥ 60<br/>blobs of 4 to 40,000 px"] --> C2
    C2{"2. Pair rule<br/>pink LEFT of cyan<br/>line between them tilted ≤ 75°<br/>bigger blob ≤ 15 × the smaller<br/>centres 0.3-2.5 blob lengths apart"} -->|pair| C3
    C3{"3. Scenery mask, searching only<br/>pair in the same 48 px cell<br/>for 1 s or more?"} -->|"no, it moved"| C4
    C3 -->|"yes: a poster"| X1["skip"]
    C4{"4. Plane checker<br/>96 px crop, YOLO11n on the Hailo-8<br/>p(plane) ≥ 0.5?"} -->|yes| C5
    C4 -->|no| X2["reject"]

    C5{"Searching:<br/>3 frames in a row,<br/>each ≤ 120 px from the last?"} -->|yes| LOCK["START the Kalman filter<br/>TRACKING"]
    C5 -->|"tracking"| G{"Inside the gate?<br/>Mahalanobis d² < 9.21"}
    G -->|yes| UPC["UPDATE with colour<br/>x, y, width, roll"]

    C2 -->|"no pair (tracking)"| B1{"5. Banked pair?<br/>blobs up to 12 lengths apart, tilt ≤ 120°<br/>within 1.5 widths of the prediction<br/>span 0.4-2.5 × last width, checker ≥ 0.5"}
    G -->|no| B1
    B1 -->|yes| UPB["UPDATE x, y, roll"]
    B1 -->|no| M1{"6. Motion blob<br/>background subtraction, quarter size<br/>size ≤ max(2.5 × width, 40 px), height ≤ 2 × width<br/>inside the gate, checker ≥ 0.5<br/>colour seen in the last 60 frames"}
    M1 -->|yes| UPM["UPDATE x, y<br/>noise 4 px"]
    M1 -->|no| R1{"7. Colour rescue<br/>look 4 widths around, 200-450 px<br/>for a checker-approved pair"}
    UPM -.-> R1
    R1 -->|found| UPC
    R1 -->|none| CO["COAST: predict only, σ grows"]
    CO --> L{"15 frames without<br/>a measurement, or σ > 60 px?"}
    L -->|yes| LOST["LOST: back to SEARCHING"]
    L -->|no| F
```

In words: **colour first, then a check, then motion as a fallback that is
kept on a leash.** A pink blob and a cyan blob only count as the plane if
they sit side by side in the right order, at a plausible tilt, size and
spacing, and haven't been sitting still (a poster); the neural network
then gets the final say. While following, a banked pair or a moving blob
near the prediction can carry the track for a while, but only if it also
passes the checker, and motion alone can hold it for at most 60 frames.

## 4. Estimator: the Kalman filter

The detector gives a noisy position, and on some frames none at all. The
controller needs position **and velocity**, every frame. A constant-velocity
Kalman filter provides both.

**State** (4 independent pairs, full-size pixels):
x, ẋ (sideways); y, ẏ (vertical); w, ẇ (width); r, ṙ (roll).

**Predict** each frame (dt ≈ 1/30 s), for each pair:

$$
\begin{bmatrix}p\\ \dot p\end{bmatrix}_{k+1} = \begin{bmatrix}1 & dt\\ 0 & 1\end{bmatrix}\begin{bmatrix}p\\ \dot p\end{bmatrix}_k,
\qquad P \leftarrow F P F^\top + Q,\qquad
Q = a^2\begin{bmatrix}dt^4/4 & dt^3/2\\ dt^3/2 & dt^2\end{bmatrix}
$$

The accelerations are a = 1200 px/s² for position (found by a grid search
on recorded flights), 150 for width and 400 °/s² for roll.

**Update** with whatever was measured. H picks the measured parts.
**R depends on the cue**:

| Measurement | Measures | Noise (1σ) |
|---|---|---|
| colour wing pair | x, y, width, roll | 1.5 px + 3 % of width; width 3 px; roll 3° |
| banked pair | x, y, roll | same position noise |
| motion blob | x, y | 4 px |

**Gating.** A candidate is accepted only if its Mahalanobis distance
yᵀS⁻¹y < 9.21 (99 % for 2 dimensions). Colour is preferred over motion.

**Coasting.** With nothing accepted, the filter only predicts, and P grows.
After 15 frames, or once σ > 60 px, the track is declared lost and the
search goes back to the whole picture.

**Starting a track.** 3 colour detections in a row, each within 30 px of
the last.

![kalman](img/kalman_fly_164853.png)

*The best flight, replayed through the tracker. Green / purple = updated by
colour / motion; orange = predicted only. Bottom: the filter's own
position σ grows like t² while coasting and collapses at the next
measurement. Around 6.2-6.5 s the prediction carries on in a straight line
(constant velocity) while the real plane turned. When the plane is found
again, the estimate jumps back: the limit of a constant-velocity model.*

## 5. From pixels to errors in metres

The idea: keep the plane on the straight line from the camera to the
target (the "aim line"). A plane on that line is heading for the target.

1. **Look ahead by the latency:** x′ = x + ẋ · 0.07 s (the same for y).
2. **Pixels → angles:** azimuth = atan((x′ − cₓ)/f), elevation =
   atan(−(y′ − c_y)/f), with f = 1770 px. The same for the target.
3. **Range from size:** range = f · span / width = 1770 · 0.40 m / w. A
   35 px wide plane is about 20 m away. Range is capped by how far the
   plane can have flown since the launch.
4. **Errors in metres:** ye = range · (az − az_target) (+ = right of the
   line), ze = range · (el − el_target) (+ = above). Their rates come from
   the filter's velocity, plus a term for the range growing.

Working in metres rather than pixels keeps the loop gain the same as the
plane flies away: 10 px of error at 20 m is a bigger miss than at 5 m.

![geometry](img/geometry_pixels_to_metres.png)

*Side and top view: the aim line from the camera to the target, and the
errors in metres the two PD loops work on.*

## 6. Controller: PD guidance and the flight sequence

### 6.1 The law

$$
u_{steer} = \mathrm{clip}\big(K_{p,y}\, y_e + K_{d,y}\, \dot y_e,\ \pm s_{max}\big)
\qquad
u_{thr} = \mathrm{clip}\big(T_{trim} - (K_{p,z}\, z_e + K_{d,z}\, \dot z_e),\ T_{min},\ T_{max}\big)
$$

- Plane **right** of the line → steering > 0 → **right motor faster** → it
  yaws left, back to the line.
- Plane **above** the line → less throttle than trim → it sinks.

| Setting | Simulator default | 20 Nov, 40 cm plane |
|---|---|---|
| K_p,y / K_d,y (steering) | 0.4 / 2.0 | **0.1 / 0.25** |
| K_p,z / K_d,z (throttle) | 3.0 / 1.5 | **0.2 / 0.15** |
| trim / min / max throttle | 0.8 / 0.73 / 1.0 | **0.3 / 0.15 / 0.85** |
| max steering | ±0.7 | **±0.2** |

The real plane needed much **gentler** gains than the simulator. With
large gains, small tracking noise became big stick movements, and full
steering for a second rolled the plane past vertical into the floor
(16 Nov).

### 6.2 Extra limits (because the plant is not linear)

- **Bank limit:** past 25° of roll, steering is pushed back towards level
  (0.015 per degree).
- **Hold limit:** after 12 frames in a row at full steering, steering is
  centred for 4 frames. This catches a spiral even when roll can't be
  measured.
- **Look-ahead (0.07 s)** makes up for part of the 40-70 ms delay from
  picture to motors.

### 6.3 The flight sequence (a supervisor around the PD loop)

```mermaid
stateDiagram-v2
    [*] --> Arm: zero throttle, receiver arms
    Arm --> Wait: launch = throw-in, motors at 0.3
    Wait --> Settle: plane seen 3 frames in a row
    Wait --> Done: not seen within 10 s
    Settle --> Guide: 0.25 s straight at 0.35 throttle
    Guide --> Guide: PD steering + throttle
    Guide --> Guide: lost - coast 1 s, motors at 0.3, centred
    Guide --> Done: lost longer than 1 s
    Guide --> Done: landed - 2 SEEN frames at the floor line
    Guide --> Done: 6 s of guided flight, or 10 s run timer
    Done --> [*]: motors off, steering centred
```

**Settle** gives the plane a moment to fly straight after the throw, before
the controller acts. Settle at full power made the plane climb ~2 m. With
less power (0.35-0.45) the climb fell to ~0.8 m.

## 7. Results: the best flights

![control fly_164853](img/control_fly_164853.png)

*fly_164853 from its own log. Top: the plane's pixel distance from the
target (seen = filled, predicted = hollow). Second: the errors in metres the
controller works on. Bottom two: what was sent.*

Things to point out:

- **The D term acts first.** When guidance starts (4.6 s), the plane is
  still above the aim line (ze > 0), but it is dropping fast after the
  throw. −K_d·żₑ is larger than −K_p·zₑ, so the throttle goes **up** to 0.85
  before the height error even changes sign. Then it eases back to around
  trim as ze settles near 0.
- **Steering saturates** at ±0.2 most of the time it is non-zero: the plane
  turns slowly, so the sideways loop is limited by the actuator. The hold
  limit's short centred gaps show up at 6.0 s and 7.5 s.
- **Vertical:** the height error stays within about 50 px of the target
  from 5 s to 7.8 s; sideways the plane swings up to ~150 px either side as
  the steering works at its limit. **Closest: 6 px**, with 50 frames
  within 100 px.
- At the end the plane drifts left (ye → −2 m) and is lost behind the
  pillar. Lost grace keeps the motors on for 1 s, then they go off.

![frames fly_164853](img/frames_fly_164853.jpg)

*The same flight every 0.4 s, with the Pi's marks and the commands in each
frame. The insets are 3x zooms around the plane.*

Second best, fly_164340 (15 px from the target, 57 frames within 100 px):
[plot](img/control_fly_164340.png), [video](video/second_best_fly_164340.mp4).

## 8. What went wrong, and what fixed it

The flying day's problems in short. The whole story, with before/after
data for detection, speed and control: [§12](#12-challenges-what-we-changed-and-how-much-it-helped).

| Problem (flight) | Cause | Fix |
|---|---|---|
| Motors cut in mid-air, "landed" (fly_151240, fly_152956) | the floor line was set too high (586, not 700), **and** the landed check also counted Kalman **predictions**: a prediction drifting down hit the floor line while the real plane was still flying | correct floor line; the landed check counts only frames where the plane is **seen**; predicted frames neither count nor reset |
| Plane climbs ~2 m after the launch | settle at full power, and a trim that was too high | settle throttle 0.35-0.45, trim 0.3, min 0.15 |
| No lock at the launch (fly_160752, fly_161838) | checker v6 rejected the plane close up (1.5-5 m) | checker v7, trained on all 20 Nov flights |
| Tracking stops in the evening (fly_165554 and others) | the light faded; a re-lock picked a white balance that made the walls cyan | auto gain at the start of each flight; keep the good camera settings |
| Big gains roll the plane into the floor (16 Nov) | full steering held → roll past 90° | gentle gains, max steering 0.2, bank limit, hold limit |

The false landing, slowed down. The orange prediction drifts to the floor
line, the check fires, and the power goes to 0 while the real plane (green,
seen again two frames later) is still flying:

![false landing](video/false_landing_fly_152956_slow2x.gif)

![false landing frames](img/false_landing_fly_152956.jpg)

*Frame 176 (red box): the prediction is at the floor line, so "landed" and
the motors go off. The plane is seen again at 178, flying.*

## 9. All the videos

All are made from each flight's own log by `tools/flight_replay.py`.
Nothing is re-run, so every mark is the Pi's real decision on that frame.

**Labels:** green ring = plane **seen** this frame; orange = **predicted**
(Kalman, no measurement); cyan trail = the last second of estimates; red +
= target; yellow dashed = floor line (landed check); thin white line =
plane to target during guidance; top-right = 3x zoom around the plane.
Bottom panel: time, phase, tracker state, range and errors in metres, the
**throttle** and **steering** bars as sent, and a strip of the phases with
a cursor.

| Video | What to watch for |
|---|---|
| [best_flight_fly_164853.mp4](video/best_flight_fly_164853.mp4) (11 s) | the whole best flight: wait → launch → settle → guide → lost → done |
| [launch_handover_fly_164853_slow4x.mp4](video/launch_handover_fly_164853_slow4x.mp4) (**4x slow**) | the plane appears, 3 frames to start the track, settle, then guidance's first big throttle step (D term) |
| [guidance_fly_164853_slow2x.mp4](video/guidance_fly_164853_slow2x.mp4) (**2x slow**) | steering at the ±0.2 limit, the hold limit's centred gaps, coasting while it passes the pillar |
| [second_best_fly_164340.mp4](video/second_best_fly_164340.mp4) | another good flight, 15 px from the target |
| [false_landing_fly_152956_slow2x.mp4](video/false_landing_fly_152956_slow2x.mp4) (**2x slow**) | the old landed check cutting the motors on a prediction (fixed since) |
| [no_lock_v6_fly_161838.mp4](video/no_lock_v6_fly_161838.mp4) | the flight with checker v6: the plane flies through the picture and the tracker never locks, so no guidance |

GIF previews (shown inline above): [best flight](video/best_flight_fly_164853.gif),
[launch 4x slow](video/launch_handover_fly_164853_slow4x.gif),
[false landing 2x slow](video/false_landing_fly_152956_slow2x.gif).

![launch slow](video/launch_handover_fly_164853_slow4x.gif)

## 10. Playing the flights in the tracker yourself

[clips/](clips/) has three raw flights as the Pi saved them: video
(half size), log, camera settings and frame times.

| Clip | Why |
|---|---|
| `fly_164853` | best flight (6 px) |
| `fly_164340` | second best (15 px), plane close and big right after the launch |
| `fly_161838` | flown with checker v6, which never locked; replay it with v7 |

Run these from the repo folder, on the laptop's system `python3`.

**A. What the Pi really did** (its own log drawn on the video; can be
slowed down). Writes `results/replays/<fly>_replay.mp4`:

```bash
python3 tools/flight_replay.py docs/presentation/clips/fly_164853.mp4
```
```bash
python3 tools/flight_replay.py docs/presentation/clips/fly_164853.mp4 --start 3.8 --end 5.2 --slow 4 --title "launch, 4x slow"
```

**B. Run the tracker again, live in a window** (`tools/view_tracker.py`).
`--flight` uses the flight's settings and checker v7. `--slow 4` plays at
quarter speed. Keys: **space** = pause / resume; any key while paused =
next frame; **q** = quit. It also saves `results/<fly>_tracked.mp4`:

```bash
python3 tools/view_tracker.py docs/presentation/clips/fly_164853.mp4 --flight --config config/detector_pinkblue_evening.json --slow 4 --start 3.5
```
```bash
python3 tools/view_tracker.py docs/presentation/clips/fly_164340.mp4 --flight --config config/detector_pinkblue_evening.json --slow 2
```
```bash
python3 tools/view_tracker.py docs/presentation/clips/fly_161838.mp4 --flight --config config/detector_pinkblue_evening.json --slow 4 --start 3.8 --end 6
```

Window marks: yellow box = search window; green / magenta box = the
measurement used (colour / motion); white cross and ring = the estimate
and 2σ of its uncertainty; white line = roll; cyan arrow = velocity (where
it will be in 0.2 s); cyan trail = the last second.

**A and B can differ, and that is expected.** B runs the tracker on the
**saved** video, which is half size and compressed, scaled back up. The Pi
tracked the full-size camera picture, which has more detail. On these
clips, B with v7 locks at frame 126 on fly_164340 (the Pi: 126) but only at
174 on fly_164853 (the Pi: 125). On fly_161838 it locks at 125, where the
real flight with v6 never did. A replay with v6 on this compressed video
also locks there (frame 134), so this clip shows the start of the track,
not a v6 vs v7 comparison. Use **A** to show what happened in the flight,
and **B** to show how the tracker works.

## 11. Limits and next steps

- **The model behind the gains is crude.** The PD gains were tuned by
  flying, not from an identified model. A rough plane model fitted to
  real throws (`tools/plane_model.py`, `config/sim_plane40.json`) chose the
  gains' range (§12.6); a better identified model would allow proper
  model-based tuning.
- **Delay.** ~40-70 ms from picture to motors, plus motor spin-up, is a
  large part of the plane's response time. A Smith predictor or a longer
  look-ahead are options.
- **Constant velocity in turns.** The filter's predictions go wrong in turns (§4).
  A coordinated-turn model using the measured roll could predict better.
- **Steering saturates.** Most of the sideways correction happens at the
  ±0.2 limit, so the sideways loop is effectively bang-bang with a dead
  band. More authority needs the roll limits to work reliably first.
- **The target.** The ball finder (`vision/ball_finder.py`) finds the
  colour-cycling target ball without a neural network. Its next step is to
  feed the target pixel live instead of a click.
- **Range from width** depends on seeing the full wingspan. A banked or
  far plane gives a poor width, so range is capped and held when width
  can't be measured.

## 12. Challenges, what we changed, and how much it helped

This section tells the whole story: detection, speed and control, from the
first tracker in October to the final setup on 20 Nov. Each change has a
measured before and after. The numbers come from the flight logs and from
[docs/TUNING_LOG.md](../TUNING_LOG.md); the §-numbers below are its
sections. Where we could, we measured on recordings that weren't used to
tune the change ("held out"), so the "after" isn't just fitted to the test.

### 12.1 The headline: flights at the venue, day by day

![flight results by day](img/changes_flight_days.png)

*Every flight's log, 16-20 Nov (116 flights, 73 of them guided for 10+ frames). Left: the
median of each flight's closest seen distance to the target. Right: how
many guided flights passed within 100 px of it. Blue = the final setup.*

| Day | What was new | Guided flights | Median closest | Within 100 px |
|---|---|---|---|---|
| 16 Nov | first flights at the venue (plane 2) | 4 | 409 px | 0 |
| 17 Nov | pink-cyan plane, steering cap 0.25 | 10 | 291 px | 0 |
| 18 Nov | lamp colour file, checker v5, lost grace | 20 | 124 px | 9 |
| 19 Nov | 40 cm plane, checker v6 | 9 | 29 px | 7 |
| 20 Nov before 16:00 | gains, settle power and floor line still being tuned | 15 | 121 px | 6 |
| **20 Nov from 16:00** | **final setup: evening colours, gentle gains, settle 0.35** | **15** | **26 px** | **13** |

The target, floor line and light changed between days, so this is a trend,
not a controlled experiment. The two sections below separate the causes.

### 12.2 Detection: the challenges and the fixes

| Challenge | What we saw | What we changed | Before → after |
|---|---|---|---|
| **People and other moving things** | the motion cue followed a person walking past (flight02) | motion blobs must be plane-sized and not tall; Kalman noise tuned by a 36-combination sweep | on the plane 62.9% → **97.9%**, wrong frames 35 → 3 (§3.3-3.4) |
| **The plane's shadow** | far away the cyan wing faded below the saturation limit, so motion took over and followed the shadow on the floor (flight08) | looser wing saturation (checked on all flights); OpenCV's shadow filter was tried and **rejected** (it broke flight02) | 38.9% → **99.1%** (§3.5-3.6) |
| **Light changes through the day** | one colour file found 0 of 30 frames at 15 m in daylight; under the lamps the white balance made the floor read as cyan | three colour files (daylight, lamps, evening), `pick_config.py` to choose one at the venue, auto gain at the start of each flight, a fading-light warning | far daylight 0/30 → **30/30**, lamp floor 0/199 → **199/199** (§3.15, §3.18) |
| **Posters, lettering, shirts** | a colour file tuned on one day followed the "CAMPUS CENTRE" lettering and glass doors 28 times | stricter per-light colour files; then a small YOLO **plane checker** on every colour pair as a safety net (retrained v1 → v7 as new failures appeared), and a scenery mask for anything that stays still | wrong follows 28 → **0** with the daylight file (§3.11); a red shirt behind glass the files missed was stopped by the checker (§3.18) |
| **Motion wandering off** | after losing colour, motion locked onto glare, walls, a door | **motion leash**: motion may hold the track for at most N frames after colour last saw the plane | wrong motion runs 18 → **3** (§3.13) |
| **Turns** | in a bank the wings show as two short tips far apart, the straight-line prediction misses, the track was lost | **colour rescue** (wider look, checker-approved) and **bank pairs** (accept tilted pairs up to 120°) | kept through turns 46% → **56%**; roll tracked to -83° where it used to be lost (§3.13, §3.16) |
| **The plane close to the camera at launch** | checker v6 had only seen far planes and rejected the close pass (fly_160752, fly_161838) | checker v7, trained with the launcher's close pass | close plane accepted 57% → **94%**, held out |

![detection before and after](img/changes_detection.png)

![mistakes before and after](img/changes_mistakes.png)

**The lamp floor, before and after** (crowd0102, 18 Nov, plane parked on the
floor). Cyan pixels are painted cyan, pink pixels magenta:

![lamp floor](img/changes_lamp_floor.jpg)

*With the daylight file 5.5% of the picture counts as "cyan" and the floor
swallows the cyan wing: no plane. With the lamp file 0.6% does, and the
plane is found (green box).*

**A banking turn, before and after** (fly_182024, 16 Nov, the full-size
pictures saved during the flight, replayed through the tracker):

![bank pairs](img/changes_bank_pairs.jpg)

*Top: the settings flown that day. The plane banks left, the wing pair stops
matching the rules, the tracker guesses (orange) and loses it. Bottom: with
`--bank-pairs --width-hold` it keeps the pair and measures the roll as the
plane rolls past -80°. This is the roll the bank limit needs.*

**The close plane at launch, checker v6 vs v7:**

![checker v6 vs v7](img/checker_v6_vs_v7_lock.jpg)

### 12.3 The Kalman filter: how the model was built and checked

§4 describes the filter itself. Here is how its model was chosen and how we
know it is accurate.

**Building the model, one piece at a time, each from data:**

| Part | How it was chosen | Evidence |
|---|---|---|
| **Constant velocity** (x, y, width, roll, each with its rate) | the simplest model that fits a plane over a few frames at 30 fps. Turns are handled by re-finding (colour rescue), not by the model | 3 turn-aware models were tried later: no gain (55-56% vs 56% on the plane), §3.13 |
| **Measurement noise R (colour)** | measured: flight01 is the plane sitting still for 392 frames, so every wobble in the detector's output is noise | centre jitter 0.65 px sideways, 0.14 px up-down, roll 0.67°. Set deliberately looser (1.5 px + 3% of width, roll 3°) because noise grows with distance, §3.1 |
| **Process noise a and motion noise** | a grid search: 36 combinations of a, motion noise, gate and coast limit, on flight02, ranked by % on the plane, then wrong frames, then error | a 600 → 1200 px/s², motion 6 → 4 px. **Checked on held-out flights:** flight07 96.4 → 98.6%, flight06 unchanged. 2000 was slightly better on flight02 but doubled the worst roll error (54° vs 26°): rejected, §3.4 |
| **Gate** 9.21 | χ² 99% point for 2 degrees of freedom | the sweep showed gate 9.21 vs 16 and coast 10 vs 20 made no difference, so the textbook values stayed |
| **Roll safety** | found from a failure: after the wings were lost, the roll rate kept extrapolating to over 1000° | report roll only while its σ < 15°, decay the roll rate when unmeasured, clamp to 90°: worst roll error 89.8° → 30.6°, §3.3 |

**Checking it against the truth.** Four flights were labelled by hand
(both wings boxed). Every tracked, labelled frame (779) was replayed through
the filter, logging the measurement, the prediction made before it, the
estimate after it and the filter's own σ:

![kalman check](img/changes_kalman_check.png)

- **The prediction is good.** One frame ahead it is only 0.5-1 px worse
  than measuring (motion frames: 3.4 vs 2.7 px median). This is what lets
  the tracker search a small window and use a tight gate.
- **The filter knows how unsure it is.** 68% of prediction errors fall
  within its own 1σ and 98% within 2σ, against the ideal 68% / 95% for a
  Gaussian. The predicted σ is honest, so the window and gate sizes are
  right.
- **Colour frames: the estimate equals the measurement** (median 7.8 px).
  Colour is precise, so the gain is near 1. Almost all of that 7.8 px is a
  **fixed offset**, 6-8% of the width in the same direction all flight: the
  labels' centre (middle of the wing boxes) vs colour's (middle of the pink
  and cyan patches). With the offset removed the scatter is 0.2-3 px. For
  aiming, that is a constant shift of a few % of the wingspan.
- **Roll**, when reported: median error 1.6°, 95% under 17°.
- **The same code on the Pi** gives the same answers: 99.2% on the plane,
  0 wrong frames, positions within 1.1 px of the laptop (§3.8). Unit tests
  check it on synthetic constant-velocity tracks and coasting.

**Limits.** The hand labels are plane 1 in October, mostly gentle flights.
The pink-cyan plane has no hand labels, so its tracking was checked by eye
and on parked planes at known spots. In sharp turns the constant-velocity
prediction misses by ~25 px six frames ahead (§3.13), which is why the
re-finding steps exist. **Conclusion: while it has the plane, the filter is
accurate to a few pixels. Losses come from the detector not seeing the
plane, not from the filter.**

### 12.4 Training the YOLO plane checker: from hand labels to automatic labels

The neural network went through three stages of labelling, and the checker
through seven versions. Each step made labelling faster, so we could add the
data each new failure called for.

```mermaid
flowchart LR
  A["1. Hand labels<br/>(Oct): wings boxed<br/>every ~10 frames"] --> B["2. Assisted labels<br/>template matching<br/>suggests the boxes"]
  B --> C["3. Automatic labels<br/>(Nov): the tracker's<br/>own positions"]
  C --> D["Check by eye<br/>on contact sheets"]
  D --> E["Train a held-out model<br/>= fair test"]
  E --> F["Train on everything<br/>-> .onnx -> Hailo .hef"]
  F --> G["Fly, log,<br/>find new failures"]
  G --> C
```

**Stage 1: hand labelling (October).** A labelling tool where a person boxes
the left and right wing every ~10 frames; frames in between are
interpolated. The centre is the midpoint of the two wings, roll the angle
between them. 5 flights (01, 02, 06, 07, 08) were labelled this way. They
became the ground truth for scoring the tracker (§12.3) and for the first
YOLO **detector** (YOLO11n, 320 px crops around the plane, ~3,600 crops,
5 folds with every flight held out once). It found far planes colour
couldn't (10-20 px planes: 128/159 vs 0/159 on flight02) with almost no
false boxes, but took 30 ms per call on the Pi's CPU (§3.10-3.10b).

**Stage 2: assisted labelling.** Template matching suggests where each wing
moved, so labelling is mostly pressing Enter. Tuned like a tracker setting:
the suggestions came within 0.4-1.4 px (median) of the detector on
flights 01-08, with zero disagreements (§3.9).

**Stage 3: automatic labelling (November).** Hand labels didn't scale to the
hundreds of flights the venue days produced. The fix was to change the
network's job: instead of finding the plane, it **checks** each wing pair
colour proposes (plane / not plane, a 96 px YOLO11n classifier). Then the
labels can come from our own pipeline:

| Version | Where its labels came from | New crops |
|---|---|---|
| v1-v2 (13 Nov) | 57 recordings: "true" paths = fast, straight trails of moving colour, each checked by eye (21 flights). A colour candidate on a path = plane, any other = not plane. v2 added 873 runway crops checked by eye | 705 / 4,032, then +873 plane |
| v3 (16 Nov) | the plane parked at known spots at the venue: one position per clip. Plus random crops of the scene (floor, pillars, posters, people) as not-plane, since the hall has little else pink or green | 1,011 / 871 |
| v4 (16 Nov) | evening flights: positions per frame **proposed** by the flight log, a dim-colour detector and a small colour + motion follower, then **checked by eye on contact sheets**; wrong or unclear frames dropped | 797 / 270, from 321 frames |
| v5 (17 Nov) | the new pink-cyan plane, and motion blobs as not-plane (the checker learned to reject glare and shirts) | ~5,000 / ~16,000 |
| v6-v7 (19-20 Nov) | **the flight logs themselves**: every frame the live tracker held by colour gives a plane position and width. Jumps over 150 px were dropped (one was a person in magenta: a not-plane example). Close-up launch frames the tracker missed: proposed by colour + frame differencing, confirmed by eye. Frames before the motors start = no plane. Each position also cut at 0.6x, 0.8x and 1.3x the width | ~1,400-2,200 / ~1,000-1,400 per version |

**Training** (`tools/checker_train.py`, laptop GPU, a few minutes per model):
YOLO11n-cls, 96 px, 40 epochs, rotation ±20°, small colour jitter, and **no
left-right flips** (a flip would swap the pink and cyan wings, which is how
we tell left from right). Every version was trained twice:

1. a **held-out** model, with some clips left out, to measure it fairly on
   what it has never seen (the held-out clips are kept out of both the
   training and the choice of epoch);
2. the **final** model on everything, which is the one that flies.

Then it is compiled for the Hailo-8 (8-bit) and checked against the .onnx on
the test crops. They must agree within ~1%. The first v5 compile didn't
(83% vs 99% on old not-plane crops: only 64 calibration crops were used).
Compiling with all the calibration crops at optimisation level 1 fixed it
(99-100%), and every compile since uses those settings.

![checker versions](img/changes_checker_versions.png)

*Left: the training set grew 17x in plane crops in a week, almost all of it
labelled automatically. Right: each version was made for a failure the
previous one had, measured on held-out crops.*

**Each version, its problem, and the held-out result:**

| Version | Problem it fixed | Held-out result |
|---|---|---|
| v1 | first checker: posters and lettering | planes accepted 72.4%, not-planes rejected 99.0% |
| v2 | v1 rejected the plane on the runway (it had only seen flying planes) | runway 63.0% → **99.4%**, all planes 72.4% → 93.3% |
| v3 | venue daylight, camera on the floor: v2 scored the plane 0.03-0.18 | venue plane 57.7% → **99.3%**, not-plane 64.2% → **100%** |
| v4 | evening flights: small, banked, from below, in shade | flying 69.5% → **94.7%**, banked 70.0% → **89.2%** |
| v5 | new pink-cyan plane; checker also used on motion blobs | motion crops rejected 86.5% → **99%**, plane 87% → 93% |
| v6 | 40 cm plane, close and banked | far 85% → **97%**, close 70% → **95%**, false accepts 1/196 → **0/196** |
| v7 | the close pass at the launch, which v6 never accepted | close plane ~57% → **94%** (238/252), not-plane **100%** |

**Lessons from the training:**

- **Change the question to make labels cheap.** "Is this pair the plane?"
  can be labelled from our own tracker's output; "where is the plane?"
  needed a person boxing wings.
- **Automatic labels still need eyes.** Every proposed set was checked on
  contact sheets before training. One wrong jump (a person in magenta)
  would have taught the checker that people are planes.
- **Report the held-out number.** v7 on its own training flights scores
  250/250; on flights it never saw, 94%.
- **Check the compiled model, not just the trained one.** The 8-bit Hailo
  version can quietly lose accuracy. It did once, and the fix was
  calibration on our own crops.

### 12.5 Speed: fitting in one camera frame

The camera gives a picture every 33 ms. Anything slower drops frames and
adds delay to the control loop.

![speed before and after](img/changes_speed.png)

| Challenge | Change | Before → after |
|---|---|---|
| Motion detection on the whole picture took 43 ms | motion at quarter size, with the noise clean-up ("opening") turned off. The first try lost accuracy (82.5% on flight08), because opening erased the far plane | whole tracker 21.3 ms per frame, accuracy unchanged (§3.7-3.8) |
| Searching the whole picture while waiting made frames queue: picture-to-DAC 62-72 ms (36-40 wing-coloured blobs per frame) | per-light colour files (fewer false blobs), then a quarter-size search while waiting | 20.1 ms, then 15.6 ms (§3.11, fly_155638) |
| YOLO on the Pi's CPU: 30.6 ms per call | the Hailo-8 AI hat, with the model compiled and calibrated on our own crops | 4.5 ms; the checker 0.9 ms per pair (§3.10g, §3.11) |
| Far planes are 1-2 px wide at half size | search the small window around the plane at full size only when the plane is narrower than 120 px | ~2x more far planes found, ~1 ms extra on those frames (§3.12) |

### 12.6 Control: the challenges and the fixes

| Challenge | What we saw | What we changed | Before → after |
|---|---|---|---|
| **Rolling into the floor** | 16 Nov: guidance held full steering (0.4) for a second; the plane rolled -10°, -44°, -97° and crashed (fly_182024) | steering cap 0.2-0.3, a **hold limit** (centre the steering after 12 frames at the cap), a **bank limit** using the measured roll | full steering can no longer be held for a second; the bank limit needs the roll, which bank pairs now give (§12.2). Not isolated in flight: big rolls still happen in sharp turns |
| **Saturation** | with the default gains (kp_z 3, kd_y 2) the throttle sat at a limit 97% of the time and steering at its cap 62%: the loop was bang-bang | fitted a model of the 40 cm plane to 5 real flights (`config/sim_plane40.json`) and swept 900 gain sets × 40 simulated throws: kp_z was the lever (3 → 0.2). Then tuned by flying on 20 Nov: kp_y 0.1, kd_y 0.25, kp_z 0.2, kd_z 0.15 | throttle at a limit 97% → **17%**, steering at cap 62% → **38%**, median height error 0.69 → **0.23 m** |
| **Climbing after the launch** | full settle power after the throw and a high trim: the 40 cm plane climbed ~2 m | settle throttle 0.35, trim 0.3, minimum 0.15 | climb ~2 m → ~0.8 m |
| **False "landed"** | the motors cut mid-air: the floor line was set wrong, **and** the landed check counted Kalman predictions, which drifted down to the floor line (fly_152956) | the floor line set from the picture; the landed check counts only frames where the plane is **seen** | fixed in code on 21 Nov, **not flown yet** |
| **Losing the plane for a moment** | a missed frame or two cut the motors | lost grace: keep flying at throttle 0.3 for 1 s before giving up | a short loss no longer cuts the motors at once |

![control before and after](img/changes_control.png)

*From the logs, frames where the plane was seen and the motors were on.
19 Nov used the default gains; 20 Nov from 16:00 the gentle gains (and
settle 0.35, trim 0.3, steering cap 0.15-0.2), so this compares whole
setups, not one gain.*

The false landing, slowed down (the orange prediction reaches the floor
line, the motors go off, the real plane is still flying):

![false landing](video/false_landing_fly_152956_slow2x.gif)

### 12.7 What we tried that didn't work

Negative results guided the design as much as the fixes did.

| Idea | Result | Why |
|---|---|---|
| OpenCV's shadow filter for the shadow problem | fixed flight08, broke flight02 (27 wrong frames) | it classed the white plane against the bright floor as shadow (§3.6) |
| YOLO as the main detector on the Pi's CPU | 47 ms per frame, too slow for 30 fps | moved to the Hailo hat, and used YOLO as a **checker** of colour instead (§3.10b) |
| Turn-aware prediction (3 models using roll or turn rate) | 55-56% on the plane vs 56% without | roll only weakly predicts the path in the picture (correlation 0.2-0.3); colour rescue already covers turns (§3.13) |
| One wing is enough when far | more wrong locks | a single coloured blob is too easy to match (§3.13) |
| Motion must contain some wing colour (`--motion-colour`) | blocked the far plane, which shows almost no colour from below | kept off (§3.18) |
| The first simulator's gains (kp_z 3, kd_y 2) | saturated in real flights (19 Nov: throttle at a limit 97%) | the simulated plane wasn't our 40 cm plane: we fitted a model to its real flights and swept again |

### 12.8 What's unusual about our approach

- **The camera is on the ground, not on the plane.** The plane carries no
  sensors or computer. A Pi 5 on the robot dog watches it from the floor
  and steers it through a DAC wired into the stock RC transmitter's sticks.
  From picture to DAC command takes about 16-23 ms on the Pi (§3.12).
- **The plane is a colour-coded target.** Pink left wing, cyan right wing:
  one pair gives position, wingspan in pixels (so range, by
  `range = 1770 px × 0.4 m / width`) and roll angle, from a single camera.
- **A Kalman filter fusing two cues.** Colour (precise close up) and motion
  (works far away) are combined with gating, coasting through missed
  frames, and limits on how long each cue may hold the track on its own.
- **A neural network as a checker, not the detector.** Colour finds the
  candidates; a 96 px YOLO11n classifier only says plane or
  not plane, on the Hailo-8 AI hat in 0.9 ms. We compiled it ourselves,
  calibrated on our own crops (a default calibration lost ~30% of the small
  planes the CPU model found, §3.10g), and trained seven versions as new
  failures appeared.
- **Light handled as a system.** Three colour files, a tool to pick one at
  the venue, auto gain and a fading-light warning at the start of each
  flight.
- **Every flight is recorded and replayable.** 116 venue flights logged
  frame by frame (what the tracker saw, what it decided, what the
  controller sent). The playback tracker and `flight_replay.py` replay any
  of them with the decisions drawn on, so a failure can be traced to the
  exact frame.
- **Measured, not guessed.** Gains came from a plane model fitted to real
  throws and a 900-set sweep; detector changes were scored on held-out
  recordings; 284 automated tests guard the code.

### 12.9 Lessons

- **Look at the failing frame.** Most of the biggest gains (shadow, person,
  floor turning cyan, false landing) came from finding the exact frame
  where it went wrong, not from sweeping settings.
- **A fix on one flight can break another.** The shadow filter gained 60
  points on flight08 and lost 11 on flight02. Score everything, every time.
- **"Faster" can quietly cost accuracy.** Quarter-size motion lost the far
  plane until the clean-up step was changed.
- **Gentle beats aggressive when the actuator saturates.** Smaller gains
  gave less saturation and a smaller height error.
- **Test fairly.** A checker scored on the flights it was trained on
  looks perfect (250/250 for v7); held out it is 94%. Report the honest
  number.


## 13. Gallery: labelled flights, pictures and diagrams

Every mark on the flight pictures is the Pi's own decision in that flight
(green ring = seen, orange = predicted only, red + = target, yellow dashes
= floor line, cyan = trail, top-right = 3x zoom). The captions add what
happened, with the logged numbers. The clips are 2x slow; each has a GIF
for the web and an mp4 for the slides.

### 13.1 Anatomy of one tracked frame

![anatomy](img/anatomy_tracked_frame.jpg)

*fly_164340 replayed through the tracker. The search window, the Kalman
estimate with its uncertainty, the velocity and the error guidance
corrects, all on one frame.*

### 13.2 Successes

![success fly_172753](img/story_success_through_target_fly_172753.jpg)

![success fly_172753 gif](video/success_through_target_fly_172753_slow2x.gif)
[mp4](video/success_through_target_fly_172753_slow2x.mp4)

![success fly_172523](img/story_success_motion_carries_fly_172523.jpg)

![success fly_172523 gif](video/success_motion_carries_fly_172523_slow2x.gif)
[mp4](video/success_motion_carries_fly_172523_slow2x.mp4)

And the best flight, fly_164853 (6 px from the target), in §7:
[video](video/best_flight_fly_164853.mp4).

### 13.3 Failures, and what each taught us

| Flight | What went wrong | What we changed |
|---|---|---|
| fly_182024, 16 Nov | full steering held, the plane rolled into the floor | steering cap, hold limit, bank limit, bank pairs |
| fly_133413, 17 Nov | locked onto a red shirt behind a glass door | cyan saturation ≥ 70 in the lamp and evening files, and checker v5: replays no longer lock onto it during the launch wait |
| fly_145612, 20 Nov | full settle power: climbed out of the picture | settle throttle 0.35, trim 0.3 |
| fly_152956, 20 Nov | a prediction "landed" the plane mid-air | landed check counts seen frames only (§8) |
| fly_161838, 20 Nov | checker v6 rejected the close pass, no lock | checker v7 (§12.4) |

![failure fly_182024](img/story_failure_roll_into_floor_fly_182024.jpg)

![failure fly_182024 gif](video/failure_roll_into_floor_fly_182024_slow2x.gif)
[mp4](video/failure_roll_into_floor_fly_182024_slow2x.mp4)

![failure fly_133413](img/story_failure_red_shirt_fly_133413.jpg)

![failure fly_133413 gif](video/failure_red_shirt_fly_133413_slow2x.gif)
[mp4](video/failure_red_shirt_fly_133413_slow2x.mp4)

![failure fly_145612](img/story_failure_climb_out_fly_145612.jpg)

![failure fly_145612 gif](video/failure_climb_out_fly_145612_slow2x.gif)
[mp4](video/failure_climb_out_fly_145612_slow2x.mp4)

The false landing (fly_152956) and the missed close pass (fly_161838) are in
§8 and §9.

### 13.4 Detection, close up

![colour vs distance](img/colour_vs_distance.jpg)

*The same detector on the plane from close to far. Close up both wings
light up cleanly; further away each wing is a small blob; far away, banked
and seen from below, there is no colour left and the flight held the
plane by motion.*

![checker decisions](img/checker_decisions.jpg)

*The plane checker on crops it never saw. Left: four at random. Right: the
four closest to fooling it. Its misses are real planes far away against
busy backgrounds (238 of 252 right); every not-plane was rejected (136 of 136).*

### 13.5 Diagrams

**The tracker's states:**

```mermaid
stateDiagram-v2
    [*] --> Searching
    Searching --> Searching: whole picture, quarter size
    Searching --> Tracking: colour pair passes the checker 3 frames in a row, each within 120 px
    Tracking --> Tracking: colour, banked pair or motion inside the gate
    Tracking --> Coasting: nothing accepted this frame
    Coasting --> Tracking: a measurement inside the (growing) gate
    Coasting --> Searching: 15 frames without one, or sigma over 60 px
```

**The hardware on the robot dog:**

```mermaid
flowchart LR
    DOG["Robot dog<br/>battery"] -->|power| PD["USB-PD module"]
    PD -->|"USB-C, 5 V"| PI["Raspberry Pi 5<br/>+ Hailo-8 AI hat"]
    DOG -->|"5 V + GND"| SERVO["MG946R servo<br/>launcher latch"]
    PI -->|"GPIO 18 hardware PWM"| SERVO
    CAMM["Camera Module 3<br/>2304 x 1296, f = 1770 px"] -->|CSI ribbon| PI
    PI -->|"I2C"| DAC["GP8413 DAC<br/>2 channels, 0-3.3 V"]
    DAC -->|"throttle + steering<br/>stick voltages"| TX["RC transmitter"]
    TX -->|radio| RX["Receiver on the plane"]
    RX --> MOT["Left + right motors"]
    PI -.->|"Wi-Fi, ssh"| LAP["Laptop<br/>pi_view, replays"]
```

The Pi's ground and the dog's ground must be one point so the servo's PWM
signal has a reference (README, "Launcher servo").

---

### Making the pictures and videos again

```bash
python3 docs/presentation/make_media.py              # figures, videos and clips
python3 docs/presentation/make_media.py figures      # or only: videos / clips
python3 docs/presentation/make_changes.py            # the before/after pictures of §12
python3 docs/presentation/make_gallery.py            # §13: flight stories, clips, explainers
```

It reads the flights in `data/venue_20nov/flights/` (not in git) and
`results/verifier/` (checker models and crops). Use the system `python3`,
whose OpenCV writes H.264 that browsers and GitHub can play.
`tracker_logs/fly_164853_track_replay.csv` is the replayed tracker log
behind the Kalman plot.
