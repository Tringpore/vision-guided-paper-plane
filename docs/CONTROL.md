# The guidance controller: from tracker to transmitter sticks

The tracker (docs/TRACKER.md) says where the plane is in the picture. This
part turns that into **throttle** and **steering**, and those into two
voltages that stand in for the RC transmitter's joysticks. The plane has no
control surfaces: it steers by running one motor faster than the other
(differential thrust) and climbs or sinks with both together (collective
throttle).

Code:

| File | What it does |
|---|---|
| `control/controller.py` | `Guidance` (errors + control law), `FlightPlan` (arm → spin-up → guide → off), `Outputs` (commands → volts) |
| `control/dac.py` | the GP8413 DAC over I2C, and `DryRunDAC` that only records what it would write |
| `config/control.json` | every setting; its `_NEEDS_CHECKING` list repeats the section below |
| `config/control_stock.json`, `control_custom.json` | per-plane settings (`--control`): only what differs from `control.json` (`"_extends"`), for now the wingspan |
| `pi/fly.py` | the flight script: camera (or a clip) → tracker → controller → DAC |
| `pi/dac_check.py` | bench check of the DAC → transmitter wiring |
| `tools/sim_flight.py` | closed-loop check of the logic: a simple simulated plane and camera, the real `FlightPlan` / `Guidance` / `Outputs`, and the transmitter (reversed throttle; steering direction = the config's `outputs.steering_sign`). Prints miss distances with and without guidance. `--plane config/sim_plane2.json`: plane 2 as fitted to the 16 Nov 2026 throw-ins instead (banks after a 0.2 s delay at ~400 deg/s per unit steering, holds the bank, turns and sinks with it, descends ~0.8 m/s even at full throttle), throw-in scenarios, `--sweep` to compare guidance settings, `--set key=value` to change one |
| `tools/plane_model.py`, `config/sim_plane2.json` | that fitted model and its numbers (how they were measured: the JSON's `_about`) |
| `tools/sim_validate.py` | replays logged guided flights through the fitted model and compares the image path and bank with the video's wing blobs |
| `pi/bench.py` | bench tests: `off`, `connect`, `throttle` (where the motors start / stop), `steering` (which motor speeds up) |
| `tests/test_control.py` | tests for all of the above, incl. a dry run of `fly.py` |

---

## ⚠ NEEDS CHECKING before the first armed flight

Nothing below has been verified on the hardware. Each one is a setting in
`config/control.json`. Several of them, if wrong, make the controller fly the
plane **away** from the target.

1. **Which DAC channel drives which stick.** Assumed: channel 0 = left stick =
   motor speed (throttle), channel 1 = right stick = differential steering
   (`outputs.throttle_channel`, `outputs.steering_channel`). Check with
   `dac_check.py` (below), propellers off.
   **Confirmed by the team (6 Nov 2026): channel 0 = throttle, channel 1 =
   steering**, which matches the settings.
2. **Stick voltages.** Assumed: throttle 0 V = stick down (off), 3.3 V = full;
   steering centred at 1.65 V, full deflection ±1.65 V
   (`throttle_v_zero/full`, `steering_v_centre/span`). Measure the real stick
   pots' voltages with a multimeter (end stops and centre) before wiring the DAC in.
   **Bench result (6 Nov 2026): the throttle is reversed.** 0 V kept the
   motors running (even after a slow ramp down), and raising the voltage
   slows them, stopping them by 3.3 V. Now `throttle_v_zero` = 3.3 V (off) and
   `throttle_v_full` = 0 V. Motors **start at 15%** (2.81 V) going up and
   **stop at 10%** (2.97 V) coming down. Below that they don't run, which
   doesn't matter in flight (guidance never asks for less than
   `min_throttle`, 73%), so the range is left at 3.3 V - 0 V and "off" keeps
   a safe margin. Not measured yet: where they stop getting faster.

3. **Steering sign** (`outputs.steering_sign`). The controller's positive
   steering means *right motor faster* (plane yaws left). If higher voltage on
   the steering channel actually speeds up the *left* motor, set it to -1.
   **Wrong sign = steers away from the target**, so the error grows instead of shrinking.

   **Bench result (6 Nov 2026): correct as set** (+ steering = right motor
   faster), so `steering_sign` stays 1.

   **Field check (7 Nov 2026, at the venue): reversed.** `dac_check.py
   --throttle 0.2 --steering 0.5` sped up the *left* motor, so
   `steering_sign` is now -1, and the recheck sped up the right motor. Something
   changed since the bench test (motor plugs, a transmitter setting, or the
   plane), so repeat this check before every flying session.

4. **Steering mixing and gain** (`outputs.steering_gain`). The simulator splits
   the command as left = throttle - du/2, right = throttle + du/2. How the
   transmitter mixes the right stick into the two motors (linear? does full
   stick stop one motor?) decides the right gain. Measure motor speed or thrust
   against stick position.
5. **Focal length** (`camera.focal_px` = 933 px, from the lens's ~102° field
   of view). Do a checkerboard calibration; the wide lens also distorts near
   the edges, which isn't corrected yet.
6. **Real wingspan** (`plane.span_m` = 0.60 m, design E). The recorded clips
   look more like **~25 cm**. Range is proportional to it, so a wrong span
   scales every error in metres, and with it the effective gains.
7. **Trim and minimum throttle** (`guidance.trim_throttle` 0.80,
   `min_throttle` 0.73). Throttle for level flight on the plane actually flown.
8. **Full loop latency** (`guidance.latency_s` 0.07 s). Only the camera →
   tracker part is measured (~47 ms on the Pi). DAC → transmitter → receiver
   → motor spin-up isn't.
9. **Range cap** (`plane.release_range_m` 1.0 m, `plane.max_speed_mps` 8 m/s):
   launcher's distance from the camera and the plane's top speed.
10. **The launcher release is only printed** (`>>> RELEASE <<<`). There is no
    servo yet; `FlightPlan.on_release` is the place to fire it. Until then,
    someone has to launch by hand at the printed moment.

**The gains can't be checked from the recorded flights**: nobody was steering
those planes, so they show how the tracker behaves, not how the plane responds
to commands. The gains come from the simulator; the recordings only check that
the script runs and the errors have the right signs and sizes.

---

## 1. How it fits together

The whole loop, from sensing to the motors and back through the camera, once
per frame (30 Hz). Numbers are the current `config/control.json` values;
`fly.py` flags change some of them.

```mermaid
flowchart TD
    subgraph SENSE["1 - Sensing"]
        CAM["Camera, 30 fps<br/>2304x1296 px<br/>locked exposure"]
    end
    subgraph EST["2 - Estimation: where is the plane"]
        DET["Detector<br/>wing colours paired: x, y, width, roll<br/>motion blobs: x, y only<br/>colour file per light: detector_daylight / lowlight / artificial"]
        CHK["Optional filters on colour pairs<br/>scenery mask --static-mask, throw-in only<br/>plane checker --verify, Hailo-8, ~1 ms"]
        KF["Kalman filter, constant velocity<br/>state: x, y, vx, vy, width, roll<br/>gate, coasts up to 15 frames<br/>--motion-leash: motion only 8 frames after colour<br/>--colour-rescue: wider checked look in turns"]
    end
    subgraph ERR["3 - Errors in metres"]
        AHEAD["Look ahead by latency 0.07 s<br/>x + vx * 0.07"]
        RNG["Range = focal 1770 * span / width<br/>width from colour only, else last range + 5 m/s * t<br/>kept within 0.3 - 15 m"]
        ANG["Angles from the target line<br/>az = atan of x - cx over focal, el likewise"]
        E["ye = range * az error, sideways<br/>ze = range * el error, height<br/>rates from vx, vy, smoothed over 0.15 s"]
    end
    subgraph LAW["4 - Control law: PD, as in the simulator"]
        LAT["Steering du = 0.4 * ye + 2.0 * ye_rate"]
        VER["Throttle = 0.8 - 3.0 * ze - 1.5 * ze_rate"]
    end
    subgraph LIM["5 - Limits and the flight sequence"]
        CAPS["Steering within +-0.7 --max-steering<br/>then --bank-limit, --hold-frames (off by default)<br/>Throttle within 0.73 --min-throttle and 1"]
        SEQ["FlightPlan overrides<br/>arm and connect: off; roll: full throttle, steering 0 or --roll-steering<br/>lost or out of the picture: motors off<br/>flight over: motors off"]
    end
    subgraph ACT["6 - Actuation"]
        TRIM["Motor trim, floor roll only<br/>--left-motor, --right-motor"]
        VOLT["Stick voltages<br/>throttle: 3.3 V off .. 0 V full<br/>steering: 1.65 V - 1.65 V * du, steering_sign -1"]
        DAC["GP8413 DAC, capped at 3.3 V"]
        TX["Transmitter -> radio -> receiver"]
    end
    subgraph PLANT["7 - Plane"]
        MOT["Left and right motors<br/>left = throttle - du/2, right = throttle + du/2"]
        DYN["Thrust difference turns it, yaw: sideways position<br/>total thrust: climb or sink"]
    end

    CAM --> DET --> CHK --> KF
    DET -->|motion blobs| KF
    KF -->|x, y, vx, vy, width| AHEAD --> ANG
    KF -->|width| RNG
    TGT["Target pixel<br/>blue ball or --target-px"] --> ANG
    RNG --> E
    ANG --> E
    E -->|ye, ye_rate| LAT
    E -->|ze, ze_rate| VER
    LAT --> CAPS
    VER --> CAPS
    CAPS --> SEQ --> TRIM --> VOLT --> DAC --> TX --> MOT --> DYN
    DYN -.-> NEXT(["Feedback: the plane has moved in the picture<br/>next frame, back to 1 - Sensing"])
```

Two loops share the same measurements: **sideways** (ye -> steering ->
thrust difference -> yaw -> ye) and **height** (ze -> throttle -> total
thrust -> climb -> ze). Positive steering = right motor faster = the plane
turns left. Positive ye = plane right of the line, so the PD law steers it
back. The limits in step 5 and the sequence decide when the law's output is
used at all (section 4).

### Timing (measured on pi5, 7 Nov 2026)

```mermaid
flowchart TD
    CAM["Camera, 30 Hz<br/>about 24 ms to hand a frame over"]
    TRK["Tracker: detector + Kalman filter<br/>about 10 ms, about 20 ms when searching the whole picture"]
    YOLO["YOLO on the Hailo-8, optional<br/>4.5 ms per call, in parallel<br/>its answer is used on the next frame, +33 ms"]
    CHK["Plane checker on the Hailo-8, optional --verify<br/>about 1 ms per colour pair, same frame"]
    GUI["Guidance, limits, flight sequence<br/>under 1 ms"]
    DAC["DAC to the sticks over I2C<br/>under 1 ms"]
    RAD["Transmitter, radio, receiver, motors<br/>not measured yet"]
    PLN["Plane turns or climbs<br/>tenths of a second"]
    NEXT(["Next frame, every 33.3 ms"])
    CAM --> TRK --> GUI --> DAC --> RAD --> PLN -.-> NEXT
    TRK -.->|frame| YOLO
    YOLO -.->|boxes, next frame| TRK
    TRK -.->|colour pairs| CHK
    CHK -.->|plane or not| TRK
```

| | Time |
|---|---|
| Frame period | 33.3 ms (30 Hz; flight logs: 30.0 Hz, no frames missed) |
| Picture taken -> command on the sticks | 35 ms (live tracking at the venue) to 43-47 ms (`fly.py` dry runs) |
| One frame's work | tracker ~10 ms + control under 1 ms; ~22 ms idle |
| YOLO, `--learned` (background) | 4.5 ms per call; answers always 1 frame late (fine up to 2) |
| YOLO, `--learned-inline` | adds ~4.5 ms to the frames it runs on; answer used in the same frame |
| Searching with many wing-coloured blobs (13 Nov) | ~27-30 ms, frames queue: 62-72 ms to the sticks. `--search-scale 0.25` with `--verify` (and the mask): tracker ~12-20 ms, ~15-21 ms to the sticks on replayed flights (TUNING_LOG 3.11) |
| `guidance.latency_s` | 0.07 s look-ahead, a guess covering the unmeasured radio and motor delay |

The camera's handover (~24 ms, sensor readout and the Pi's image processing)
takes longer than all our code, and most of each frame is idle: a faster
camera frame rate would shorten the loop more than a faster detector.

In short:

```
camera ──► tracker (TrackState) ──► Guidance ──► FlightPlan ──► Outputs ──► DAC ──► transmitter ──► plane
             x, y, vx, vy, width     ye, ze        phase,         volts       2 ch     (sticks)
                                     throttle,     timers
                                     steering
```

- **Tracker** (`vision/tracker.py`, docs/TRACKER.md section 3.9): each frame,
  the plane's position `x, y` and velocity `vx, vy` in pixels, its apparent
  wingspan `width` in pixels, and a `status` (tracking / coasting /
  searching).
- **Target**: the blue ball, found by the detector while the camera is still
  before release (median over several frames), then fixed. Or given with `--target-px`.
- **Guidance**: the same law as the plane simulator,
  `RIC_plane_sim/planesim.py`, `simulate()`, with design E's gains from
  `RIC_plane_sim/results/measured/reference_E_F.json` (the `"fast"` entry, 89% hit rate in the sim):

  | gain | value | meaning |
  |---|---|---|
  | Kp_y | 0.4 | steering per metre off the line sideways |
  | Kd_y | 2.0 | steering per m/s drifting sideways |
  | Kp_z | 3.0 | throttle per metre above the line |
  | Kd_z | 1.5 | throttle per m/s climbing |

  The errors are in **metres**, exactly as in the simulator, so the gains carry
  over unchanged. That's why the controller converts pixels to metres instead
  of working in pixels.

## 2. The errors: pixels → metres

The idea: keep the plane on the straight line from the camera to the target
("line of sight"). If the plane is on that line, it is heading for the target.

1. **Look ahead by the latency.** The tracker's answer is about where the
   plane *was* (frame exposure, plus the time to act). Push it forward:
   `x' = x + vx · latency`, `y' = y + vy · latency`.
2. **Pixels → angles.** With the image centre `(cx, cy)` and focal length `f`
   (pixels):
   `azimuth = atan((x' - cx) / f)`, `elevation = atan(-(y' - cy) / f)`
   (image y grows downwards, hence the minus). The same for the target gives
   its direction.
3. **Range from size.** A plane of span `S` metres that looks `w` pixels wide
   is about `range = f · S / w` metres away, kept between `min_range_m` and
   `max_range_m`, and also capped at `release_range_m + max_speed_mps · t`
   (t = time since release). The cap is there because far away only the
   motion cue updates the track; it doesn't measure the wingspan well, so the
   width-based range drifts upwards.
4. **Angles → metres off the line.** For small angles, distance off the line
   ≈ range × angle difference:
   - `ye = range · (azimuth - azimuth_target)` (> 0: plane right of the line)
   - `ze = range · (elevation - elevation_target)` (> 0: plane above it)
   - rates: `ye_rate = range · vx / f + range_rate · (azimuth - azimuth_target)`,
     `ze_rate = -range · vy / f + range_rate · (elevation - elevation_target)`,
     with `range_rate` = `plane.cruise_speed_mps` (5 m/s) after release, 0 before.
     The second part was missing until 6 Nov 2026: a plane flying straight
     away from the camera but off the line drifts further off it in metres
     while its angle hardly changes, so the damping term didn't see the drift.
     In `tools/sim_flight.py` that left a ~0.25 m miss to one side in most
     launches; with it, 0.02-0.13 m.

## 3. The control law

Same as `simulate()` (planesim.py lines ~1050-1055):

```
steering du = Kp_y · ye + Kd_y · ye_rate                     clipped to -1..1
throttle    = trim - (Kp_z · ze + Kd_z · ze_rate)            clipped to min_throttle..1
```

- Plane **right** of the line → du > 0 → **right motor faster** → it yaws
  left, back to the line.
- Plane **above** the line → throttle drops below trim, but never below
  `min_throttle` (the sim's "floor" mode: never cut below level-flight
  throttle, which would stall it).
- In the sim each motor gets `throttle ∓ du/2`. On the real plane the
  transmitter does that mixing: the controller only sets the two sticks.

## 4. The flight sequence

`FlightPlan.step()` decides the command each frame from the time since start:

| Phase | When (defaults) | Command |
|---|---|---|
| `connect` | 0 - 5 s | off 1 s, full 1 s, off 3 s: the receiver only connects after this pulse (bench, 6 Nov 2026; `connect_pulse_s`, `connect_wait_s`; replays with `--release-at` skip it) |
| `arm` | 5 - 6 s | zero throttle, steering centred (the receiver arms at zero throttle) |
| `spinup` | 6 - 8.5 s | launch throttle (100%), steering centred |
| *release* | 8.5 s | `on_release` is called once (prints `>>> RELEASE <<<`; the launcher servo goes here) |
| `guide` | 8.5 - 13 s | guidance. No target → trim throttle, centred. Plane lost (searching) → same. |
| `done` | after `flight_s` (4.5 s) since guidance started, or `max_run_s` (8 s) since the motors started | zero throttle, centred |

**Runway launch** (`fly.py --launch runway`, or `sequence.launch` in the
control file): the plane sits on the floor and rolls as soon as the motors
start, so there's no spin-up and no hand release.

| Phase | When (defaults) | Command |
|---|---|---|
| `connect`, `arm` | 0 - 6 s | as above. If the receiver is already connected, the full-throttle part of the connect pulse would make the plane roll: hold it, or connect first (`pi/bench.py connect`) and run with `--no-connect` |
| `roll` | from 6 s | full throttle, steering **centred** (no steering on the floor: a wing tip could catch). `on_release` prints `>>> MOTORS ON - ROLLING <<<` |
| `guide` | after lift-off | lift-off = the plane is `liftoff_widths` (0.5) of its own width above where the floor is at its range, after at least `roll_min_s` (0.3 s); or `roll_max_s` (1.5 s) at the latest. The floor's position in the picture comes from where the plane sat while arming, scaled with its width as it rolls away (a plane rolling away moves up the picture without leaving the floor) |
| `done` | `flight_s` after guidance started, or `max_run_s` since the motors started | zero throttle, centred |

The range cap starts from `plane.runway_range_m` (where the plane sits)
instead of `release_range_m`. In `tools/sim_flight.py` (floor 0.5 m below the
camera, lift-off at 3.5 m/s) the plane lifts off 0.47 s after the motors start
and guidance takes over at 0.73 s; misses 0.15-0.57 m (throw: 0.02-0.22 m),
since it covers ~2 m before it can steer. Starting guidance lower
(`liftoff_widths` 0.15) only gains a few cm. All three runway settings need
checking against a filmed takeoff.

These follow the rules in `RIC_plane_sim/HARDWARE_NOTES.md`:

- **Arm at zero** throttle first.
- **Spin up 2-3 s before release.** The motors' thrust fades from ~6 to
  ~4.5 gf over the first few seconds; spinning up first means the plane isn't
  launched with the extra early thrust (design E drops from 89% to 78% hits
  without it, 72% with no spin-up at all).
- **Run timer under the ~12 s cut-out.** The receiver stops the motors after
  ~12 s at full throttle and only restarts after the stick goes to zero, so
  everything stops at 8 s after spin-up.
- **Motors off after the flight** (~4-5 s after release) and on any exit:
  end of the script, Ctrl+C or an error all send zero throttle, centred steering.
- Fly on a fresh battery charge each time (thrust depends on it).

## 5. The DAC

A **GP8413** two-channel DAC (from the course's Pi setup slides, CDE_02):

- I2C **address 0x58** on **bus 1**.
- **15-bit**: `V = 5 V × code / 32767`. Register 0x01 = 0x00 selects the
  0-5 V range; channel `ch` is written to register `0x02 + 2·ch` as `code << 1`.
- **Capped at 3.3 V** (code 21626), as in the slides. `control/dac.py`
  enforces the cap whatever is asked for.
- On the Pi: enable I2C (`sudo raspi-config` → Interface Options) and have
  `smbus2` available. Off the Pi, everything uses `DryRunDAC`.

## 6. Using it

### 6.1 Bench check: `pi/dac_check.py`

**Propellers off, or the plane held firmly.** These really drive the motors.

```
python3 pi/dac_check.py --show                      # print the voltages only, no I2C
python3 pi/dac_check.py --throttle 0.2 --hold 1     # 20% throttle for 1 s, then zero
python3 pi/dac_check.py --steering 0.5 --throttle 0.2 --hold 1
python3 pi/dac_check.py --volts 0 1.0 --hold 2      # raw: channel 0 at 1.0 V for 2 s
```

It always starts and ends with zero throttle and centred steering, and holds
at most 3 s. Use it to answer NEEDS CHECKING items 1-4:

1. `--volts 0 0.7 --hold 1`: do both motors spin up (throttle), or does it
   steer? That settles which channel is which.
2. `--throttle 0.2 --steering 0.5`: which motor speeds up? Positive steering
   should speed up the **right** motor; if it's the left, set `steering_sign` to -1.
3. Step `--steering` from 0 to 1 and watch both motors to see how the
   transmitter mixes it (`steering_gain`).

### 6.2 Flying: `pi/fly.py`

```
python3 pi/fly.py                              # DRY RUN: logs commands, DAC untouched
python3 pi/fly.py --arm                        # drives the DAC for real
python3 pi/fly.py --video data/flight02.mp4 --release-at 2.7 --target-px 1250,900
                                               # dry run on a recording (laptop or Pi)
```

- **Dry run by default.** Without `--arm` the DAC is never touched.
- `--arm` only works with the live camera, and refuses to fly if no target
  was found before release (give `--target-px` to set it by hand).
- `--video` replays a clip through the same loop, always dry. `--release-at`
  lines the sequence up with the moment the plane leaves the launcher in the clip.
- It prints a line twice a second (phase, throttle and steering with their
  voltages, tracker status, ye / ze / range) and logs every frame to CSV
  (`~/recordings/fly_<time>.csv`, or `results/` for replays; `--log` to choose).

### 6.2a First runway run (7 Nov 2026, fly_202516): the plane flipped

Seen in the video and log: the plane rolled away at full throttle with
steering centred, drifted left (so the motors aren't equal at "centre"), never
lifted off, and left the picture at 2.4 s. At 2.53 s the 1.5 s roll limit
started guidance anyway: full-stick steering at full throttle, aimed at the
tracker's prediction off the picture, then 80% throttle "lost: hold" for 3 s.
It flipped out of view, most likely a ground loop. Changed after that:

- Runway: not lifted off by `roll_max_s` -> the run ends, motors off (it used
  to start guidance).
- Tracker only predicting (`coasting`) and the prediction outside the
  picture -> `lost_throttle`, steering centred.
- Plane lost -> `guidance.lost_throttle` (0 = motors off; it was trim, 80%).
- Guidance steering capped at `guidance.max_steering` (0.4 of full stick).

Replaying fly_202516 through the new code: motors off at 2.53 s ("no
lift-off"), no steering. Still to do: a steering trim for the left drift
(measure it first), and `camera.focal_px` for pi5's standard camera (~1770).

### 6.2b Runway runs fly_203848 and fly_204020 (7 Nov 2026)

- 203848 took off (lift-off seen at 3.5 s), and guidance steered it from
  ~4.5 m left of the line towards the target until it was too small to track
  (6.6 s, motors off). Steering sat at the 0.4 cap, flipping sign: the error
  at the start was large because it still drifted left on the roll (with
  `--right-motor 0.75`; slower than without).
- 204020 sat too close to the camera at the start (wing blobs over the
  detector's max_area), so the tracker first saw it 0.3 s into the roll. With
  no floor reference from arming, lift-off was never detected and the motors
  were cut in mid-air at `roll_max_s` (4 s).
- Fixed: the floor reference is taken from the first sighting on the roll if
  the plane wasn't seen while arming; `camera.horizon_y` (fly.py
  `--horizon-y`) sets the far floor line, ~695 at this venue instead of the
  picture centre (648). Replays: 204020 lift-off at 3.6 s (3.27 s with
  695) instead of the cut; 203848 at 3.23 s with 695 instead of 3.53 s.

### 6.2c Runs fly_204717 and fly_204934 (7 Nov 2026): guided onto the line

Both took off (3.9 s / 3.4 s) and guidance flew the plane from 2.4 m / 4.5 m
left of the target line onto it in ~2.5-3 s, overshooting 0.45 m / 0.2 m.
Changed after them:

- `plane.span_m` 0.60 -> 0.22 (the plane flown). With 0.60 every range sat
  at the 15 m cap.
- On motion-only tracking the tracker's width isn't measured and keeps
  shrinking (to 4 px in 204934), so the range now goes on from the last
  colour/learned measurement (also taken during the roll) at
  `cruise_speed_mps`.
- `guidance.rate_smooth_s` 0.15: the kd terms use smoothed rates. Replays:
  steering jumps of more than 0.3 in one frame 5-6 per run -> 0.
- The fly.py log has a `width` column.

The target at the picture centre (y 648) is at camera height, just above the
floor, so guidance kept the throttle at `min_throttle`: pick the target at
the height the plane should fly.

### 6.2d Crash, fly_210210 (7 Nov 2026): the trim cancelled the steering

Took off at 4.1 s 1.9 m right of the line. Guidance asked for a left turn
(+0.4, right motor faster) for the whole flight, but with `--right-motor
0.62` at full throttle the motors got left 0.80 / right 0.74 - a right turn.
The error grew from 1.9 to 8 m and it came down by the glass wall on the
right. The trim is a fixed 38% right turn at full throttle, almost all of
the 0.4 steering limit. Changed: the motor trim only applies on the floor
roll (and bench checks), and `guidance.max_steering` is 0.7. Replaying the
run: in the air the left turn now gives left 0.38 / right 1.08.

### 6.2e Throw-in launch (7 Nov 2026)

`fly.py --launch throw-in`: the motors run at `sequence.throw_in_throttle`
(0.8, `--throw-throttle`) with steering centred as soon as they start. Hold
the plane outside the picture and throw it into view. Guidance starts once
the tracker has held it (colour or learned) for `throw_in_frames` (3) frames
in a row. A plane already in view when the motors start must leave the
picture first, so a plane held in front of the camera doesn't start guidance.
Not seen within `throw_in_max_s` (6 s, `--wait-max`) = motors off.

### 6.2f Plane 2: keep-straight steering on the floor roll (7 Nov 2026)

Plane 2's floor rolls drift right while slow and curve left once fast, so it
lifts off already heading away from the line (fly_220859, fly_221010); a fixed
motor trim can't fix both. In the air the steering direction was right, but
0.2 was too weak and 0.4 cost height. Added `sequence.roll_steering` (fly.py
`--roll-steering`, default 0 = centred as before): on the roll, guidance's
steering capped at that value. Replaying fly_220859 with 0.15: it steers
+0.15 (left) while the plane is right of the line and -0.15 as it swings back.

### 6.2g Bank-angle limit and steering-hold limit (16 Nov 2026)

fly_182024 (throw-in, `--max-steering 0.4`): guidance held +0.4 (right motor
faster, turn left) from frame 162 for a whole second. Roll measured in the
full-size frames (pink left wing / green right wing): about level until 171,
then -10 deg at 174, -22 at 177, -44 at 180, -67 at 183, -97 at 189 (past
vertical), into the floor. fly_182709 (`--max-steering 0.25`) did the same at
the end: +0.25 from 103, -12 deg at 111, -50 at 117, -95 at 123. Signs: roll
> 0 = right wing lower in the picture = banked right; + steering = right
motor faster = turns and banks left (roll < 0), as both flights show.

The tracker gave no roll for these banks: it lost the wing pair at frame 169
(fly_182024), when the bank was still ~0. Banked, the wings show as short
blobs far apart, which `wings.sep_ratio_hi` rejects, and past 75 deg
`max_roll_deg` does too. Its roll then stayed at the last reading (+2 to +5
deg) until 179 and was None after that.

Two limits, both off by default (applied after `max_steering`):

- `guidance.bank_limit_deg` (`--bank-limit`, 0 = off): with roll known and
  past the limit either way, `bank_level_per_deg` (`--bank-level`, 0.02) of
  steering per degree past it is added towards level. With 30 deg and 0.02,
  a +0.4 turn into a left bank is +0.2 at -40 deg, 0 at -50 and reversed to
  -0.4 at -70. Roll unknown: no change. On these two flights it would not
  have acted, as the tracker never saw a bank past 10 deg.
- `guidance.hold_frames` (`--hold-frames`, 0 = off): after that many
  guidance frames in a row at `max_steering` the same way, steering is
  centred for `rest_frames` (`--rest-frames`, 6), then guidance steers again.
  It doesn't need roll. With 8 / 6 it would have centred fly_182024 at
  170-175 and 184-188, and fly_182709 at 111-116.

The CSV log has a `roll` column (last column, empty when unknown).

### 6.3 What the flight02 replay shows

```
python pi/fly.py --video data/flight02.mp4 --release-at 2.7 --target-px 1250,900
```

With the current settings (span 0.60 m) the width-based range is ~4 m at
release and reaches the 15 m limit within 2 s. With the cap (1 m + 8 m/s) it
starts at 1.3 m, but the width-based value itself grows at roughly 6 m/s, so
it still reaches 15 m ~1.9 s after release. With a 25 cm span instead, the
range grows a believable ~3 m/s while colour tracks the plane (1.3 → 7.8 m
over 2.4 s) and only runs away once motion takes over, more than 3 s after
release. Both the span and the cap's speed need setting for the real plane
(items 6 and 9). A lower `max_speed_mps` (e.g. 4) keeps it under ~9 m for
the first 2 s.

Range (m) against time since release in that replay (`m` = the motion cue is
the one updating the track):

| span, max speed | 0 s | 0.6 s | 1.2 s | 1.8 s | 2.4 s | 3.0 s | 3.6 s |
|---|---|---|---|---|---|---|---|
| 0.60 m, no cap | 4.0 | 5.8 | 10.0 | 15.0 | 15.0 | 15.0 m | 15.0 m |
| 0.60 m, 8 m/s (current) | 1.3 | 5.8 | 10.0 | 15.0 | 15.0 | 15.0 m | 15.0 m |
| 0.60 m, 4 m/s | 1.1 | 3.5 | 5.9 | 8.3 | 10.7 | 13.1 m | 15.0 m |
| 0.25 m, 8 m/s | 1.3 | 2.4 | 4.2 | 6.9 | 7.8 | 9.9 m | 13.0 m |

So with the current settings the cap only matters in the first
~0.5 s; it's the span (and the cap's speed) that decide whether the range stays
believable.

## 7. Tests

```
python -m pytest tests/test_control.py
```

DAC scaling and the 3.3 V cap, the voltage mapping (incl. a flipped steering
sign and clipping), the safe command, the sequence timing and hold cases, the
guidance signs, the range cap, and a dry run of `fly.py` on a synthetic clip.
