# 30.114 2D — Vision for the paper-plane challenge

CV and tracking code for the TL@SUTD Robotics Innovation Challenge: a Pi 5
camera on the quadruped watches the plane fly towards the target, and the
tracker's output feeds the controller.

**Start with [docs/TRACKER.md](docs/TRACKER.md)** - how the tracker works, its
tuning parameters, results so far, and the full record → label → tune →
score → live workflow. **[docs/CONTROL.md](docs/CONTROL.md)** covers the
guidance controller that steers the plane through the DAC (read its NEEDS
CHECKING list before any armed flight). This README is the quick reference
for each tool. **[docs/presentation/](docs/presentation/README.md)** explains
detection, tracking and control for a controls-class audience, with labelled
frames, videos and replays of the 20 Nov 2026 flights.

**Tuning at the venue (22 Nov 2026): see [README_TUNING.md](README_TUNING.md)** - the latest flight command, camera lock, every 22 Nov flight and what still goes wrong.

**Where things stand (21 Nov 2026):** the 40 cm pink-cyan plane, thrown in
from the rubber-band launcher, is guided to within a few pixels of the
target on its best flights (fly_164853: 6 px). `pi/fly.py` now uses plane
checker v7 and sets the camera gain at the start by default.

## Layout

```
pi/           scripts that run on the Pi
  record.py       record clips with locked camera settings
  live_track.py   track the plane live from the camera (or a clip, --video)
  benchmark.py    how fast the detector runs (live camera or a video)
  fly.py          track the plane and steer it through the DAC (dry run unless --arm)
  manual.py       fly it by hand from the keyboard (W A S D) over ssh
  servo.py        launcher servo on the bench: status, hold, release, test (hardware PWM, GPIO 18)
  dac_check.py    bench check of the DAC -> transmitter sticks (propellers off)
  pick_config.py  which colour file suits the light right now (live camera or a clip)
  light_check.py  which light the camera sees, and whether a colour file is tuned for it
                  (pick_config.py; fly.py's start-of-flight warning); AutoGain (fly.py's auto gain)
control/      guidance controller (controller.py), the GP8413 DAC (dac.py), launcher servo (servo.py)
docs/
  TRACKER.md      how it all works, tuning, workflow
  CONTROL.md      the controller: errors, control law, flight sequence, DAC, NEEDS CHECKING
  TUNING_LOG.md   how the settings were chosen: experiments, sweeps, decisions
  presentation/   detection + control explained with pictures and videos (controls class)
  BALL_TARGETING.md  team tasks: find the target ball and fly the plane to it
vision/       code shared by the laptop tools and the Pi
  detector.py     single-frame plane (colour + motion) and target detection
  tracker.py      Kalman filter tracker: follows the plane frame to frame
  learned.py      optional YOLO plane detector for the tracker (experimental, off by default)
  verifier.py     plane checker: is this colour wing pair really the plane? (fly.py: v7 by default)
  ball_finder.py  the target ball: finds the blob that cycles through 3+ colours (no YOLO needed)
config/
  detector.json   detector settings (edit with tools/tune_detector.py)
  detector_daylight.json, detector_daylight2.json, detector_lowlight.json, detector_artificial.json
                  colours for each kind of light (TUNING_LOG 3.11, 3.15; pick with pi/pick_config.py)
  detector_pinkblue.json, detector_pinkblue_lamps.json, detector_pinkblue_evening.json
                  the pink-cyan plane: daylight / hall lamps / evening lamps (TUNING_LOG 3.18)
  control_plane2.json  controller settings for the 30 cm planes
  control_plane40.json controller settings for the 40 cm pink-cyan plane (20 Nov)
  control.json    controller settings (gains, timings, stick voltages)
tools/        offline tools (run on the laptop)
  label_tool.py   click-to-label plane/target positions in recorded videos
  tune_detector.py  sliders to tune detector settings on a video
  run_detector.py   run the detector on a whole video and score it vs labels
  colour_check.py   which marker colours the empty scene already contains
  run_tracker.py    run the tracker on a video and score it vs labels
  view_tracker.py   play a video with the tracker's decisions drawn on (+ save it)
  flight_replay.py  draw a flight's own log onto its video: seen / predicted, target, floor line,
                    phase, throttle and steering bars; --slow, --start/--end, --gif
  ball_find.py      run the colour-cycle ball finder on a video and show / save what it found
  tune_tracker.py   grid-search tracker settings on labelled flights
  yolo_dataset.py, yolo_train.py, yolo_eval.py   experimental YOLO detector: dataset,
                    training, held-out scoring (needs ultralytics; docs/TUNING_LOG.md 3.10)
  pi_yolo_bench.py  time + score the YOLO detector on any machine, incl. the Pi
                    (OpenCV only, .onnx; every-N / background modes; TUNING_LOG 3.10b-e)
  yolo_crop_compare.py  held-out crops a YOLO model finds (any .pt/.onnx/Hailo .hef)
  hailo_export_checker.py  compile the plane checker to a Hailo-8 .hef, calibrated on our crops
  score_fly_log.py  score a pi/fly.py replay log against the labels
  score_flight.py   score real flights: where it landed, miss vs the target, tracking, steering
  pilot.py        hold-to-move W A S D window on the laptop, drives pi/manual.py --remote
  pi_view.py      live view of the Pi camera on the laptop (over ssh); click = target px (t: save it on the Pi)
  flight_sheet.py labelled frame sheet of a flight: tracking/coasting/lost + cue, throttle, steering, width, notes
  labels.py, scoring.py, frames.py   helpers
labels/       label files (.json + .csv), committed to git
data/         recorded videos — NOT in git, share via Drive/OneDrive
results/      detector outputs — NOT in git
  yolo/           YOLO dataset, training runs, weights (.pt/.onnx), eval results
  verifier/       plane checker crops, training runs, models (plane_checker.pt/.onnx/.hef)
  lighting/       per-light test sets, tuning and replay results (TUNING_LOG 3.11)
tests/        pytest tests
```

## How it works: the flow of information

Every camera frame goes through the same loop on the Pi, about 30 times a
second, from picture to stick voltages:

```mermaid
flowchart TD
    subgraph Pi["Raspberry Pi 5 (pi5)"]
        CAM["Camera Module 3<br/>2304x1296, 30 fps<br/>locked settings: camera.json<br/>gain re-set at the start: auto gain"]
        DET["Detector<br/>vision/detector.py<br/>wing colours + motion"]
        YOLO["YOLO on the Hailo-8<br/>vision/learned.py<br/>optional, --learned"]
        CHK["Plane checker v7 on the Hailo-8<br/>vision/verifier.py, ~1 ms<br/>fly.py: on by default, --no-verify"]
        MASK["Scenery mask<br/>skip colour pairs that never move<br/>optional, --static-mask (throw-in)"]
        TRK["Tracker<br/>vision/tracker.py<br/>Kalman filter: x, y, speed, width, roll<br/>optional: --relax-tracking, --motion-leash,<br/>--verify-motion, --colour-rescue, --bank-pairs"]
        TGT["Target<br/>blue ball or --target-px"]
        PLAN["FlightPlan<br/>control/controller.py<br/>connect, arm, wait, settle, guide, done<br/>--lost-grace, landed check"]
        GUI["Guidance<br/>errors in metres, PD law<br/>throttle + steering"]
        OUT["Outputs<br/>motor trim, steering sign,<br/>stick voltages"]
        DAC["GP8413 DAC<br/>I2C, 2 channels"]
        LOG[("Log + video<br/>~/recordings/fly_time.csv/.mp4")]
    end
    subgraph Air["Plane"]
        TX["Transmitter sticks<br/>ch0 throttle, ch1 steering"]
        RX["Receiver"]
        MOT["Left + right motors<br/>differential thrust"]
    end
    LAP["Laptop<br/>pi_view.py, scp, replays,<br/>tuning tools"]

    CAM -->|frame| DET
    CAM -.->|frame, if needed| YOLO
    DET -->|colour wing pairs| MASK
    MASK -->|pairs that moved| CHK
    CHK -->|pairs that look like the plane| TRK
    TRK -.->|colour rescue: wider look, pairs to check| CHK
    DET -->|motion candidates| TRK
    TRK -.->|"verify-motion: nearest motion blobs to check"| CHK
    YOLO -.->|boxes, 1 frame late| TRK
    CAM -->|frames before launch| TGT
    TRK -->|TrackState: where the plane is| PLAN
    TGT -->|target pixel| PLAN
    PLAN --> GUI
    GUI -->|Command| PLAN
    PLAN -->|Command: throttle, steering| OUT
    OUT -->|volts| DAC
    DAC -->|0-3.3 V| TX
    TX -->|radio| RX
    RX --> MOT
    MOT -.->|the plane moves| CAM
    PLAN --> LOG
    CAM -.->|--save-video, --save-patches, --save-frames| LOG
    LOG -->|scp| LAP
    LAP -.->|ssh: live view, settings| CAM
```

The flight sequence inside `FlightPlan` (`pi/fly.py --launch ...`):

```mermaid
stateDiagram-v2
    [*] --> Connect: start (skipped with --no-connect)
    Connect --> Arm: off, full, off pulse (receiver pairs)
    Arm --> Spinup: launch throw
    Arm --> Roll: launch runway
    Arm --> Wait: launch throw-in
    Spinup --> Guide: release after spinup_s
    Roll --> Guide: lift-off seen
    Roll --> Done: no lift-off by roll_max_s, or rolled out of view
    Wait --> Settle: plane thrown into view (3 frames)
    Wait --> Done: not seen within wait-max
    Settle --> Guide: after settle seconds straight, full power
    Guide --> Guide: steer towards the target
    Guide --> Guide: plane lost, within lost-grace, motors on, centred
    Guide --> Done: lost longer than lost-grace (lost_throttle)
    Guide --> Done: landed (2 seen frames at the floor line, horizon-y)
    Guide --> Done: flight_s over, or run timer (max-run)
    Done --> [*]: motors off, steering centred
```

The landed check counts only frames where the plane is **seen**: a Kalman
prediction drifting down to the floor line no longer cuts the motors (it did
on fly_151240 and fly_152956, 20 Nov), and predicted frames neither add to
nor reset the count.

In `Guide`, a lost plane or one that has left the picture keeps the motors
at `--lost-grace-throttle` with centred steering for `--lost-grace` seconds
after it was last seen (not counting coasting), then gets `lost_throttle`
(motors off). Ctrl+C (press it once, then wait for the last lines so the
video's `.json` and `_pts.txt` get written), an error or the end of the run
always leaves the sticks at zero throttle, centred steering.

## Flying day: commands in order

For the **40 cm pink-cyan plane** (pink left wing, cyan right wing) launched
from the rubber-band launcher as a throw-in, with `config/control_plane40.json`
(20 Nov 2026; the 30 cm planes use `config/control_plane2.json` and the 18 Nov
numbers in docs/TUNING_LOG.md 3.18). **Pi** commands run in `~/yolo_test` after `ssh pi5`;
**laptop** commands run in the repo folder (the venvs are one level up, in
`30.114_2D_ubuntu_handoff`). The older pink-green plane uses the colour files
in "Colour files per light" below; its runway launch is in docs/CONTROL.md.

1. **Log in** (laptop -> Pi):
   ```bash
   ssh pi5
   cd ~/yolo_test
   ```
   After every boot, keep the AI hat awake (it once fell asleep and needed a
   reboot, 18 Nov). Check it with `hailortcli scan`:
   ```bash
   echo on | sudo tee /sys/bus/pci/devices/0001:01:00.0/power/control
   ```
2. **Lock the camera settings** for the light now, with the camera where it
   stays and the plane out of view (Pi). **Redo it whenever the light
   changes** - daylight coming or going, lamps on: a picture that slowly gets
   darker gives no warning, and on 18 Nov the evening flights lost the plane
   on a lock made an hour earlier:
   ```bash
   .venv-cam/bin/python pi/record.py check --focus-m 15
   ```
   **Pick the colour file** (Pi; plane out of view for 3 s, then held in view,
   flat, seen from behind, **8-10 m away**, not lying on the floor - flat on the
   floor it is seen edge-on and never found). It compares the three pink-cyan
   files with the plane checker and prints the one to use (see the table in
   "Colour files per light"); `--wings pinkgreen` compares the older plane's
   files instead:
   ```bash
   .venv-cam/bin/python pi/pick_config.py --with-plane
   CFG=config/detector_pinkblue_evening.json      # the file it printed after "Use: --config"
   ```
   **If the plane stops being found after a re-lock, check the white
   balance.** On 20 Nov a re-lock chose colour gains [1.784, 2.125]: the walls
   turned cyan and the evening file's cyan wing test failed on every flight.
   Putting back the earlier [1.841, 2.046] (a saved `camera.json`; copies in
   `data/venue_20nov/camera_*.json`) fixed it. Keep a copy of each good
   `~/recordings/camera.json`.
3. **Aim the camera, pick the target** (laptop). Click the target point,
   then the far edge of the floor; each click prints `--target-px x,y` (the y
   of the floor click is `--horizon-y`). `TRACKING` at the top shows it finds
   the plane. `--track` runs the flight tracker settings by default (checker
   v7 as `.onnx`, search-scale 0.25, relax-tracking, motion-leash 60,
   verify-motion, colour-rescue, bank-pairs, width-hold, full-size-below 120,
   static-mask 1; the first line printed lists them), so the view shows what
   the flight would lock onto; `--raw-track` = colour file only. `q` closes
   it - only one program can use the camera:
   ```bash
   ../30.114_2D_ubuntu_handoff/.venv-train/bin/python tools/pi_view.py --locked --track config/detector_pinkblue_evening.json
   ```
   Then on the Pi: `TGT=1152,625; HOR=700` (your numbers; these are 20 Nov's,
   picture in `docs/presentation/img/target_horizon.jpg`). The target is a
   direction, not a point in the hall: the further the plane is when it
   reaches that pixel, the higher it is.
4. **Check tracking** (Pi). Walk the plane through the picture at several
   distances (out to 10-15 m), banking it a little; it should say `tracking`:
   ```bash
   .venv-cam/bin/python pi/live_track.py --seconds 20 --config $CFG --verify results/verifier/models/plane_checker_v7.hef --search-scale 0.25 --relax-tracking --motion-leash 60 --verify-motion --colour-rescue --bank-pairs --width-hold --full-size-below 120
   ```
5. **Pair the receiver** (Pi; propellers off or the plane held). Sticks safe
   first, then plug in the battery, then the connect pulse (off -> full -> off):
   ```bash
   .venv-cam/bin/python pi/bench.py off --control config/control_plane2.json
   .venv-cam/bin/python pi/bench.py connect --control config/control_plane2.json
   ```
6. **Dry run** - the DAC is untouched (Pi):
   ```bash
   .venv-cam/bin/python pi/fly.py --save-video --save-patches --save-frames 3 --no-connect --launch throw-in --throw-throttle 0.3 --wait-max 10 --max-run 10 --horizon-y $HOR --target-px $TGT --config $CFG --control config/control_plane40.json --search-scale 0.25 --relax-tracking --motion-leash 60 --verify-motion --colour-rescue --bank-pairs --width-hold --full-size-below 120 --static-mask 1 --kp-y 0.1 --kd-y 0.25 --kp-z 0.2 --kd-z 0.15 --trim-throttle 0.3 --min-throttle 0.15 --max-throttle 0.85 --max-steering 0.2 --hold-frames 12 --rest-frames 4 --settle 0.25 --flight-s 6 --max-range-rate 8 --roll-range 60 --bank-limit 25 --bank-level 0.015 --lost-grace 1 --lost-grace-throttle 0.3
   ```
7. **Fly** - the same line with `--arm`, propellers on, everyone clear,
   landing area clear of people (Pi). Launch as soon as it prints
   `THROW IT IN`, aimed so the plane enters the middle of the picture, not
   over the top edge:
   ```bash
   .venv-cam/bin/python pi/fly.py --arm --save-video --save-patches --save-frames 3 --no-connect --launch throw-in --throw-throttle 0.3 --wait-max 10 --max-run 10 --horizon-y $HOR --target-px $TGT --config $CFG --control config/control_plane40.json --search-scale 0.25 --relax-tracking --motion-leash 60 --verify-motion --colour-rescue --bank-pairs --width-hold --full-size-below 120 --static-mask 1 --kp-y 0.1 --kd-y 0.25 --kp-z 0.2 --kd-z 0.15 --trim-throttle 0.3 --min-throttle 0.15 --max-throttle 0.85 --max-steering 0.2 --hold-frames 12 --rest-frames 4 --settle 0.25 --flight-s 6 --max-range-rate 8 --roll-range 60 --bank-limit 25 --bank-level 0.015 --lost-grace 1 --lost-grace-throttle 0.3
   ```
   - **Scene check first (22 Nov):** with `--static-mask 1`, `fly.py` looks at
     the empty scene for ~2-4 s before `THROW IT IN` (sticks safe) and prints
     `SCENE CHECK: OK` or `CAUTION` with every spot that looks like the plane
     (the red rope by the glass door next to the target, under a blue white
     balance). The tracker may then not jump onto those spots. **Keep the plane
     out of view until `THROW IT IN`.** `--no-scene-check` skips it (then
     `~/recordings/scenery.json` from `pi/pick_config.py` / `pi/scene_check.py`
     is used if it matches).
   - **Defaults since 20 Nov:** `fly.py` uses plane checker v7
     (`results/verifier/models/plane_checker_v7.hef` on the Pi, the `.onnx`
     elsewhere; `--verify` picks another, `--no-verify` flies without) and
     sets the camera gain at the start (auto gain; `--no-auto-gain` keeps
     camera.json's gain). Both are named in the line it prints at the start.
   - **The gains are gentle on purpose** (kp_y 0.1, kd_y 0.25, kp_z 0.2,
     kd_z 0.15, max steering 0.2). The 40 cm plane climbed ~2 m after the
     launch at full settle power; with less settle power (then `--settle-throttle`
     0.35-0.45; since 23 Nov the settle uses `--throw-throttle`), trim 0.3 and min 0.15 the climb fell to ~0.8 m. The launcher makes the launch
     repeatable, so what changes from flight to flight is the controller and
     the light. Best flights: fly_164853 (6 px from the target), fly_164340
     (15 px); see docs/presentation.
   - `--flight-s 6`: seconds of guided flight before the motors go off.
   - **Don't add `--motion-colour`**: a far plane's colours fade, and it
     stopped the tracker following it by movement (18 Nov: fly_170512 3 of 75
     frames tracked after the colour went, 57 without it; fly_172523 flown
     without it passed within 10 px of the target).
   - `--throw-throttle` (0.7-1.0) only sets the motors while the plane is
     held; `--left-motor` / `--right-motor` also only act then, not in the air.
   - Ctrl+C stops it at once (zero throttle, centred steering). Press it once
     and wait for the `Video ...` and `Tracker ...` lines.
   - **Light warning:** on its first frames fly.py classifies the light
     (camera gain, colour gains, brightness, as pick_config.py does) and warns
     when the colour file was tuned for another light, when the picture is
     very bright for the locked settings, or when it has got **dark**
     (median brightness under 110: on 18 Nov the evening flights at 99-101
     never found the plane). Then stop and redo step 2.
     `--colour-check` also warns when the colour cue finds no wing pair in the
     plane's first second in view. The light and the colour file go into
     `fly_<time>.json` ("flight"), with the target, `--horizon-y` and
     `--max-steering`.
   - After a battery swap, pair again (step 5).
8. **Look at the flight** (Pi, straight after it): a frame sheet, one picture
   with every few frames labelled with the tracker (tracking + colour / motion,
   coasting, lost), the commanded throttle and steering, the plane's width and
   the controller's notes. Use the run name `fly.py` printed (`Log: .../fly_<time>.csv`):
   ```bash
   .venv-cam/bin/python tools/flight_sheet.py fly_143738           # -> ~/recordings/fly_143738_sheet.jpg
   .venv-cam/bin/python tools/flight_sheet.py fly_143738 --zoom    # cropped round the plane's path
   ```
   then on the laptop: `scp pi5:recordings/fly_143738_sheet.jpg .` and open
   it. How to read it: "Frame sheet of a flight" below.
9. **Copy the runs home** (laptop). Every day's recordings sit in one folder
   on the Pi, so copy by time, e.g. today's afternoon flights:
   ```bash
   rsync -a 'pi5:recordings/fly_17*' data/venue_18nov/flights/
   ```
10. **Score the flights** (laptop): where each landed, the miss from the
   target, time tracked by colour / motion / coasting, steering at the cap,
   and whether the tracker lost the plane before it landed:
   ```bash
   ../30.114_2D_ubuntu_handoff/.venv-train/bin/python tools/score_flight.py --all data/venue_18nov/flights/     # a table
   ../30.114_2D_ubuntu_handoff/.venv-train/bin/python tools/score_flight.py data/venue_18nov/flights/fly_172523.csv --json s.json
   ```
   After the last frame the tracker measured, the plane is followed on the
   saved pictures (`--save-frames 3`, else the video). Touchdown = first point
   at the floor line (`--horizon-y`) after which it stops dropping. Miss is
   in full-size pixels and degrees (focal 1770 px); in metres at
   `--target-range`, else at the plane's own range from its width
   (`--span 0.30`, an estimate).
   To replay a flight with other settings: `python3 pi/fly.py --video
   data/.../fly_<time>.mp4 --release-at 1.0 --no-connect ...` (it scales the
   half-size video back up using the flight's `.json`).

**Flying by hand** with the same plane (laptop window, letting go of a key
stops the motors): `../30.114_2D_ubuntu_handoff/.venv-train/bin/python
tools/pilot.py --arm --control config/control_plane2.json --steer 0.3
--max-steering 0.4` (pair the receiver first, step 5). See "Flying
(controller)" below.

What the flags do: `pi/fly.py --help`, and "Flying (controller)" and "Colour
files per light" below. The numbers above are from the 20 Nov flights, not
final.

## Setup (laptop)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Only for the experimental YOLO detector (training and scoring on the laptop,
~2 GB; not in requirements.txt): `pip install ultralytics` plus a CUDA build
of PyTorch if there's an NVIDIA GPU (this laptop: RTX 4060). The Pi doesn't
need either, see [YOLO](#learned-detector-yolo-experimental) below.

## On the Pi

The early recordings (pi5) used a **Camera Module 3 Wide** (`imx708_wide`, ~102° across; pi5, which flies, has the standard module, focal ~1770 px - see below), so
things look about half as big as with the standard module: a 30 cm wingspan
is ~28 px across at 10 m in a 2304-wide frame.

Setup (once): `sudo apt install python3-opencv` (Picamera2 comes with the OS).
Don't `pip install` into the system Python.

Two Pis are in use (SSH aliases in the laptop's `~/.ssh/config`):

- `pi5` (Pi 5, 8 GB, with a **Hailo-8** AI board fitted; `hailo-all`
  installed and working; our model runs on it, docs/TUNING_LOG.md 3.10g):
  **the Pi that goes on the dog**, so
  tracking, `fly.py` and the DAC run here. `~/30.114_2D` is still an older
  copy (before the controller and YOLO work) and there's no system OpenCV.
  The current code runs from `~/yolo_test` instead (copied from the laptop,
  plus flight08 and the .onnx models), with two venvs there:
  `.venv` (opencv-python-headless + numpy, for replays) and `.venv-cam`
  (made with `--system-site-packages` so it also sees Picamera2; OpenCV
  installed `--no-deps` on top of the system numpy, plus pytest). Run the live
  scripts as `~/yolo_test/.venv-cam/bin/python pi/live_track.py ...`. Its
  `~/recordings/camera.json` was made indoors (5 Nov), so redo
  `record.py check` at the venue. Delete `~/yolo_test` to undo all of it.
  **Its camera is the standard Camera Module 3** (`imx708`, ~66° across),
  not the Wide one above: the plane looks ~1.9× bigger than in the clips and
  `camera.focal_px` should be ~1770, not 933. Swap in the Wide camera or
  recalibrate (docs/CONTROL.md item 5) with a checkerboard clip:
  `python3 pi/record.py rec -t 30 --prefix calib`, then on the laptop
  `python tools/calibrate_camera.py data/calib01.mp4 --corners 9x6 --square-mm 30`.
  It prints the focal length, field of view, distortion and the value to put
  in `config/control.json`; on a synthetic clip with a known 1770 px it gave
  1775 px. Its docstring says how to film the board.
- `pi5` (`tring-rpi5`): the Pi used to record the flights so far;
  recordings live in its `~/recordings/`.

### Live view on the laptop

`python tools/pi_view.py` (`--locked` for the venue's camera settings,
`--host pi5` for the other Pi) shows the Pi camera in a window, like
`rpicam-hello`. The picture is streamed down the ssh connection, so nothing
needs installing. Use it to aim the camera. Click a point to print it as `--target-px x,y`
for `fly.py`. Close it (q) before running anything else that uses the camera.
Send mode (`--send`, or press `t` in the window; the bottom line shows which
mode is on): each click also saves the point on the Pi at once, in
`~/recordings/target.txt`, drawn as a green ring (yellow while sending, red if
it failed). Then `fly.py --target-px saved` (and `scene_check.py --target-px
saved`) fly to the last point clicked, with no copying of numbers; fly.py
prints `Target from ~/recordings/target.txt: x,y` and stops if the file is missing.
`--track CONFIG` also runs the tracker on the live picture (on the laptop) with
the flight settings by default (`--flight-settings`: the plane checker v5
`.onnx`, static mask, motion leash 60 and the other flight flags; the
live_track.py tracker flags such as `--motion-leash` or `--verify` override
them), so it shows what the flight tracker would do. `--raw-track` uses only
the colour file's settings, as before.

### Venue colour settings

`config/detector_venue.json` = `config/detector.json` with one change:
`wing_right.colour.v_lo` 183 -> 100. In the indoor hall on 7 Nov 2026
(locked settings: shutter 4000 us, gain 10.3), the green wing came out at
brightness 119-151, so the tracker only ever found the pink wing and never
started a track. With 100, both wings pair and live tracking held the plane
on 234 of 236 frames. Pass it to every live script there:
`--config config/detector_venue.json` (fly.py, live_track.py). Check again
after `record.py check` in different light, with `tools/pi_view.py --locked`
and a short `live_track.py` run.

**Plane 2** (`config/detector_plane2.json`, 7 Nov 2026): pink left wing, a
yellower green right wing. Same as the venue file except the wing colours:
left hue 160-7 (s >= 90, v >= 80), right hue 58-82 (s >= 60, v >= 70); the
brightness limits were lowered when the hall lights dimmed (pink was at 100-116).
Measured there: pink hue 166-168, green hue 66-71 (brightness 110-154), so
the venue file found only the pink wing. Live check at rest: 174 of 176
frames tracked by colour. Use `--config config/detector_plane2.json`
and `--control config/control_plane2.json` (wingspan 0.30 m; plane 1 is 0.22 m).

### Recording

```
python3 pi/record.py check                 # at the venue: measure light, lock settings
python3 pi/record.py rec --note "pink/lime wings, cloudy"
python3 pi/record.py rec --prefix empty -t 5 --note "empty scene"
python3 pi/record.py rec --prefix static -t 5 --note "held still, 5 m"
python3 pi/record.py list
```

Clips go to `~/recordings/` as `flight01.mp4` (next free number) plus
`flight01_pts.txt` (frame times), `flight01.json` (settings + note) and a
line in `log.csv`. After each clip it reports dropped frames. `check` keeps
the brightness auto-exposure picks but caps the shutter at 4 ms (no motion
blur), raising the gain to compensate; it warns if the gain hits its limit
(scene too dark). Defaults: 2304×1296, 30 fps, 20 Mbps, focus 5 m
(`--focus-m`). Copy to the laptop with `scp pi5:~/recordings/flight01* data/`.

### Colour check (laptop or Pi)

```
python tools/colour_check.py data/empty01.mp4 --save check.png
```

Run it on a few seconds of the empty venue. For common tape colours and your
current settings it reports SAFE / ok / RISKY, the biggest false blob and
where it is; `check.png` shows what each colour picked up. It warns if the
picture is too dark to judge.

### Live tracking

```
python3 pi/live_track.py --seconds 20
```

Uses the locked camera settings from `~/recordings/camera.json`, prints fps,
tracker time, latency and the plane's position twice a second, and logs every
frame to `~/recordings/live_<time>.csv`. `--video clip.mp4` runs the same loop
on a recording (`--pace` plays it at the real 30 fps, so timings match a live
run). `--learned model.onnx` adds YOLO in a background thread (see "Learned
detector" below). See docs/TRACKER.md section 6 for connecting the controller.

### Flying (controller)

```
python3 pi/dac_check.py --show                 # bench: voltages only (propellers off for real runs)
python3 pi/fly.py                              # dry run: logs commands, DAC untouched
python3 pi/fly.py --arm                        # drives the DAC for real
```

`fly.py` takes the same `--video`, `--pace` and `--learned` options and at
the end prints the time from camera capture to DAC command. On pi5:
44 ms with the tracker searching the whole frame (its slowest state), so ~33 ms
while tracking.

**Recording the flight** (`--save-video`, off by default): also saves what the
camera saw, as `<recordings>/fly_<time>.mp4` next to the log, plus
`fly_<time>_pts.txt` (frame times) and `fly_<time>.json` (camera settings).
The video is half size (1152x648) because the Pi 5 has no video encoder chip,
so it encodes on the CPU, which the tracker also needs. Tested on pi5 (15 s dry runs, 7 Nov 2026):

| | Tracker per frame | Camera capture to DAC command | Frames missed |
|---|---|---|---|
| no video | 19.3 ms | 42.8 ms | - |
| `--save-video` | 19.9 ms | 46.5 ms | 0 (438 of 438 in the video) |
| full size (tried, not used) | ~30 ms | - | up to 70 in 15 s |

**Full-size patches** (`--save-patches`, off by default): the half-size video
loses a far plane's few-pixel wings, so this also saves a full-size square
around the plane (3x its width, 256-512 px) for every frame where the tracker
knows where it is, as `<recordings>/fly_<time>_patches/<frame>_<x0>_<y0>.jpg`
(x0, y0 = the patch's top-left corner in the camera picture). JPEGs are
written in a background thread and dropped rather than waited for. On pi5
(replayed fly_164214 at real speed, 14 Nov 2026): 550 patches, none dropped,
+0.3 ms camera-to-DAC, ~14 MB per 20 s. Use it with `--save-video`.

**Full-size frames** (`--save-frames N`, off by default): also saves every
N-th whole camera picture at full size (2304x1296, JPEG quality 85) as
`<recordings>/fly_<time>_frames/<frame>.jpg`, whatever the tracker is doing -
so it also has the plane before the first lock-on and after a loss, which the
patches miss. Same background thread and dropping as the patches; the
picture is queued after the DAC command. One frame takes ~16-17 ms of CPU to
encode. On pi5, live camera dry run with `--save-video --save-patches` and
the 3.13 tracking settings (15 Nov 2026): tracker 13.2 ms with or without it,
camera-to-DAC 40.7 ms without, 41.5-41.9 ms with N = 1, 2 or 3, none dropped;
~0.3 MB per frame, so N = 3 is ~60 MB and N = 1 ~180 MB per 20 s. Use 3
(10 a second); 1 also kept up but with less spare CPU (TUNING_LOG 3.12).

With the Hailo YOLO on, the numbers are the same. The log's `cam_ms` column is each
frame's camera time since the first frame, the same clock as `_pts.txt`, so log
rows and video frames line up (within 0.1 ms). Replay it with
`python3 pi/fly.py --video <recordings>/fly_<time>.mp4 --target-px x,y`: it sees
the `.json` and scales the frames back up to the camera's size. About 1 MB
per second of flight.

See [docs/CONTROL.md](docs/CONTROL.md) - especially its NEEDS CHECKING list.

**Flying by hand** (`pi/manual.py`, run it in the ssh terminal): W/S throttle
up/down 10%, A/D turn left/right (holds 0.6 s after the last press, then
springs back to centre), X centre, SPACE motors off, Q quit. Dry run unless
`--arm`; `--connect` sends the connect pulse first. Motors off on quit, on any
error, when ssh closes, and `--max-run` s (15) after the first W. Uses the
same turn direction and `--left-motor` / `--right-motor` trims as fly.py
(`--control` for a plane's file). Logs to `<recordings>/manual_<time>.csv`.

**Hold-to-move** (`tools/pilot.py`, on the laptop): a small window. Hold W =
motors on (1-9 / 0 set the level), hold A / D = turn, let go = off / straight,
Q = quit. A terminal can't do this (no key-up events, only the last key
repeats), so the window starts `pi/manual.py --remote` on the Pi over ssh and
sends the stick positions ~25 times a second. The Pi cuts the motors if they
stop for 0.3 s (wifi drop), after `--max-run` s, and when the window closes or
loses the keyboard. Example:
`python tools/pilot.py --arm --connect --control config/control_plane2.json --left-motor 0.85`.

**Rail launch with the plane out of view** (`--out-of-view`, 24 Nov 2026):
`--static-mask` and the startup scene check are normally turned off for
`--launch throw` / `runway`, because those were set up with the plane sitting in
the picture before the launch, and the mask would learn the plane itself as
scenery. When the launcher is beside or behind the camera (the robot dog) and
the plane only enters the picture once launched, add `--static-mask 1
--out-of-view`: the scene check (~1 s before the run) and the first second of
the arm phase learn the balloon's stand, the barrier rope and posters as
scenery, so the tracker can't lock onto them before the launch or jump to them
later. Keep the plane out of the picture until it is launched. Replays of
24 Nov: fly_160835 went from the stand tracked from 0.07 s to the plane tracked
from its first frame; fly_155358's jump onto the stand was refused. Not fixed:
a plane that flies right onto the stand can still hand the track over to it.
The mask only drops candidates about the size of the scenery learned in that
spot (`tracker.static_mask_width_ratio`, 2 = half to double its width): on
24 Nov (fly_163304) the stand (~60 px) was masked and the plane flying in front
of it at 200-500 px was dropped with it - never tracked.

**Integral (I) terms** (24 Nov 2026, off by default): `--ki-y G` adds
steering per metre-second the plane has spent off the line sideways, `--ki-z G`
takes throttle off per metre-second above it (adds it below). They remove a
steady offset the PD leaves. Anti-windup: built only on real fixes in the guide
phase, clamped to `--i-limit-y` (0.1 steering) / `--i-limit-z` (0.15 throttle),
and frozen while the command is at its limit. Logged per frame as `i_steer` /
`i_throttle` (the last two CSV columns); `tools/flight_sheet.py` shows them.
Starting points and how to tune: README_TUNING.md, "Tuning the I terms".
`--ki-z` does nothing with a constant throttle (min = max).

### Launcher servo (launching from the robot dog)

The rubber-band rail's latch is held by an **MG946R servo driven straight
from the Pi 5's hardware PWM** (`control/servo.py`); `fly.py --launch throw`
opens it at the release moment. Hardware PWM, because a software-timed servo
signal jitters on a busy Pi and the servo twitches while it holds the band.

**Once, on the Pi** (you run it: it's a system setting), then reboot. After
the reboot `pinctrl get 18` should show GPIO18 as PWM0_CHAN2:
```bash
echo "dtoverlay=pwm-2chan,pin=18,func=2,pin2=19,func2=2" | sudo tee -a /boot/firmware/config.txt
sudo reboot
```

**Wiring:** servo signal (orange) -> GPIO 18 (physical pin 12; it is also
the I2S PCM_CLK pin, so no I2S audio device alongside); servo power
(red / brown) from the external 5-6 V supply; that supply's ground joined to
a Pi GND (e.g. physical pin 34). GPIO 12, 13, 18 and 19 have hardware PWM.
Until 24 Nov 2026 the servo was on GPIO 12 (pin 32, overlay `pin=12,func=4,pin2=13,func2=4`).

**On the robot dog** (the Pi powered through a USB-PD module that takes its
power from the dog, the servo from the dog's 5 V):
- Servo red -> the dog's 5 V, servo **brown -> the dog's GND next to it**, so
  the servo's current (up to ~2.5 A at stall) returns to the dog directly and
  not through the Pi's ground pins and the USB-C cable.
- The Pi's GND and the dog's GND must be the same point for the signal to
  work. USB-PD modules normally pass ground straight through: with
  everything off, check Pi GND (pin 34) to the dog's 5 V ground with a
  multimeter. ~0 ohm = already joined; open = add one thin wire between them.
- A 470-1000 uF capacitor across the servo's 5 V and GND, at the servo,
  stops the dog's 5 V dipping when the servo starts moving. Check the dog's
  5 V can give ~3 A for the servo on top of whatever else it feeds.
- The Pi's 3.3 V signal drives the MG946R without a level shifter.

**Bench** (Pi, in `~/yolo_test`; propellers off):
```bash
.venv-cam/bin/python pi/servo.py status        # PWM found? enabled? at what angle?
.venv-cam/bin/python pi/servo.py test          # hold -> release -> hold (band UNLOADED; asks first)
.venv-cam/bin/python pi/servo.py angle 90      # find the right hold / release angles
.venv-cam/bin/python pi/servo.py hold          # latch closed: ONLY THEN load the band
```
**Continuous-rotation ("360 deg") servo** (e.g. a "360" MG996R, 24 Nov 2026:
it spins non-stop, the other way when the angle flips). **This is now the
default** (`"continuous": true` in `"launcher"`; `--positional` /
`--servo-positional` for a 180 deg servo): hold = the stop pulse (1500 us, no
movement), release = spin at `spin_us` (2000) for `spin_s` (**1.1 s**) and
stop, timed in the background so the camera loop never waits. **The launcher
resets itself** `reset_after_s` (**3 s**) after each release: a spin the other
way (1000 us) for `rewind_s` (**0.95 s**). Bench 24 Nov: +1.1 s opens the
latch, -0.95 s resets it.
**A stopped continuous servo gives no holding torque** - the band must be held
by the latch's shape, not by the servo.
```bash
.venv-cam/bin/python pi/servo.py stop --continuous              # creeps? trim --stop-us 1490 / 1510 ...
.venv-cam/bin/python pi/servo.py spin 0.3 --continuous          # find the spin time that just opens the latch
.venv-cam/bin/python pi/servo.py spin -0.3 --continuous         # back the other way
.venv-cam/bin/python pi/servo.py test --continuous --spin-s 0.3 # stop, release spin, rewind (band UNLOADED)
```
In `fly.py`: `--servo-pin 18` (continuous, 1.1 s release, reset 3 s later by
default; `--servo-spin-s`, `--servo-rewind-s`, `--servo-reset-after` (0 = never),
`--servo-spin-us 1000` (release the other way), `--servo-stop-us` change it).
If the run ends before the reset, fly.py waits for it. By hand:
`pi/servo.py rewind` (-0.95 s). The release moment (settle and
`--find-within` timers) is the START of the 1.1 s spin: the latch opens part way
through, so give `--settle` / `--find-within` about 1.1 s extra.
`--launch-throttle F` sets the power while held and during the settle
(default 1.0).

Defaults: hold 0 deg, release 180 deg, pulses 500-2400 us (as the ESP32 test
sketch). Change them with `--hold` / `--release` / `--min-us` / `--max-us`, or
put them in the control file's `"launcher"` section.

- **Before anything sets it, the servo has no signal and is limp** - while the
  Pi boots, and after `pi/servo.py off`. The PWM keeps its last setting after
  a program exits, so `hold` set once stays even if fly.py crashes.
  **Load the band only after `pi/servo.py hold`.**
- **Pushbutton (optional):** a button between **GPIO 16 (physical pin 36)**
  and **3V3 (pin 1 or 17)**; the Pi's internal pull-down keeps it low, so
  no resistor is needed. Each press (debounced, counted once until let go)
  toggles the latch: holding -> release, anything else (released, limp, in
  between) -> hold. On the bench, Ctrl+C ends it and the servo stays where
  it is:
  ```bash
  .venv-cam/bin/python pi/servo.py button        # asks first; --button-pin to use another GPIO
  ```
  In `fly.py`, add `--button-pin 16`: a press **while the motors spin up
  with the plane held releases it at once** (the flight goes on from that
  moment: settle, then guidance); a press before the motors are on is
  ignored; after the release a press toggles the latch (e.g. back to hold
  for reloading). Add `--wait-button` for **no timed release at all**: the
  motors spin up and the plane goes only when you press; never pressed =
  motors off at `--max-run`, latch never opened. `--button-at 1.4` fakes a
  press in a dry run or `--video` replay.
- `fly.py --servo-pin 18` checks the servo reads back as holding before
  anything else, releases it only with `--arm` (a dry run or `--video` replay
  prints the moves instead), and puts it back at hold after the run.

**Flying with it** (Pi): motors at full for `--spinup` s while the plane is
held, release, `--settle` s straight, then guidance; motors off if the plane
isn't tracked within `--find-within` s of the release. Without the static
mask (the plane may be in view from the start). `--target-px` comes from the
ball finder (built, `vision/ball_finder.py`, not yet wired into fly.py) or a click:
```bash
.venv-cam/bin/python pi/fly.py --arm --save-video --save-patches --save-frames 3 --no-connect --launch throw --servo-pin 18 --spinup 1.5 --settle 0.25 --find-within 1.0 --max-run 10 --horizon-y $HOR --target-px $TGT --config $CFG --control config/control_plane2.json --search-scale 0.25 --relax-tracking --motion-leash 60 --verify-motion --colour-rescue --bank-pairs --width-hold --full-size-below 120 --max-steering 0.3 --hold-frames 12 --rest-frames 4 --min-throttle 1.0 --max-range-rate 8 --roll-range 60 --bank-limit 25 --bank-level 0.015 --lost-grace 2
```
With the button instead of the timer: add `--button-pin 16 --wait-button`
(and leave out `--spinup`). Not yet flown: the servo code is tested on a
simulated PWM and in dry runs only; the button input was opened on pi5's
GPIO 16 with nothing wired (18 Nov 2026).

### Frame sheet of a flight (`tools/flight_sheet.py`, 24 Nov 2026)

One picture per flight: the saved frames (`--save-frames 3`) in a grid, each
labelled with the time from the release, the phase, the tracker (red circle =
TRACKING with its cue colour / motion / learned, yellow = COASTING, the
filter's guess, grey = LOST), the commanded throttle (bar) and steering
(gauge, L/R), the plane's width / range / roll and the controller's note
(lost grace, bank limit, ...). Green cross = the target, dots = the last 1 s of
the path. The top lines: the settings, frames tracked by cue, when the plane was
last seen, the closest approach to the target in the picture, light-check and
target warnings. Works on the Pi and the laptop:
```bash
.venv-cam/bin/python tools/flight_sheet.py fly_143738          # ~/recordings/fly_143738_sheet.jpg
.venv-cam/bin/python tools/flight_sheet.py fly_143738 --zoom   # crop round the plane's path
.venv-cam/bin/python tools/flight_sheet.py fly_143738 --from -0.5 --to 4 --tiles 24
```
Copy it to the laptop to look at it: `scp pi5:recordings/fly_143738_sheet.jpg .`
On the laptop (for runs already copied home):
`../30.114_2D_ubuntu_handoff/.venv-train/bin/python tools/flight_sheet.py data/venue_24nov/flights/fly_143738`.

**Reading a tile** (top to bottom):

| Part | What it says |
|---|---|
| `+1.43 s` | time from the release (throw-in: the plane first seen; rail launch: the servo spin starting) |
| `GUIDE` etc. | phase: ARM, SPINUP / WAIT (before the release), SETTLE (straight after it), GUIDE, DONE |
| `TRACKING colour` (red) | a fix this frame, and the cue that made it: colour, motion or learned |
| `COASTING (guess)` (yellow) | no fix: the filter's prediction (a few frames is normal; long runs = losing it) |
| `LOST` (grey) | no plane |
| `thr` bar | commanded throttle, 0..1 |
| `steer` gauge | commanded steering, filled to the side it steers (L / R) and the value |
| `w 61px range 8.2m roll -62` | plane width in the picture, range estimate, wing roll reading |
| orange text | the controller's note: lost grace, left the picture, bank limit, held at the cap, ... |
| green cross / dots | the target / the plane's path over the last 1 s |

**Header:** settings (launch, colour file, camera lock, target, gains), frames
tracked after the release by cue, when the plane was last seen, the closest
approach to the target **in the picture** (not a hit unless it's at the
target's range), and warnings (light check; red when the target is `0,0`).

**Options:** `--zoom` (crop round the path), `--from S` / `--to S` (seconds
from the release; default 0.3 s before the plane first appears to 0.5 s after
it was last seen), `--all` (the whole run), `--tiles 16`, `--cols 4`,
`--tile-width 640`, `--path 1.0` (seconds of path dots), `-o file.jpg`.
It needs the saved frames (`fly.py --save-frames 3`); without them it uses the
video, whose frames can be a few off the log.

### Power use (measured on pi5, 21 Nov 2026)

The Pi 5's power chip reports its own supply lines (`vcgencmd
pmic_read_adc`); the AI hat (no power sensor), fan and USB are not included.
Sampled 4 times a second (`~/power_test/power_sample.py` on the Pi):

| Load | Pi supply lines, mean | peak | lowest input voltage |
|---|---|---|---|
| idle | 1.7 W | 2.8 W | 5.06 V |
| fly.py dry run, all saving on | 4.5-6 W while running | 7.0 W | 5.02 V |
| all 4 cores flat out + camera + YOLO on the hat, 60 s | 6.2 W | 8.3 W | 5.01 V |

No undervoltage or throttling (`vcgencmd get_throttled` = 0x0). With the hat
(~2.5 W under load, Hailo's figure), fan, USB and conversion losses the
total at the 5 V input is about **10-11 W at the peak of a flight and
~14 W at most** (~2.8 A): a 5 V 3 A supply is the minimum, the official
27 W (5 V 5 A) one has room to spare. Measure the real total with an inline
USB-C meter or a DC clamp on one wire of the supply.

### Speed test

```
python3 pi/benchmark.py                    # live camera
python3 pi/benchmark.py --video clip.mp4   # any machine
```

## Target ball (colour-cycle finder)

The target is a self-lit ball whose colour is switched by remote.
`vision/ball_finder.py` finds it without YOLO: it follows every brightly
coloured blob and marks one as the ball once the same blob has shown 3
clearly different colours (e.g. red -> green -> blue). Nothing else in the
hall changes colour on the spot, so a red shirt or a blue sign never counts.
It handles light spill (walls lit by the ball), a ball cut in pieces, a
moving camera, the ball switched off for a few seconds, and white once
confirmed. Try it on a clip:

```bash
python3 tools/ball_find.py IMG_2167.MOV --video      # summary, contact sheet, annotated video in results/ball/
```

Not yet wired into `fly.py`: the target is still `--target-px` (a click in
`tools/pi_view.py`).

## Single marker or two wings

How the plane is marked is one setting, `plane_mode`, at the top of
`config/detector.json`:

- `"single"` — one colour marker (e.g. a tape strip on the tail).
- `"wings"` — each wing in its own colour (default ranges: pink left, lime
  right). A left/right pair gives the plane's centre (midpoint), its **roll**
  (tilt of the line between them, + = right wing down) and the apparent
  wingspan (their separation, which shrinks with distance).

Switch it by editing the file or by pressing `m` in the tuning tool (then `s`
to save). The labelling tool and the scorer follow the same setting.

## Labelling a video

Put the video (and its `_pts.txt` timestamp file, if recorded with
`--save-pts`) in `data/`, then:

```
python tools/label_tool.py data/flight01.mp4
```

Two windows open: the video, and a zoom window that magnifies the area under
the cursor. What you label follows `plane_mode`: the plane + target, or the
left wing + right wing + target. Override it with `--mode single` or
`--mode wings`.

| Key / mouse | Action |
|---|---|
| Enter | accept the suggested (yellow) boxes and jump `step` frames |
| `g` | box suggestions on / off |
| drag | box around the object |
| click | mark the centre only |
| right-click / `x` | delete the label on this frame |
| `a` / `d` | back / forward 1 frame |
| `A` / `D` | back / forward `step` frames (default 5, change with `[` `]`) |
| space | play / pause |
| `t` | switch what you're labelling (plane / wings / target) |
| `r` | repeat the previous label on this frame |
| `n` | mark "not visible" on this frame |
| `f` | auto-advance by `step` after each label (wings: left → right → next frame) |
| `e` | export CSV now |
| `h` | help |
| Esc | save, export and quit |
| click the bottom bar | jump to that point in the video |

You can also click/drag inside the **zoom window** for precise labels — it
stops following the cursor while you're in it.

**Box suggestions.** On a frame with no label yet, the tool follows each box
from its most recent label and shows where it thinks it went (yellow box,
"SUGGESTED - Enter to accept"). Check it, then press Enter to accept and move
on, or drag a new box to replace it. Suggestions come from template matching
(`tools/suggest.py`): they use only what the box looked like, not the
detector's colour settings, so accepted labels still test the detector
independently — as long as you actually check them. No suggestion appears
when the match is poor, the last label is more than 60 frames back, the
object was marked not visible, or a moving box suddenly freezes (it has
latched onto background).

Suggested workflow: label the target once (press `t` until it says TARGET,
box it, `t` back). Set the step to ~10 (`]`). Box the plane on the first
frame, then press Enter on each step while the suggestions look right,
redrawing any that don't; drop to a smaller step only where it moves
suddenly. Without suggestions, turn on auto-advance (`f`) and box the plane
every step until it lands. In wings mode, box the left wing then the right wing;
it moves on after the right one. Mark `n` on the first frame where you can no
longer see it. With both wings labelled, the status bar shows the roll.

### Outputs

- `labels/flight01.json` — your keyframes. Saved after every change; reopening
  the video loads them again.
- `labels/flight01.csv` — one row per frame: `frame, t_ms`, then
  `cx, cy, w, h, src` for each of `plane`, `wing_left`, `wing_right` and
  `target` (pixels in the full-size video; unused ones stay blank). `src` is `key` (you labelled it), `interp` (filled in between two
  labels), `hold` (target copied from its nearest label), `hidden`, or blank
  (unknown).

## Detector

Finds candidates for the plane in each frame using two separate cues, plus the
target:

- **colour** — pixels inside the marker's HSV range. For retroreflective tape
  (with a light by the lens), open S fully and set V high so it picks the
  brightest pixels. In wings mode each wing has its own range, and the
  candidates are left/right *pairs* that pass the pairing rules: left of the
  right wing, similar size, a sensible distance apart for their size, and
  roll under `max_roll_deg`. A lone blob of one colour (e.g. a pink bag) is
  never reported as the plane.
- **motion** — pixels that differ from a learned picture of the empty scene
  (the camera is still). Needs a couple of seconds of empty frames before
  launch to learn the background.
- **target** — the biggest round blob in the ball's colour range.

The settings in `config/detector.json` are starting guesses. Tune them on real
footage:

```
python tools/tune_detector.py data/flight01.mp4
```

| Key / mouse | Action |
|---|---|
| `m` | switch plane marking: single ↔ wings |
| `1` | sliders for the single marker / the left wing |
| `2` | sliders for the right wing (wings mode) |
| `3` | sliders for the target |
| `4` | sliders for motion |
| `5` | wing pairing rules (wings mode) |
| click the video | show the HSV colour under the cursor |
| `c` | centre the colour range on the last clicked colour |
| space, `a` `d`, `A` `D` | play/pause, step 1, step 10 |
| `s` | save settings to `config/detector.json` |
| Esc | quit (twice if unsaved) |

Drawn on the video: green = colour candidates (thick = biggest), magenta =
motion candidates, orange circle = target, white cross = your label. In wings
mode: pink / lime boxes = left / right wing candidates, white line = best
pair, with its roll in the status bar. The mask window shows which pixels
pass the settings you're editing.

Tuning tips: click the tape and press `c` for a starting range, then widen or
narrow it until the tape is solid white in the mask and the background is
black. Check frames near the start *and* the end of the flight — the tape
looks different when it's small. Keep `open px` at 0 for the plane, or it
erases the plane when it's far away. Wings seen from behind are long thin
slivers, so keep their `max aspect` high (default 40).

### Scoring

```
python tools/run_detector.py data/flight01.mp4
```

Runs every frame with no memory (the biggest blob wins) and, if
`labels/flight01.csv` exists, prints how often each cue found the plane,
split by how big the plane looked (bigger = closer). The `(any)` lines show
whether the plane was *anywhere* among the candidates — the best a tracker
could do by picking the right one. A big gap between `colour` and
`colour (any)` means something else in the scene is being picked over the
plane. In wings mode it also scores each wing on its own and the roll error
(degrees), both from the pair line and from the wing blobs' own tilt.

## Tracker

`vision/tracker.py` adds memory to the detector. Each frame it **predicts**
where the plane should be (Kalman filter, constant-velocity model), runs the
detector only in a **search window** around that, **chooses** the candidate
that fits the prediction best (colour preferred over motion; the optional
YOLO detector, if switched on, sits in between), and **updates**. With nothing acceptable it coasts on the prediction, and after
too many misses it gives up and searches the whole frame again. A track
starts once colour sees the plane steadily for 3 frames (it's big and close
at launch).

It reports, per frame: position, velocity, apparent width (shrinks with
distance), roll and roll rate (wings mode; `None` once the roll hasn't been
measured for ~0.25 s), position uncertainty, and which cue was used.

Motion candidates must look like the plane: no bigger than ~2.5x its
expected width, and not much taller than wide (people walking behind are
tall blobs; in flight02 one dragged an earlier version off the plane).

```
python tools/run_detector.py data/flight02.mp4   # baseline, for comparison
python tools/run_tracker.py data/flight02.mp4
python tools/tune_tracker.py data/flight02.mp4 data/flight07.mp4
```

Settings live in a `"tracker"` section of `config/detector.json` (any you
leave out use the defaults at the top of `vision/tracker.py`).

### Watching it

```
python tools/view_tracker.py data/flight13.mp4
```

Plays the video with the tracker's decisions drawn on and saves it as
`results/flight13_tracked.mp4` (half size; `--scale 1` for full,
`--no-show` to only save). Space pauses; while paused any key steps one
frame; q quits. The status bar is green while tracking, orange while
coasting, red while searching. Drawn: yellow = search window, green /
magenta box = the colour / motion measurement used, grey = other plane-like
moving blobs, white cross + ring = estimate and its uncertainty, white line
= roll, cyan arrow = velocity (0.2 s ahead), cyan trail = last second,
small white x = your label.

## Learned detector (YOLO, experimental)

**Off by default.** With it off, the tracker behaves exactly as before. Full
story, numbers and decisions: [docs/TUNING_LOG.md](docs/TUNING_LOG.md)
sections 3.10-3.10k.

**What it is.** A small YOLO11n model trained to recognise *this plane's
shape* (one class, "plane"). Colour needs the wing colours, and motion can't
tell the plane from its shadow or a person. YOLO is a third way of spotting
the plane, and it is tried in between them:

1. colour in the search window: if it fits, use it (YOLO isn't run);
2. otherwise YOLO on the search window: a box near the prediction is used;
3. otherwise motion; otherwise coast.

It only gives position (no width, no roll). It never sees the whole frame:
the tracker's search window is cut out at full resolution and YOLO resizes it
to its input size (320 px, or 224 px for the Pi). It doesn't run while
searching, so it can't start or restart a track.

**What it does (held-out flights).** On today's flights, with the current
settings, it changes nothing: the tracker is already ~99% with no wrong
frames. It's a safety net. With weakened wing colour it removed every wrong
frame on flights 02, 07 and 08, including flight08's shadow (32 → 0). At
10-20 px it found the plane in 128/159 crops where colour found 0/159.

**Building it (laptop).**

```
python tools/yolo_dataset.py                      # crops + labels, one fold per held-out flight
python tools/yolo_train.py --epochs 40 --device 0 # one model per fold (~10 min each on the GPU)
python tools/yolo_eval.py --part both --extra     # scores each flight with the model that never saw it
```

Everything goes to `results/yolo/` (git-ignored). Training runs one fold at
a time: running several at once ran out of GPU memory.

Experimental, for roll (TUNING_LOG 3.10i; not used by the tracker): a
two-class model, one box per wing:

```
python tools/yolo_dataset.py --wings --images-from results/yolo/data   # same crops, wing labels
python tools/yolo_train.py --wings --folds flight08 --epochs 40 --device 0 --degrees 30
python tools/yolo_roll_eval.py results/yolo/runs/wings_flight08_rot30/weights/last.pt
```

**Exporting for the Pi.** The Pi runs `.onnx` models with plain OpenCV
(`cv2.dnn`), so it needs no PyTorch:

```
python -c "from ultralytics import YOLO; YOLO('results/yolo/runs/fold_flight08/weights/last.pt').export(format='onnx', imgsz=224, opset=12)"
```

Give `vision/learned.py` a `.onnx` file and it uses OpenCV, or a `.pt` file
and it uses ultralytics; the boxes match to within 0.5 px. The input size is
fixed when exporting, so `learned_imgsz` must match it.

**Tracker settings** (in the `"tracker"` section of `config/detector.json`):

| Setting | Default | Meaning |
|---|---|---|
| `learned_weights` | `null` | path to the model; `null` = off |
| `learned_conf` | 0.25 | minimum YOLO confidence |
| `learned_imgsz` | 320 | input size (must match the export) |
| `learned_pos_px` | 3.0 | how much its position is trusted (like `motion_pos_px`) |
| `learned_every` | 1 | in-line mode: run only every N-th frame (1 = every frame) |
| `learned_async` | false | run it in a background thread (the Pi setting) |
| `learned_sim_lag` | 0 | testing only: fake background answers exactly N frames late |
| `learned_max_age_s` | 0.2 | ignore background answers older than this |
| `reacquire_s` | 0 | re-finding: for this long after a track is dropped, YOLO looks where the plane should be (0 = off; TUNING_LOG 3.10j) |
| `reacquire_grow_px` | 50 | that window grows this many px per second... |
| `reacquire_widths` | 12 | ...but stays under this many plane widths (and `reacquire_max_window`, 480 px) |
| `reacquire_frames` | 2 | boxes in a row that must agree before the track restarts |
| `learned_veto_frames` | 0 | veto: drop the track after this many frames in a row where YOLO looked and saw nothing while only motion held it (0 = off; 5 with `reacquire_s` 2 worked on the laptop and the Pi, TUNING_LOG 3.10k) |
| `learned_veto_min_width` | 20 | ...only for planes at least this many px wide, by the width colour or YOLO last measured (YOLO misses smaller ones) |

`python tools/run_tracker.py data/flight08.mp4 --learned <weights>` switches
it on for one run without editing the config.

**On the Pi 5 CPU** (pi5, flight08; `tools/pi_yolo_bench.py`):

| Mode | Tracker time per frame | Frames over 33 ms | Notes |
|---|---|---|---|
| no YOLO | ~10 ms | 0 | |
| in-line, 320 px | ~47 ms when it runs | most | too slow; every-N only means fewer late frames |
| background, 320 px | ~10 ms | 0 | answers ~2 frames late |
| **background, 224 px** | **~9 ms** | **0** | **answers 1 frame late (97%), never 3+, even with a core kept busy** |

**On the Hailo-8 board** (pi5): the model has to be converted to a `.hef`.
Do it yourself on an x86_64 Linux machine, calibrated on our crops:

```
python tools/hailo_export.py results/yolo/runs/fold_flight08/weights/last.pt --out results/yolo/hailo_local/fold08_a
```

This needs a venv with Hailo's Dataflow Compiler: Hailo Developer Zone ->
Software Downloads -> Accelerators, Hailo-8/8L, Dataflow Compiler, x86, Linux:
`hailo_dataflow_compiler-3.33.0-py3-none-linux_x86_64.whl` (3.33.0 matches the
Pi's HailoRT 4.23; the 5.x line is for Hailo-10/15), plus ultralytics 8.4.202.
TUNING_LOG 3.10h lists the exact package versions and two install snags. It
runs on the CPU in ~10-30 min; the calibration crops are
`results/yolo/hailo_calib_no_flight08.zip`, unzipped to `results/yolo/hailo_calib/`.
Copy the `*_hailo_model` folder to the Pi and pass it as the weights
(`--learned results/yolo/hailo_local/fold08_a/last_hailo_model`). It runs
through HailoRT directly, so the Pi needs no ultralytics/PyTorch. 4.5 ms per
call (CPU: 15 ms), and answers always arrive 1 frame late, even with the Pi
overloaded.

Don't use the Ultralytics Platform's Hailo export: it always calibrates on
COCO photos, and how well a model survives that is luck (the same model gave
70 and then 36 of 207 small planes). Converted here, our flight08-fold model
keeps 98 of 207 (CPU: 101), and the result repeats. The Platform-trained model
(`platform_exp/exp.pt`) finds more small planes (112 converted here), but on
flight08 it gives 6 frames ~20 px off where the plane crosses a yellow object
(TUNING_LOG 3.10g/h).

Settings for the Pi CPU: `learned_weights` = the 224 px `.onnx`, `learned_imgsz`
224, `learned_async` true; or just `--learned model.onnx` on `live_track.py`
/ `fly.py`. In the full `fly.py` loop at 30 fps (docs/TUNING_LOG.md 3.10f) it
adds nothing to the capture-to-command time and answers are 1 frame late; only
if the Pi is badly overloaded do they slip to 4-7 frames (too late to use).

**Why it's still off.** Late answers are handled up to ~2 frames, and 224 px
loses almost nothing in detection. But with weakened colour on flight08 some
setups now *lose* the track at one moment, where without YOLO it would have
kept following the shadow. Once lost it can't come back, because only colour
starts a track. Which setups hit it flips with tiny changes, so that one test
can't pick settings. Next step: let YOLO help restart a lost track.

**Things learnt:**
- Replayed `.mp4` scores can differ slightly between machines. The Pi's
  OpenCV has a newer video decoder, and the frames differ by ~1 brightness
  level, which was enough to avoid flight08's shadow failure there.
- YOLO uses `fliplr=0`: flipping images would swap the wing colours.
- The model actually used is `last.pt`, not `best.pt`, so that no choice is
  made by looking at data.


## Colour files per light, plane checker, scenery mask

The venue's light changes over the day, so there is a colour file for each
kind (docs/TUNING_LOG.md 3.11, from all 57 plane-2 recordings):

| File | Light | Camera (record.py check) |
|---|---|---|
| `config/detector_daylight.json` | daylight through the roof | gain ~2.6, bright picture |
| `config/detector_daylight2.json` | bright daylight, camera on the floor (16 Nov) | gain ~7, bright picture |
| `config/detector_lowlight.json` | dusk, dim | gain ~2.6, median brightness < 108 |
| `config/detector_artificial.json` | the hall's lamps, evening | gain ~10-11 |

**The pink-cyan plane** (pink left, cyan right, 17-18 Nov) has its own three
files, tested on every pink-cyan recording (17 Nov daylight: 15 spots, 16
flights, 4 manual clips; 18 Nov: 33 flights, crowd and hold clips) with
checker v5, all checked by eye (docs/TUNING_LOG.md 3.18):

| File | Use it for | Wing limits (pink / cyan) |
|---|---|---|
| `config/detector_pinkblue.json` | bright daylight only; **never under the hall lamps** (its cyan s >= 40 lets the bluish floor merge with the cyan wing: a plane on the floor 0/596 frames) | s >= 40, v >= 120 / s >= 40, v >= 160 |
| `config/detector_pinkblue_lamps.json` | hall lamps with daylight from the windows (afternoon) | s >= 40, v >= 120 / s >= 70, v >= 160 |
| `config/detector_pinkblue_evening.json` | **hall lamps in the evening**, after a fresh `record.py check`; also fine on the 17 Nov daylight data | s >= 40, v >= 100 / s >= 70, v >= 75 |

- Late-evening flights: the evening file found the plane in 65 of 81 test
  frames, the lamp file in 32 (the wings were too dark, pink v ~90-105,
  cyan v ~70-83). 0 false pairs on 70 empty frames.
- Pink is kept at v >= 100: at 80-90 it locked onto a red bag and the red
  "CENTRE" letters next to the tinted glass door at the CAMPUS CENTRE pillar.
- Always fly these with the plane checker (fly.py uses v7 by default) and `--static-mask 1`.
- Three files cover all the light recorded so far. A far plane under 40 px
  standing still (pbspot04, pbspot14) isn't found by any of them.

`pi/pick_config.py` picks one from the live camera (or `--video` a clip):
it reads the locked camera settings and the picture's brightness, counts
false planes for each file with the plane out of view, and with
`--with-plane` how often each finds the plane held in view. By default it
compares the three pink-cyan files with checker v5 (ties go to the lamp file
in "daylight" and the evening file under evening lamps); `--wings pinkgreen`
compares the four pink-green files, and `--configs` adds any others. It warns
when the picture is dark (median brightness under 110) for the locked camera
settings. On fly_173006 (evening, brightness 104) it picked the evening file:
plane found in 17 of 23 frames against 11, no false planes.

Tracker options, all **off** unless you add the flag (`fly.py` and
`live_track.py`), except the plane checker, which `fly.py` turns on by
default since 20 Nov (`plane_checker_v7.hef` on the Pi, `.onnx` elsewhere;
`--no-verify` = off):

- `--verify results/verifier/models/plane_checker_v7.hef` - **plane checker**
  (`vision/verifier.py`): a small YOLO classifier on the Hailo-8 (~1 ms)
  looks at each colour wing pair and drops ones that aren't the plane
  (posters, lettering, people). YOLO as a checker of colour, not as the
  tracker. `.onnx` runs on the CPU instead. Retrain it with new clips with
  `tools/checker_train.py` (crops -> build -> train -> test; e.g. a new
  place, light or plane colour) and rebuild the `.hef` with
  `tools/hailo_export_checker.py` (needs the Hailo DFC venv; always pass
  `--all-calib --opt-level 1`: without them the converter calibrated on
  only 64 crops and v5 on the hat accepted 17% of not-plane crops, against
  1% on the laptop). **v7 (20 Nov) is the one to use**: v6 and v7 add the
  20 Nov flights, and v7 also the launcher's close pass (the plane 1.5-5 m
  away, 135-450 px wide), which v6 scored ~0.01 so the track started late or
  never. Fair test, with a copy of v7 trained without two of the flights:
  on those flights' crops it accepted 94% of the plane crops (238/252)
  against ~57% for v6, and rejected 100% of the not-plane crops; both
  reject 100% of a crowd clip, and the older held-out sets stay at ~98%.
  The flying v7 (trained on all 20 Nov flights) gives the same answers on
  the hat as its `.onnx`. On those two launches the fair copy locked 3
  frames after the plane appeared (the fastest the 3-frame start allows);
  v6 took 5 frames on one, and on the other never locked in the real
  flight. v5 (17 Nov) rejects the red shirt behind the glass
  door that v4 accepted; `plane_checker.*` is still v3 (16 Nov).
- `--static-mask 1` - **scenery mask**: while searching, skip colour pairs
  that have stayed in one spot for 1 s. For its first second it only learns
  the scene, so it is for `--launch throw-in` only (`fly.py` turns it off
  otherwise). It never drops a plane already being tracked.
- `--search-scale 0.25` - search the whole picture at quarter size while
  waiting for the plane. Use it with `--verify`. With all three on, the Pi
  stays at ~12-20 ms per frame and ~15-21 ms from picture to DAC on replayed
  flights (TUNING_LOG 3.11).
- `--full-size-below 60` - while following a plane narrower than 60 px (far
  away), look at its window at full size instead of half. A far plane's wings
  are only a few pixels wide, and halving the picture blurs them into the
  background: on test pictures this about doubled how often a far plane was
  found, for ~0.1-0.3 ms per frame on the Pi (TUNING_LOG 3.12).
- `--motion-leash 60` - motion may keep the track for at most 60 frames after
  colour last saw the plane. Without a leash motion wandered onto the floor,
  walls and people (mostly after landing): wrong motion runs 18 -> 3 with 8
  on the pink-green recordings (TUNING_LOG 3.13). With `--verify-motion`
  the leash can be long: 18 Nov afternoon flights, 30 -> 60 gave +39 frames,
  all on the real plane; 90 or unlimited added nothing (TUNING_LOG 3.18).
- `--verify-motion` (with `--verify`) - a motion blob may only hold the track
  if the plane checker says it looks like the plane. Blobs are gated by
  distance from the prediction first and the nearest few are checked.
- `--motion-colour N` - a motion blob also needs N pixels of the wing
  colours. **Leave it off**: a far plane seen from below loses its colour
  and this stopped the tracker following it (TUNING_LOG 3.18).
- `--relax-tracking` - inside the window around the plane (not the
  whole-picture search) use the colour file's darker `tracker.track_colours`,
  so a wing going into shade isn't dropped. It warns at start-up if the
  colour file has none.
- `--lost-grace 2` (`fly.py`) - after the plane is lost, keep the motors on
  (`--lost-grace-throttle`, default 1.0), steering centred, for 2 s before
  `lost_throttle`, so a plane that is still flying can be found again.
- `--max-run 10` (`fly.py`) - motors off 10 s after they start, whatever the
  phase (default 8; the receiver cuts out at ~12 s). A late throw eats into it.
- `--colour-rescue` (with `--verify`) - when only motion or nothing holds the
  track, look a bit wider for a colour pair the checker accepts and jump to
  it. Follows the plane through sharp turns: on the plane 46% -> 56% of
  checked flight frames, +1-4 ms per frame on the Pi (TUNING_LOG 3.13).
- `--bank-pairs` - keep the wing pair (and roll) while the plane banks: when
  no ordinary pair fits, accept a banked one (wingtips far apart, past 75 deg
  or vertical) only near the prediction, about the expected size, close to
  the predicted roll and, with `--verify`, checker-approved (TUNING_LOG 3.16).
  `--bank-rescue` lets `--colour-rescue` take banked pairs too.
- `--width-hold` - while the width isn't measured (motion, coasting, banked
  pairs), keep it instead of letting it shrink on at its last rate, so
  range-from-width doesn't jump after a gap (TUNING_LOG 3.16).

## Tests

```
python -m pytest tests
```
