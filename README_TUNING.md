# Tuning at the venue (22 Nov 2026)

This file is for a teammate picking up the flight tuning. It covers:
- what was added to git so you have everything the laptop had;
- the settings in use at the end of 22 Nov;
- what each of the 29 flights that day did;
- what still goes wrong.

[OPERATIONS.md](OPERATIONS.md) explains the full system and the "Flying day"
steps. This file does not repeat those, but it does give the newer commands.
[docs/TUNING_LOG.md](docs/TUNING_LOG.md) explains how the older settings were picked.

## 1. What this push adds

| What | Where | Why you need it |
|---|---|---|
| Scenery guard fills gaps along a rope | `vision/tracker.py` (`static_gap_cells`, `_scenery_or_gap`), `tests/test_scenery.py` | The startup scan only catches some spots along a barrier rope. In fly_184535 the track jumped 230 px from the plane onto a gap in the rope. Now a cell with at most 4 non-scenery cells between two scenery cells in the same row also counts as scenery. Already on the Pi. |
| "Planes never hover" rule | `vision/tracker.py`, `pi/live_track.py`, `pi/fly.py`, `tests/test_tracker.py` | Drops a track that stays still, because a still wing pair is scenery. The rule: 80% of points within 12 px for 0.6 s with width ratio < 1.15, or still for 1.0 s with width ratio < 1.5. It needs at least 6 frames and allows gaps of up to 0.2 s. Already on the Pi. |
| "Close but still" rule (25 Nov 2026) | `vision/tracker.py` (`close_still_*`, `_close_and_still`), `tests/test_tracker.py` | A track 250 px or wider is the plane within about 3 m, which always crosses or shrinks across the picture fast. If its fixes stay within 2% of its width for 0.25 s and the size seen changes less than 1.15×, it's dropped. In fly_151845 a pink object at the bottom of the picture paired with the plane's cyan wing into a 670 px "plane" on empty floor, held from release to +0.6 s while the real plane flew off. Now it's dropped before release. Replays of 11 other flights are unchanged. Set `close_still_px` to 0 to turn it off. On the Pi since 25 Nov. |
| Silhouette cue over the balloon (26 Nov 2026) | `vision/backdrop.py`, `vision/tracker.py` (`silhouette*`), `pi/fly.py --silhouette`, `tests/test_backdrop.py`, [docs/SILHOUETTE_CUE.md](docs/SILHOUETTE_CUE.md) | Over the balloon the plane loses its colours (lit: the balloon itself passes the cyan range; white: the plane is a dark shape), and on 25 Nov the track was lost at the balloon in nearly every close pass. With `--silhouette`, fly.py finds the balloon around the target at the release, learns it empty, and the tracker follows the plane as a moving dark shape on it, and picks it back up there right after a loss. Replays of all 343 recordings: identical in 331, changes only on 23-25 Nov passes at the balloon. Off unless `--silhouette`. Not flown yet. |
| Aim at the balloon, following camera knocks (26 Nov 2026) | `vision/backdrop.py` (`follow*`), `pi/fly.py --aim-balloon`, `tests/test_backdrop.py`, [docs/SILHOUETTE_CUE.md](docs/SILHOUETTE_CUE.md) | The release knocks the camera, moving the balloon 30–59 px in the picture with ±30–50 px of shake for about 1 s, so a clicked target slid off the balloon. `--aim-balloon 1` aims at the balloon's top edge (radii above its centre), found at the release and followed each frame by template matching (median of 5 frames). It also keeps the silhouette cue aligned through the knock. Balloon found in all 66 balloon-flight replays. On the Pi since 26 Nov. Not flown yet. |
| Plane checker v7 | `results/verifier/models/plane_checker_v7.hef` (Pi) and `.onnx` (laptop) | `fly.py`, `scene_check.py` and `pick_config.py` use it by default. Before this push it was only on the Pi and the laptop, because `.gitignore` leaves out `results/` and model files. |
| The 22 Nov flight logs | `data/venue_22nov/flights/fly_*.csv` and `fly_*.json` | One row per frame: phase, throttle, steering, tracked position, errors from the target, range, width and roll. The `.json` has the camera lock and every flight setting. |
| The Pi's camera lock and scenery file at the end of the day | `data/venue_22nov/pi_state/` | `camera.json` is the last `record.py check` lock: shutter 6000 µs, gain 11.9, AWB [1.24, 3.472], lens 0.067. `scenery.json` is the last scene check. `camera_comp_good.json` is an earlier lock that worked. |

**Not in git**, because they are too big (238 MB of video plus thousands of
frames): the `.mp4` files, the `_frames/` and `_patches/` folders, and the
pts files. They are still on the Pi in `~/recordings`:
```bash
scp pi5:recordings/fly_184535.mp4 data/venue_22nov/flights/
```
```bash
rsync -a pi5:recordings/fly_184535_frames data/venue_22nov/flights/
```
The `.mp4` is half size (1152x648). `_frames/` holds every 3rd frame at full
size (2304x1296), named by the CSV's `frame` column.

**Not included: plane checker v8.** v8 was trained with rope crops as
negatives and is still being tested. Keep using v7 until it has passed the fair
test.

## 2. Getting it on your laptop

```bash
git pull
```
Set up the venv as in OPERATIONS.md "Setup (laptop)". You need no extra download:
the v7 checker now comes with `git pull`.

The Pi (`ssh pi5`, code in `~/yolo_test`) already has all of this. If you
copy code to the Pi, keep a backup first (for example
`cp vision/tracker.py vision/tracker.py.bak`).

## 3. The settings in use at the end of 22 Nov

On the Pi, in `~/yolo_test`:

```bash
CFG=config/detector_pinkblue_evening.json; TGT=1060,682   # or TGT=saved: the last click in tools/pi_view.py --send
```
```bash
.venv-cam/bin/python pi/fly.py --arm --save-video --save-patches --save-frames 3 --no-connect --launch throw-in --throw-throttle 0.45 --wait-max 10 --max-run 12 --horizon-y 100000 --target-px $TGT --config $CFG --control config/control_plane40.json --search-scale 0.25 --motion-leash 60 --verify-motion --colour-rescue --bank-pairs --width-hold --full-size-below 120 --static-mask 1 --kp-y 0.07 --kd-y 0.2 --kp-z 0.2 --kd-z 0.3 --trim-throttle 0.35 --min-throttle 0.3 --max-throttle 1.0 --max-steering 0.25 --hold-frames 12 --rest-frames 4 --settle 0.35 --flight-s 6 --max-range-rate 8 --roll-range 60 --bank-limit 20 --bank-level 0.02 --lost-grace 1 --lost-grace-throttle 0.35 --relax-tracking
```

This is what the last four flights used (fly_185803 to fly_190353). Up to
fly_185357 the throttles were `--trim-throttle 0.45 --min-throttle 0.45`, and
the recommended next step is `--min-throttle 0.35` (see section 5). The
earlier flights aimed at `TGT=1016,616`.

### The settings you'd tune, and what they do

| Flag | Now | What it does |
|---|---|---|
| `--kp-y`, `--kd-y` | 0.07, 0.2 | Steering from the sideways error `ye_m` (P) and how fast it changes (D). Raise kp for a stronger turn back to the line, and kd to damp an overshoot. |
| `--kp-z`, `--kd-z` | 0.2, 0.3 | Throttle from the height error `ze_m`. When the plane is above the target, throttle goes down toward `--min-throttle`. |
| `--ki-y`, `--ki-z` | 0 (off) | **Integral terms** (added 24 Nov): steering / throttle from how long the plane has been off the line (error x seconds). They remove a steady offset the PD leaves: a plane that always drifts one way, or a trim throttle that's a bit off. See "Tuning the I terms" below. |
| `--i-limit-y`, `--i-limit-z` | 0.1, 0.15 | The most steering / throttle the I terms may add (anti-windup). |
| `--trim-throttle` | 0.35 | Throttle when the plane is on the target. |
| `--min-throttle` / `--max-throttle` | 0.3 / 1.0 | Throttle limits while guiding. |
| `--max-steering` | 0.25 | Steering limit (0 to 1). |
| `--throw-throttle`, `--settle` | 0.45, 0.35 s | Motors while held, and for the settle time after the throw (straight, before guidance starts). There is no separate settle throttle since 23 Nov. |
| `--out-of-view` with `--static-mask 1` | off | Rail launch (`--launch throw`) with the plane out of the picture until launched: keeps the scenery mask and scene check on, so the tracker can't lock onto the balloon's stand, rope or posters (24 Nov). Keep the plane out of view until the launch. |
| `--bank-limit`, `--bank-level` | 20°, 0.02 | Steering is cut back when the measured roll goes past the limit. |
| `--lost-grace`, `--lost-grace-throttle` | 1 s, 0.35 | How long the motors keep running after the plane is lost. |
| `--flight-s`, `--max-run` | 6 s, 12 s | Guidance time and the hard stop. |
| `--target-px` | 1060,682 | Where the target is in the full-size picture. |

#### Tuning the I terms

- **Start with them off** and get the PD flying straight first. Add I only when
  the logs show a **steady** offset: `ye_m` stays one sign for most of the guide
  phase (the plane drifts to one side and the P term never quite brings it back),
  or `ze_m` stays above / below zero.
- **Sideways:** try `--ki-y 0.03`, then 0.05, 0.1. Too much makes it overshoot
  and weave slowly (the I term keeps pushing after the plane is back on the line).
- **Height:** try `--ki-z 0.1`, then 0.2. It only has an effect when the throttle
  can move: with `--min-throttle 0.6 --max-throttle 0.6` (constant power) the
  height loop, P, I and D, does nothing.
- **Anti-windup is built in:** the I term only grows on real fixes in the guide
  phase (not while coasting, lost, or during the settle), it is clamped to
  `--i-limit-y` / `--i-limit-z`, and it stops growing while the command is
  already at its limit (`--max-steering`, min / max throttle).
- **See what it did:** the log's last two columns `i_steer` and `i_throttle`
  are the I terms' share of the command each frame, and the frame sheet shows
  them as `I st +0.03 thr -0.05` once they're not zero.
- Change one gain at a time, and fly each setting at least twice.

`config/control_plane40.json` sets the 40 cm span, which gives the range from
the plane's width in the picture. Everything else in it comes from
`config/control.json`.

### Camera lock (redo whenever the light changes)

With the plane out of view, on the Pi:
```bash
.venv-cam/bin/python pi/record.py check --focus-m 15 --max-shutter-us 6000
```
- **Always pass `--focus-m 15`.** Without it the focus goes to 5 m, which
  happened in fly_183957. Lens 0.067 means 15 m.
- Aim for a gain of 12 or less, because fly.py's auto gain stays between 1 and 12.
- After a re-lock, run the scene check again so `scenery.json` matches the new lock:
  ```bash
  .venv-cam/bin/python pi/scene_check.py --config $CFG --target-px $TGT --relax-tracking
  ```
  fly.py also does a short scene check at the start of every flight.

### Colour files

The flights used `detector_pinkblue_evening.json` with `--relax-tracking`.
Evening is the loosest file:
- pink: hue 140–178, saturation ≥ 40, value ≥ 100;
- cyan: hue 80–100, saturation ≥ 70, value ≥ 75.

With `--relax-tracking`, the colour limits near the plane drop further: cyan
saturation ≥ 70 and value ≥ 60, pink saturation ≥ 25 and value ≥ 60.
`detector_pinkblue_lamps.json` is stricter and picks up less of the rope, but it
loses a dim plane sooner. AWB can't be changed during the competition, so tune
the colour files and not the white balance.

## 4. The 22 Nov flights

The columns:
- **cfg**: the colour file;
- **gain**: the camera gain;
- **min/trim**: `--min-throttle` / `--trim-throttle`;
- **guided**: frames after the throw;
- **tracked**: frames with the plane tracked in them;
- **height err**: the lowest and highest `ze_m` while tracked (+ means above the target);
- **side err**: the lowest and highest `ye_m` (+ means right of the line);
- **end**: the last note in the log.

All flights used the evening colour file. fly_174250 has no `.json`.

| Flight | Gain | Min/trim | Guided | Tracked | Height err (m) | Side err (m) | End |
|---|---|---|---|---|---|---|---|
| fly_164010 | 4.2 | 0.25/0.35 | 0 | 0 | | | not thrown |
| fly_164040 | 4.1 | 0.25/0.35 | 39 | 9 | | | landed |
| fly_164605 | 5.7 | 0.25/0.35 | 86 | 3 | 0.0 | -2.4 | lost |
| fly_165208 | 6.6 | 0.25/0.35 | 148 | 50 | -1.1..0.8 | -1.3..0.0 | flight over |
| fly_170303 | 4.8 | 0.25/0.45 | 152 | 108 | -1.0..1.4 | -1.9..1.6 | jumped to the rope by the door |
| fly_170643 | 6.6 | 0.25/0.45 | 178 | 94 | -0.8..0.1 | -0.6..1.2 | rope by the door |
| fly_171700 | 6.6 | 0.25/0.45 | 116 | 69 | -1.9..0.3 | -3.1..2.6 | |
| fly_172321 | 6.6 | 0.25/0.45 | 120 | 27 | 0.1..0.4 | -0.2..0.8 | lost |
| fly_172529 | 11.2 | 0.25/0.45 | 101 | 48 | -0.8..0.4 | -0.5..1.4 | lost (rope) |
| fly_173219 | 11.2 | 0.25/0.45 | 96 | 53 | -0.6..0.4 | -3.7..0.6 | launch came before the scenery was learned |
| fly_173331 | 11.2 | 0.25/0.45 | 0 | 0 | | | not thrown |
| fly_174250 | ? | ? | 235 | 26 | -2.1..0.4 | -0.4..1.0 | run timer |
| fly_174808 | 11.2 | 0.25/0.45 | 147 | 26 | 0.5..0.8 | -0.2..0.7 | lost |
| fly_175234 | 11.2 | 0.25/0.45 | 303 | 57 | -1.2..0.9 | -1.1..2.6 | run timer |
| fly_175515 | 11.2 | 0.25/0.45 | 152 | 27 | 0.2..1.0 | 1.6..2.9 | lost |
| fly_175844 | 11.2 | 0.25/0.45 | 247 | 28 | 0.0..0.7 | 0.1..1.2 | run timer (rope lock) |
| fly_180241 | 11.9 | 0.25/0.45 | 127 | 29 | 1.1..1.6 | -0.5..-0.1 | lost |
| fly_180521 | 12.0 | 0.25/0.45 | 150 | 44 | -0.8..1.4 | 0.3..1.4 | flight over |
| fly_182004 | 12.0 | 0.35/0.45 | 181 | 46 | -0.2..1.1 | -0.1..1.3 | lost |
| fly_182257 | 12.0 | 0.35/0.45 | 292 | 33 | 0.1..1.0 | 2.1..2.9 | run timer |
| fly_182748 | 12.0 | 0.35/0.45 | 164 | 80 | -0.9..0.3 | -0.1..2.3 | steep left bank, came down; then locked onto the rope after landing |
| fly_183648 | 11.1 | 0.35/0.45 | 172 | 92 | -0.7..0.7 | 0.3..2.2 | lost |
| fly_183957 | 12.0 | 0.45/0.45 | 321 | 27 | 1.2..1.6 | -0.2..0.5 | lost edge-on in a steep left bank; focus at 5 m by mistake |
| fly_184535 | 12.2 | 0.45/0.45 | 224 | 102 | -1.2..1.4 | -3.0..0.9 | jumped onto a rope gap (now fixed) |
| fly_185357 | 12.0 | 0.45/0.45 | 170 | 39 | -0.3..1.3 | -3.1..2.5 | lost after a steep left bank |
| fly_185803 | 12.0 | 0.30/0.35 | 147 | 28 | 0.2..1.4 | 0.0..1.0 | best throw line, then climbed 1.4 m and was lost |
| fly_185923 | 12.0 | 0.30/0.35 | 144 | 34 | -0.2..0.6 | 0.1..1.2 | lost |
| fly_190139 | 9.0 | 0.30/0.35 | 294 | 48 | -0.7..0.5 | -3.6..1.2 | run timer |
| fly_190353 | 9.0 | 0.30/0.35 | 278 | 37 | -1.3..-0.2 | -0.2..1.8 | run timer |

The last three flights (fly_185923, fly_190139 and fly_190353) have not been
looked at closely yet. In the "End" column, "lost" means the tracker lost the
plane and the motors went to `--lost-grace-throttle`. "Run timer" means the
`--max-run` stop.

To print this table again from the logs, or for new flights:
```bash
python3 - <<'EOF'
import csv, glob, json, os
for c in sorted(glob.glob('data/venue_22nov/flights/fly_*.csv')):
    rows = list(csv.DictReader(open(c)))
    j = json.load(open(c[:-4] + '.json')) if os.path.exists(c[:-4] + '.json') else {}
    g = j.get('flight', {}).get('guidance', {})
    fl = [r for r in rows if r['phase'] not in ('arm', 'wait', '')]
    tr = [r for r in fl if r['status'] == 'tracking']
    ze = [float(r['ze_m']) for r in tr if r['ze_m']]
    print(os.path.basename(c), j.get('gain'), g.get('min_throttle'), g.get('trim_throttle'), len(fl), len(tr),
          (min(ze), max(ze)) if ze else '', [r['note'] for r in rows if r['note']][-1:])
EOF
```

## 5. What still goes wrong

1. **It climbs after the throw.** The plane ends up 1.2–1.7 m above the target
   (fly_180241, fly_183957, fly_185803), whatever the min throttle
   (0.3 to 0.45). Since cutting the throttle doesn't stop it, check the elevator
   trim and throw it more level. Put `--min-throttle` back to 0.35: below that, earlier flights that day went into stall dives.
2. **It drifts right, then banks steeply to the left.** After the throw it
   drifts right. The controller then steers fully left, which tips the plane
   into a steep left bank (fly_185357). `--max-steering 0.25` didn't stop this.
   Aim the throw a little left. You could also try a smaller `--kp-y`, or a
   bigger `--kd-y` to damp the turn back.
3. **The track is lost in turns.** A banked plane looks thin in the picture:
   24 px wide in a track that expected 72. The constant-velocity prediction
   also overshoots the turn. Losing the plane in turns is the main reason for
   the short "tracked" counts.
4. **The barrier ropes look like wing pairs.** One rope is by the door, at
   about (1004–1046, 698–742), right next to the target. The other is on the
   left, over the blue strip, at about (509–785, 690–740). Two things already
   help:
   - the scenery guard, with the scene check and the new gap fill, stops the
     tracker jumping onto the ropes;
   - the hover rule drops a still pair.

   A false pair that slides along a rope can still get past the hover rule.
   Checker v8 (in testing) is meant to reject rope crops.
5. **Tracking got slower.** The median track time rose to 22–27 ms a frame.
   Keep an eye on `track_ms` in the CSV.

## 6. Looking at a flight

- **Start with the frame sheet** (`tools/flight_sheet.py`, added 24 Nov): one
  picture per flight, every few frames labelled with the tracker state (red =
  tracking + its cue colour / motion, yellow = coasting guess, grey = lost),
  the commanded throttle and steering, the plane's width and range, and the
  controller's notes. The header says how many frames were tracked, when the
  plane was last seen, and warns about a `0,0` target or a light change.
  ```bash
  .venv-cam/bin/python tools/flight_sheet.py fly_143738          # on the Pi -> ~/recordings/fly_143738_sheet.jpg
  .venv-cam/bin/python tools/flight_sheet.py fly_143738 --zoom   # cropped round the plane
  ```
  On the laptop: `python tools/flight_sheet.py data/<day>/flights/fly_143738`.
  How to read each part: OPERATIONS.md, "Frame sheet of a flight".
- **The CSV** is the most reliable record. To see what the tracker and
  controller did:
  - plot `x`, `y` and `width` against `t_s`;
  - plot `throttle` and `steering`;
  - read the `status` and `note` columns.

  `phase` goes `arm > wait > settle > guide > done`.
- **The full-size frames** (`_frames/NNNNNN.jpg`, every 3rd frame) show what the
  camera saw. Look at the frames around a "lost" row to see why the plane was lost.
- **Laptop replays are not faithful.** Replaying the half-size `.mp4` doesn't
  reproduce what the Pi locked onto. To check a tracker change, use the logged
  positions and the full-size frames.
- **Tests:** `python -m pytest -q` (303 pass).
