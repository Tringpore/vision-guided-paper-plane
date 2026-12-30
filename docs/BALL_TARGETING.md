# Finding the target ball and flying the plane to it: team tasks

This page splits the work of **targeting the ball** into tasks that
different people can pick up. Each task says what is needed, how to do it,
and how you know it's done. Put your name in the **Owner** column of the
task table when you start one, and tell the group.

New to the project? Read sections 1-3 first (10 minutes), then go to your
task in section 4.

---

## 1. What we're building

The plane is thrown from a launcher on the robot dog. A Pi camera on the
dog watches it and steers it through the RC transmitter. Today we tell it
where to fly by **clicking a target pixel** (`--target-px`). The goal is to
let the Pi **find the target ball itself** and steer the plane to it:

```mermaid
flowchart LR
    A["1. Point the dog<br/>at the ball"] --> B["2. Flash the ball's colours<br/>(remote)"]
    B --> C["3. Pi finds the ball:<br/>the blob that changes colour"]
    C --> D["4. Lock the target pixel<br/>a little above the ball"]
    D --> E["5. Launch: the plane is<br/>tracked and steered"]
    E --> F["6. Motors off when the plane<br/>reaches the ball's distance"]
```

**How the ball is found:** the ball is self-lit, and its colour is changed
by a remote. Lots of things in the hall are red, green or blue, but nothing
else changes colour on the spot. `vision/ball_finder.py` follows every
bright coloured blob and marks one as the ball once it has shown **3
clearly different colours** (e.g. red → green → blue). After that it
follows the ball in any colour, white included.

## 2. Where things stand (21 Nov 2026)

| Part | State |
|---|---|
| Plane tracking and steering to a clicked pixel | **works**: best flight ended 6 px from the target ([docs/presentation](presentation/README.md)) |
| Ball finder (`vision/ball_finder.py`, `tools/ball_find.py`) | **works on close phone videos**: on the two test videos it locked 3.8 s and 16.7 s in, found the ball in 97-98 % of frames after that, and gave 0 false locks over 165 venue recordings (28 min) |
| Ball finder on the **Pi camera at competition distance** | **not tested; probably fails** (see the size table below) |
| Using the ball as the target in `pi/fly.py` | **not built** |
| Pointing the dog at the ball | **not built** (done by eye) |
| Cutting the motors when the plane reaches the ball | **not built** |

**The main problem:** the ball is small in the Pi's picture, and the
finder shrinks the picture to 320 px wide to run fast. It ignores blobs
under ~5 px at that size.

| Ball 15 cm across, at | in the camera picture (2304 px wide) | at the finder's 320 px |
|---|---|---|
| 5 m | 53 px | 7.4 px |
| 10 m | 27 px | 3.7 px (too small) |
| 15 m | 18 px | 2.5 px (too small) |
| 20 m | 13 px | 1.8 px (too small) |

(Size in pixels = 1770 × diameter ÷ distance. 1770 px is the camera's
focal length.)

## 3. Getting set up

### Laptop (any OS)

```bash
git clone https://github.com/Tringpore/vision-guided-paper-plane.git
cd vision-guided-paper-plane
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests             # should all pass
```

Try the ball finder on any clip (it writes to `results/ball/`):

```bash
python tools/ball_find.py path/to/clip.mp4 --video
```

### Recordings

Videos are **not in git** (too big). They live in the team's shared drive.
Put new ones in a folder named by date, e.g. `venue_23nov/ball/`, and
copy what you need into `data/` in your clone. `data/` and `results/` are
ignored by git, so nothing there gets committed by accident.

### The Pi (`pi5`)

The Pi on the dog runs the code from `~/yolo_test` (a copy, not a git
checkout) with the Python in `~/yolo_test/.venv-cam`. Ask the team lead for
SSH access. **Don't copy code onto the Pi yourself**: send it to the team
lead, who keeps the Pi in step with GitHub. Recording clips (Task T2) is
fine to do yourself.

### Rules for code

- Work on a branch, open a pull request, and keep `python -m pytest tests`
  passing. Add a test for anything new.
- Keep heavy jobs to 2 threads (`OMP_NUM_THREADS=2`) on shared machines.
- Don't commit videos, model weights or anything in `data/` / `results/`.

---

## 4. The tasks

| # | Task | Kind | Needs | Can start now? | Owner |
|---|---|---|---|---|---|
| T1 | Find out the ball and rules facts | reading, asking | - | yes | |
| T2 | Record ball clips with the Pi camera | venue, Pi | T1 helps | yes | |
| T3 | Mark where the ball is in the clips | laptop, clicking | T2 | after T2 | |
| T4 | Make the finder see a far ball | Python | T2 clips (T3 to score) | partly (old clips) | |
| T5 | Use the ball as the target in `fly.py` | Python | T4 | design now, test after T4 | |
| T6 | Show the ball live and help point the dog | Python | T4 | yes (against old clips) | |
| T7 | Stop the plane tracker mistaking the ball for the plane | Python + testing | T2 clips | after T2 | |
| T8 | Motors off when the plane reaches the ball | Python (controller) | T1 (scoring rule) | yes | |
| T9 | Field tests, step by step | venue, team | T5-T8 | last | |

---

### T1. Ball and rules facts (no code)

Find out from the competition rules, the organisers or by measuring, and
write the answers into the table below (edit this file, or send them to
the team lead):

| Question | Answer |
|---|---|
| Ball diameter (cm) | |
| Where it sits: on the floor? on a stand (height)? | |
| Distance from the launch point (m), fixed or varies? | |
| Can **we** use the remote (fast flash) just before our launch? | |
| Colour modes the ball has (steady R/G/B, fast flash, slow fade, white...) | |
| What scores: hitting the ball? landing within X m? | |
| Can the dog be turned / positioned before each launch? | |
| Light at the competition time (daylight, lamps, evening) | |

**Done when** every row has an answer, with a source (rule page or who
said it).

### T2. Record ball clips with the Pi camera (venue)

The finder has only seen phone videos. We need clips from **the Pi
camera**, with its settings locked as for a flight. On the Pi, in
`~/yolo_test`:

1. Camera where it will be on the dog, nothing moving in view, then lock
   the settings for the light now:
   ```bash
   .venv-cam/bin/python pi/record.py check --focus-m 15
   ```
2. Record each clip below (20 s each). Use `--note` to say what it is:
   ```bash
   .venv-cam/bin/python pi/record.py rec -t 20 --prefix ball --note "10 m, fast flash"
   ```

| Clip | Ball distance | Ball mode | Other |
|---|---|---|---|
| 1-4 | 5, 10, 15, 20 m | fast flash | ball where it will be in the competition |
| 5-8 | 5, 10, 15, 20 m | slow fade | |
| 9-10 | 10, 20 m | steady colours, pressing R, G, B by hand | |
| 11 | 15 m | **pink**, then **cyan** (the plane's colours) | |
| 12 | 15 m | fast flash | people walking past the ball |
| 13 | 15 m | off for 5 s, then on | |
| 14-15 | 15 m | fast flash, then steady green | plane thrown by hand past the ball |
| 16 | none | - | empty scene, 60 s (false-lock check) |

3. Measure each distance with a tape and write it down.
4. Copy the clips to the laptop and the shared drive (on the laptop;
   change the date):
   ```bash
   rsync -a 'pi5:recordings/ball*' data/venue_23nov/ball/
   ```

**Done when** all 16 clips, with their distances and notes, are in the
shared drive.

### T3. Mark where the ball is (ground truth)

To score the finder we need the true ball position in each clip. Open each
clip in the labelling tool, choose the **target** class, and drag a box
around the ball. The target doesn't move, so one box per clip is enough
(press `h` in the window for the keys):

```bash
python tools/label_tool.py data/venue_23nov/ball/ball01.mp4
```

The labels are saved to `labels/<clip>.json` and `.csv`. **Commit them**:
labels are small and go in git.

**Done when** every T2 clip with a ball has a label, committed.

### T4. Make the finder see a far ball (code: `vision/ball_finder.py`)

**Idea:** the ball is always close to the **floor line** (the row where the
floor meets the far wall, `--horizon-y`, about 700 in the full-size
picture). So:

- Process a **band around the floor line** (say ±150 px, an option) at
  **full resolution**. Keep working on a shrunk picture only above and
  below it, or not at all. This gives far more detail where the ball is,
  at a similar cost, and fewer false locks on ceiling lights.
- Make the minimum blob size an option in **full-size pixels**, so a 13 px
  ball counts.
- Keep everything else (colour counting, spill handling, re-acquiring) as
  it is.
- Add options to `tools/ball_find.py` for the band (e.g. `--band-y 700
  --band-half 150`), and a test in `tests/test_ball_finder.py` with a small
  ball on a synthetic frame.

**Check it** on the T2 clips:

```bash
python tools/ball_find.py data/venue_23nov/ball/ball*.mp4 --video
```

**Done when**, on the T2 clips:
- it locks within **1 s** of the fast flash starting, at every distance up
  to 20 m;
- the centre is within **3 px** of the T3 label;
- there are **0 false locks** on clip 16 and on the 165 old venue recordings;
- it takes under **15 ms per frame on the Pi** (the team lead can time it).

### T5. Use the ball as the target in `pi/fly.py` (code)

`fly.py` already has a slot for this: `TargetLocator` collects target
positions before the launch and locks them (today using an old blue-ball
detector, or `--target-px`). Add:

- `--target ball`: run the ball finder on the frames of the arm and wait
  phases, starting once auto gain has settled (about frame 25).
- Once the ball is confirmed, take the **median over ~10 frames** and lock
  it **before** the plane is thrown (before `THROW IT IN` is printed). The
  target must not move during the flight.
- `--ball-diameter 0.15`: ball range = 1770 × diameter ÷ ball width (px).
- `--aim-above 0.4`: aim this many **metres above** the ball. In pixels:
  1770 × aim_above ÷ ball range. (The camera is on the floor, so aiming
  at the ball itself would pull the plane down to the floor early; on 20
  Nov an aim point ~0.4-0.85 m up worked.)
- Print and log what was found: `Target: ball at (x, y), 18 px, ~14.7 m,
  aim (x, y - 48)`. Save it in the flight's `.json` ("flight" section).
- No ball within `--wait-max`: use `--target-px` if given, else stop
  without starting the motors.
- Test it with a dry run on a T2 clip on the laptop. `--video` plays a clip
  instead of the camera:
  ```bash
  python pi/fly.py --video data/venue_23nov/ball/ball03.mp4 --target ball --ball-diameter 0.15 --aim-above 0.4 --no-connect --launch throw-in --config config/detector_pinkblue_evening.json
  ```
  and add a test in `tests/test_control.py` or `tests/test_flight_tools.py`.

**Done when** a dry run on clips 1-8 locks a target on the ball (checked
against the T3 labels), and the tests pass.

### T6. Show the ball live, and help point the dog (code)

- `tools/pi_view.py --ball`: draw the finder's box, colours and range on the
  live view, so we can check it before flying.
- `pi/ball_aim.py`: in the ssh terminal, print live which way to turn the
  dog, using the finder's `aim_x` (−1 left edge … +1 right edge), e.g.
  `ball 18 px, 14.7 m   <<< turn LEFT (aim_x -0.32)` → `OK (aim_x +0.04)`.
  Within ±0.1 counts as pointed. The launcher and the camera both sit on
  the dog, so a centred ball means the plane is launched towards it.

**Done when** both work on a T2 clip (`--video`) and on the live camera.

### T7. Keep the plane tracker off the ball (code + test)

The ball can be pink or cyan, the plane's wing colours, right where the
plane is going. Test first: run the plane tracker on clips 11, 14 and 15
and see whether it ever locks onto the ball:

```bash
python tools/view_tracker.py data/venue_23nov/ball/ball11.mp4 --flight --config config/detector_pinkblue_evening.json --slow 2
```

If it does, add an **ignore zone**: colour pairs inside the locked ball's
box (plus a margin) are skipped. The tracker settings live in
`vision/tracker.py`; the plane checker (`--verify`) may already reject the
ball, so measure before changing anything. The simplest fallback costs no
code: set the ball to steady green after the lock.

**Done when** the tracker never takes the ball for the plane on clips
11, 14 and 15, with numbers in the pull request.

### T8. Motors off when the plane reaches the ball (code: `control/controller.py`)

The controller knows the plane's distance from its width in the picture
(`range = 1770 × span ÷ width`; the 40 cm plane has span 0.40) and, after
T5, the ball's distance. Add an **arrival rule** to `FlightPlan`:

- motors off (or minimum throttle; this depends on the T1 scoring rule)
  once the plane's range reaches the ball's range minus `--arrive-margin`
  (e.g. 1 m);
- range from width is noisy, so require it for 3 frames in a row, and keep
  a time-based backup (ball range ÷ 5 m/s cruise speed);
- log it as a note: `arrived: 13.9 m of 14.7 m, motors off`.

Check it against the logs of real flights (the `range_m` column in
`data/venue_20nov/flights/fly_*.csv`, in the shared drive) to see how
noisy the range is near the end, and add tests next to
`test_throw_in_guided_flight_time_is_a_setting` in `tests/test_control.py`.

**Done when** the tests pass and, on the 20 Nov logs, the rule would have
fired within ±1 m of where the plane actually came down (score with
`tools/score_flight.py`).

### T9. Field tests (team, at the venue)

In this order; don't skip a step:

1. **Ball only, dry run:** `--target ball` locks within 1 s of the flash;
   the printed range matches the tape within 10 %.
2. **Point the dog** with `pi/ball_aim.py`; check the view with
   `tools/pi_view.py --ball`.
3. **Plane thrown by hand, dry run:** the tracker never takes the ball for
   the plane.
4. **Armed flights:** change **one** setting at a time (`--aim-above` first,
   then `--arrive-margin`), score every flight with `tools/score_flight.py
   --target-range <ball range>`, and note the results in the shared drive.

---

## 5. Useful numbers

| | |
|---|---|
| Camera picture | 2304 × 1296 px, 30 frames/s, focal length ~1770 px (Camera Module 3) |
| Floor line (`--horizon-y`) | ~700 px at the 20 Nov setup; set by clicking in `tools/pi_view.py` |
| Size in pixels | 1770 × size (m) ÷ distance (m) |
| Height above the floor line at distance R | pixels × R ÷ 1770 (75 px ≈ 0.4 m at 10 m) |
| Picture to motors | ~40-70 ms |
| Plane | 40 cm span, pink left wing, cyan right wing; cruises ~5 m/s |

## 6. Where to read more

- [OPERATIONS.md](../OPERATIONS.md): every tool and the flying-day commands
- [docs/presentation/](presentation/README.md): how detection, tracking and
  control work, with videos
- [docs/CONTROL.md](CONTROL.md): the controller in detail
- `vision/ball_finder.py`: the docstring at the top explains every step
  of the finder
