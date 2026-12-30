# Gain sweep, 24 Nov 2026: findings and next tests

What the evening runs on 24 Nov 2026 (17:52 to 21:23, Campus Centre, 40 cm
pink-cyan plane, throw launch, balloon about 15 m from the camera) show about
the guidance gains, and what to fly next.

The data is in `data/venue_24nov/flights/`. Every run has a whole-run frame
sheet, `fly_HHMMSS_all_sheet.jpg` (20 frames from arming to the end). Make one
for a new run with:

```bash
python3 tools/flight_sheet.py data/venue_24nov/flights/fly_HHMMSS --all --tiles 20 --cols 5
```

A run only counts as a success if the frames show the plane **hit the balloon
and fall to the floor**. The plane lining up with the balloon in the picture
is not a hit: it can pass in front of or behind it.

---

## 1. Units: what size the gains should be

The controller (`control/controller.py`) works in these units:

| Quantity | Unit | Typical size |
|---|---|---|
| `ye` (sideways error), `ze` (height error) | metres off the camera-to-balloon line, at the plane's range | 0.5 – 3 m |
| `ye_rate`, `ze_rate` | m/s | 1 – 3 m/s |
| steering out | −1 … 1 (negative = turn right), capped by `--max-steering` | 0.2 cap |
| throttle out | 0 … 1, kept between min and max throttle | 0.35 – 0.85 |

The commands are:

```
steering = kp_y·ye + kd_y·ye_rate + ki_y·∫ye
throttle = trim − (kp_z·ze + kd_z·ze_rate + ki_z·∫ze)
```

So the realistic gains are **hundredths to tenths**. Quick check before a
run: kp × 2 m should be well under the cap. kd × 2 m/s should be too.

The code's built-in defaults (kp_y 0.4, kd_y 2.0, kp_z 3.0) come from the
simulator and are far too big for the real plane. Always pass the gains on the
command line.

---

## 2. What the sweep showed

### 2.1 Steering works, and kp_y 0.15 is too much

The steering cap was `--max-steering 0.2` for every run in the sweep.

| Runs | kp_y | kd_y | What happened |
|---|---|---|---|
| 202316, 202449, 204631 | 0.03 – 0.05 | 0 | **Smooth.** Sideways error went from about −1.5 m to about 0 over 1.5 s, with steering ≤ 0.08 and no overshoot. |
| 205106, 205318 | 0.15 | 0 – 0.05 | Steering hits ±0.2 and swaps side; error swings −0.7 → +1.5 → −2.0 m. |
| 205634, 205832, 210622 | 0.15 | 0.05 | **Overshoot.** Full left, then full right. Error goes −2.2 → +3.3 m, and roll reads −73° (a very steep bank). |
| 210931, 211750, 212158 | 0.15 | 0.5 – 5 | **Bang-bang.** kd 5 × 1–3 m/s = 5 to 15, far past the 0.2 cap, so steering just slams between ±0.2. |

At ±0.2 the plane moves about 4 m sideways in a second. **So the controller
does steer the plane.** It needs a small gain, not a big one.

Earlier runs with kp_y 0 (152017, 152221, at 0.6 throttle) kept going left and
never turned back. That fits too, but those runs also had less power.

### 2.2 Height: the plane sinks in every run, because the throttle runs out

In **every** tracked run, `ze` goes negative after release and reaches
**−1.5 to −2.4 m by about +2 s**. The plane sinks below the line to the balloon
and lands on the floor near the bottom of the stand.

| kp_z | What the throttle did |
|---|---|
| 0.01 – 0.05 | Barely moved: 0.50 → 0.52. |
| 0.15 | Sat at the **0.7 maximum** the whole time (210109, 211750), and the plane still sank. |

**The limit is the throttle cap, not the gain.** The one visible hit that
evening (194857, 19:48) flew at 0.7–0.8. Full power (1.0) isn't the answer
either: on the 23 Nov night runs it climbed steeply and then dived.

A steady sag like this is best fixed by **raising the trim throttle**. The I
terms are no help here: flights only last about 3 s, too short for the
integral to build up.

### 2.3 Other things noticed

- **Range hits its 15 m upper limit from about +1.7 s.** For the rest of the
  flight, the errors are worked out as if the plane were already at the
  balloon. Range also reads about 20% short; calibration photos would fix that
  (section 4).
- **202449** reached the balloon area in the picture at about +2 s (83 px from
  the target, range reading about 11 m), then fell to the floor by the stand.
  Contact can't be confirmed from the frames. Ask whoever watched it.
- **No tracking after release:** 165648, 170509, 182616, 201734. **Not
  flights:** 160200, 182601. 212307 tracked for only 0.07 s.

### 2.4 Settings of every evening run

`kp_z`/`kd_z` 0 means the height loop was off. Throttle = trim / max.

| Run | kp_y | kd_y | kp_z | kd_z | Throttle | Notes |
|---|---|---|---|---|---|---|
| 175259 – 180949 | 0.02 | 0 | 0 – 0.03 | 0 | 0.4 / 0.6 | 175437 had ki_y 0.01 |
| 182036 – 194145 | 0.02 | 0 | 0.2 | 0 | 0.4 / 0.6 | |
| 194622, **194857** | 0.02 | 0 | low | 0 | 0.7–0.8 | **194857 was a hit** |
| 195148 – 201449 | 0.02 | 0 | 0.01 | 0 | 0.7 / 0.8 | |
| 201734 – 202100 | 0.02 | 0 | 0.01 | 0 | 0.4–0.5 / 0.6–0.7 | |
| 202316 / 202449 / 202733 | 0.03 / 0.04 / 0.05 | 0 | 0.01 | 0 | 0.5 / 0.7 | |
| 203755 – 204631 | 0.05 | 0 | 0.01 | 0 | 0.5 / 0.7 | |
| 205106 | 0.15 | 0 | 0.01 | 0 | 0.5 / 0.7 | |
| 205318 / 205634 / 205832 | 0.15 | 0.05 | 0.01 / 0.05 / 0.15 | 0 | 0.5 / 0.7 | |
| 210109, 210622 | 0.15 | 0.05 | 0.15 | 0.5 | 0.5 / 0.7 | |
| 210931 | 0.15 | 0.5 | 0.15 | 0.5 | 0.5 / 0.7 | |
| 211750 | 0.15 | 5.0 | 0.15 | 0.5 | 0.5 / 0.7 | |
| 212158, 212307 | 0.15 | 5.0 | 0.1 | 0 | 0.5 / 0.7 | |

---

## 3. Recommended gains

| Flag | Value | Why |
|---|---|---|
| `--kp-y` | **0.06** | Between the smooth 0.04–0.05 and the overshooting 0.15. Don't go above 0.1. |
| `--kd-y` | **0.04** | Look-ahead of about 0.7 s (kd/kp). It damps the swing without saturating. |
| `--ki-y` | **0** | Flights are too short for it to matter. |
| `--max-steering` | **0.2** | Already enough to move the plane about 4 m sideways per second. |
| `--trim-throttle` | **0.65** | Up from 0.5, to stop the steady sink. |
| `--max-throttle` | **0.85** | Room for the height loop to climb. Not 1.0 (it climbs and then dives). |
| `--kp-z` | **0.15** | 1 m low → +0.15 throttle. |
| `--kd-z` | **0.2** | Damps the climb so it doesn't overshoot. |
| `--ki-z` | **0** | Trim handles the steady sag. |

Change only these flags. Keep the rest of the command as it was for the
evening runs, including `--out-of-view --static-mask 1` and the colour/control
files.

```bash
--kp-y 0.06 --kd-y 0.04 --ki-y 0 --max-steering 0.2 --kp-z 0.15 --kd-z 0.2 --ki-z 0 --trim-throttle 0.65 --max-throttle 0.85
```

---

## 4. What to test next

Change **one thing at a time**. For each run, note in the run log: the time
(the `fly_HHMMSS` name), the settings changed, and **hit / no hit** as seen by
eye. Then copy the runs to the laptop and make the sheets.

**Before flying**

1. **Re-click the target on the balloon** in the live view (`pi_view --send`)
   and use `TGT=saved`. The typed target 1152,544 sits slightly off the
   balloon.
2. **Range calibration (1 minute).** Hold the plane wings-level, facing the
   camera, at the balloon (15 m) and again at 5 m. Take a still at each with
   the live view closed:
   ```bash
   rpicam-still -n -o ~/recordings/cal_15m.jpg
   ```
   ```bash
   rpicam-still -n -o ~/recordings/cal_5m.jpg
   ```
   These correct the range reading, which is about 20% short and stops at 15 m.

**Test A: the new baseline (3 runs)**

Fly the recommended gains in section 3, three times.

| What you see | What to change |
|---|---|
| `ze` stays within ±0.5 m and steering doesn't flip L/R every few frames | Keep the settings, go to test B. |
| Still sinks to the floor | Trim 0.7, max 0.9. |
| Climbs above the balloon | Max 0.8, or kp_z 0.1. |
| Steering slams ±0.2 and swaps side | kp_y 0.04, kd_y 0.02. |
| Steers gently but stays to one side | kp_y 0.08. |

**Test B: is it the controller or the power? (4 runs)**

Same settings as the best of test A. Fly **2 runs with `--kp-y 0 --kd-y 0`**
and **2 runs with the test A steering**, alternating. If the kp_y 0 runs also
end up on the balloon, the power is doing the work. If they drift away, the
steering is.

**Test C: steering damping (4 runs)**

Fly 2 runs at kd_y 0 and 2 at kd_y 0.04, with everything else the same as the
best of test A. Pick whichever has less L/R flipping on the sheet.

**Test D: only once A–C work**

Try `--ki-z 0.03` if a small steady height error is left over. Only try
`--max-steering 0.25` if the plane can't turn hard enough to reach the
balloon.

**What to look at on each sheet**

- **steer gauge:** flipping L/R every few frames means too much gain; stuck
  at 0.2 on one side means saturated.
- **thr bar:** pinned at the max means it has run out of power.
- **`ze` in the log** (`fly_*.csv`): should get closer to 0, not drift to −2 m.
- **The frames around the balloon, to at least +4 s:** did it hit and fall?
