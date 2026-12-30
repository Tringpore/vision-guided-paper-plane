# Silhouette cue: keeping the plane over the balloon (26 Nov 2026)

## The problem

On 25 Nov the plane reached the balloon in most flights: 2 hits (201528, 205323) and 5
right-pole strikes (201700, 201850, 202216, 202440, 203555). In nearly every close pass, the
tracker lost the plane just as it crossed the balloon:

- **Lit balloon:** the whole balloon falls inside the cyan wing colour range (about 19,000
  pixels). The plane in front of it is backlit and black, so neither wing colour is found.
- **White balloon:** the plane is a thin, dark grey shape on it, with no colour.

After the loss the steering went to centre and the plane carried on right and down into the
pole. In some flights the tracker then jumped to the stand or rope under the balloon (203555,
201528).

But the balloon is one plain, bright disc, so a dark shape moving across it is the plane.

## What it does

`vision/backdrop.py`:

1. **Finds the balloon** around the target point at the release:
   - **Lit:** the large saturated blob.
   - **White:** a circle fit, accepted only if it has:
     - a radius of 60–100 px;
     - a strong outline most of the way round;
     - an even, bright, pale inside;
     - an inside no darker than just outside it.
2. **Confirms it.** The balloon must also be found in the same place and size in the frames
   just before the release (one may miss).
3. **Learns the empty balloon** from the median of those frames.
4. **Finds silhouettes each frame.** It aligns the frame to the empty balloon (the camera shakes
   at the launch) and finds shapes that:
   - are clearly darker than the empty balloon;
   - lie inside the disc;
   - are long and thin.

   It leaves out shapes that sat still for 0.12 s, because a plane crossing the balloon always
   moves.

`vision/tracker.py` (`silhouette*` settings; off unless `--silhouette`):

- **A new candidate type.** A silhouette is tried after colour, banked pairs and the learned
  detector, before motion. It updates position only. It is used only while:
  - the predicted position is within 1.6 balloon radii of the centre;
  - the plane is no wider than 1.5 balloon radii. A wider plane is near the camera and only
    looks as if it's in front of the balloon (205850, just after the launch).
- **On the balloon, a silhouette may be taken outside the normal gate.** Within 1.2 radii of the
  prediction it is accepted, because the prediction drifts while coasting.
- **On a lit balloon, a colour "pair" on the balloon itself loses to a silhouette** (175437).
- **Pick-up after a loss.** For 0.8 s after a track is lost within 3.5 radii of the balloon, a
  silhouette seen in 2 frames in a row restarts the track (203555).

`pi/fly.py --silhouette` learns the backdrop at the release. It keeps every 6th frame before
the release (the last 5), takes their median in a square around the target only, and prints
and logs the result:

```
Silhouette cue: lit balloon at (1069,636) r 80 px
```

The result is also saved as `"silhouette"` in the flight's `.json`. If no balloon is found, the
line ends in "off" and tracking is exactly as before.

## Testing

**Unit tests:** 29 in `tests/test_backdrop.py`. They cover:
- finding a lit or white balloon, and refusing walls, panels, round things of the wrong size,
  a balloon far from the target, and circles that don't repeat across frames;
- silhouettes, and the things that must not count: seams already on the balloon, a camera
  shake, dimming, a person, a round spot, a shape that sits still;
- the tracker following the plane across the balloon;
- the tracker unchanged with the cue off or with no balloon found;
- a silhouette not pulling the track while the plane is elsewhere;
- picking the plane back up after a loss;
- a lit balloon's colour "pair";
- a near plane in front of the balloon;
- `fly.py`'s median backdrop and its flag.

The full suite passes.

**Replays:** every recorded flight with a video and log (343; two 24 Nov videos are corrupt)
was replayed twice with the flight's tracker flags, without and with `--silhouette`. This was
run on a laptop, from the half-size saved video.

- **Balloon found:** 64 flights (23 Nov night, 24 Nov and 25 Nov). It was correctly found on
  none of the 19–22 Nov flights, which have no balloon at the target.
- **Identical:** 331 flights, frame for frame.
- **Changed:** 12, all on 23–25 Nov passes at the balloon. 52 frames used a silhouette.

I checked the changed frames by eye:

| Flight | What changed |
|---|---|
| 203555 | Without the cue the tracker had given up. With it, it picks the plane up on the balloon for 0.25 s (+1.83 to +2.07). Both then lose it, and the with-cue run later locks onto the stand. |
| 202216, 201316, 200752, 201850 | The track is held on the balloon for a few more frames as the plane crosses. Later behaviour is similar. |
| 194622 | Without the cue the tracker follows the stand. The with-cue run no longer locks onto the pole (2 silhouette frames instead of 18 before the still-shape rule). |
| 205541 | Without the cue the tracker spent most of the flight on the stand while the plane flew off right. The with-cue run has fewer of those false frames. |
| 175437 | The silhouette is on the plane at the balloon's edge. |
| 202900 | Unclear: the with-cue run coasted above the balloon. |
| 225648, 203755, 205850 | Small changes (1–6 silhouette frames). |

**Limits:**
- The replays use the half-size, compressed video. In them the tracker loses the plane earlier
  than it did live, so the cue gets fewer chances than it will on the Pi.
- The tracker can still jump to a colour pair on the stand under the balloon after a loss. That
  happens with or without the cue.
- The cue has not flown yet.

## Using it

Add `--silhouette` to the flight command. Check that the start of the run prints
"Silhouette cue: … balloon at …", not "off". If it says off, the target point is too far from
the balloon, or the balloon isn't a clear bright disc in the picture. Re-click the target on the
balloon in `tools/pi_view.py`.

## Following the balloon and aiming at it (26 Nov 2026, later)

**The camera is knocked at every release.** Measured on all 66 balloon flights:
- 26 Nov: the balloon moved 30–59 px in the picture (fly_092058: 28 right and 32 up;
  fly_092830: 59 up).
- After the knock the camera shakes by ±30–50 px from frame to frame for about a second, and up
  to about 100 px on some 25 Nov flights.

This had two effects:
- **The clicked target moved off the balloon.** In fly_092830 it ended up about 75 px below the
  balloon's centre.
- **The silhouette cue's alignment gave up.** It only follows shifts up to 30 px.

**Following** (`vision/backdrop.py`): each frame, the empty picture around the balloon is found
again by template matching on a half-size copy, up to 120 px away. The existing phase
correlation then refines what's left. Shifts of 4 px or less count as none, so a steady camera
behaves exactly as before. A weak match (below 0.5) keeps the last shift. This costs about 2 ms
per frame on the laptop and 6 ms on the Pi.

On the 26 Nov flights, the followed centre matched a separate balloon search in every frame to
within about 3 px. On the six flights with the biggest moves, it matched to within 12 px in 93–100%
of the frames where the separate search found the balloon. The misses were 15–25 px, on
motion-blurred frames during the shake.

**`fly.py --aim-balloon RADII`** aims RADII balloon radii above the balloon's centre: 1 is its
top edge, 0 the centre, and it may be negative. The target point you click is only used to find
the balloon at the release. From then on, the aim point follows the balloon. Its position is
the median of the last 5 frames (0.17 s), so the shake doesn't reach the steering. The log's
`target_x` / `target_y` columns show the aim point in every frame. If no balloon is found, the
clicked point is used as before. The run prints:

```
Aim: 1 radii above the plain balloon's centre (1145,661) r 73 px -> (1145,588), following the balloon
```

It works without `--silhouette`. In that case, silhouettes are not used.

**Replays** of all 64 balloon flights plus the two 26 Nov flights:
- **With `--aim-balloon 1`:** the balloon was found in all 66. The aim point stays steady except
  in the first 2 s after the release, when the camera shakes.
- **With `--silhouette`:** 47 replays were unchanged. 13 changed on passes at the balloon, as
  the alignment now holds through the knock. The cue got more frames in three of them: 202449
  (0 → 8), 201850 (1 → 10) and 202900 (3 → 8). I checked them by eye: all of those frames are
  on the plane.

  Four more replays ran longer than the earlier ones but were identical where both ran. One of
  them, 183610, also used the cue in its extra part; those frames have not been checked by eye.

`tests/test_backdrop.py` covers:
- knocks of up to 59 px;
- a steady camera;
- silhouettes after a knock;
- a blocked frame;
- the aim point and its median;
- the flag.

**The real fix is the camera mount.** The shake right after the release comes just as the
tracker first picks up the plane, and is the likely cause of fly_092058's bad 215 px jump.
