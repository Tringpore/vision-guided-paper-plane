"""Fly: track the plane and steer it through the DAC.

    python3 pi/fly.py                         # DRY RUN: prints/logs commands, DAC untouched
    python3 pi/fly.py --arm                   # drives the DAC (transmitter sticks) for real
    python3 pi/fly.py --video data/flight02.mp4 --release-at 2.7 --target-px 1152,400
                                              # dry run on a recording (laptop or Pi)
    python3 pi/fly.py --arm --save-video      # + record what the camera saw (half size)

--save-video: <recordings>/fly_<time>.mp4 (1152x648, the camera's frames at
half size; full size slows the tracker on the Pi 5), with fly_<time>_pts.txt
(frame times) and fly_<time>.json (camera settings), next to the log. The
log's cam_ms column is each frame's camera time since the first frame, the
same clock as the _pts.txt, so log rows and video frames line up. Replay it
with --video (frames are scaled back up to the camera size).

--launch runway: the plane rolls along the floor as soon as the motors start;
full throttle, steering centred until it lifts off, then guidance (no spin-up).
--launch throw-in: the motors run at 80% (--throw-throttle) as soon as they
start, steering centred; hold the plane OUT of the picture and throw it into
view. Guidance starts once the tracker has held it for 3 frames; not seen
within 6 s (--wait-max) = motors off.

Startup scene check (with --static-mask, i.e. throw-in; 22 Nov 2026): before
anything else - sticks at zero throttle, centred - fly.py looks at the empty
scene (~1.5 s of camera, 10 frames), sweeps it at full size in the tracker's
400 px windows with the tracker's colours and plane checker
(vision/scenery.py), prints SCENE CHECK: OK / CAUTION with every spot that
looks like a wing pair (e.g. the red barrier rope by the glass door, next to
the target, under a blue white balance), gives those spots to the tracker's
scenery guard (it may not JUMP there while following the plane) and writes
<recordings>/scenery.json. Only then does the flight start (arm, THROW IT IN).
KEEP THE PLANE OUT OF VIEW during it. --no-scene-check: skip it; then
scenery.json is used if it matches (pi/pick_config.py, pi/scene_check.py) and
the guard also learns while waiting. A --video replay scans the clip's frames
before --release-at instead (and writes no file).

--launch throw --servo-pin 18: the plane sits on the launcher rail, held by
the servo latch (pi/servo.py hold first). Motors at full for --spinup s while
held, then the Pi opens the latch (only with --arm; a dry run prints it),
--settle s straight at full power, then guidance. --find-within S: motors off
if the tracker hasn't held the plane S s after the release. The servo is
back at hold at the end of the run (the rail is ready to reload).
--button-pin 16: a pushbutton (to 3V3) - a press while the motors spin up
releases the plane at once; after the release a press toggles the latch.
--wait-button: no timed release, only the button (not pressed: motors off at
--max-run, the latch never opens).

Sequence (control/controller.py, FlightPlan): connect pulse (off -> full -> off,
the receiver needs it; sequence.connect_pulse_s, --no-connect skips it) -> arm at zero throttle -> spin up
at launch throttle -> RELEASE (the launcher servo fires here with --servo-pin)
-> guidance -> motors off after the flight / run timer. On any exit (end,
Ctrl+C, error) the sticks go back to zero throttle, centred steering.

The target is found by the detector during arming/spin-up (the camera is
still): the median position of the blue ball. With --arm, flying without a
target is refused; give --target-px to set it by hand.

Before the first --arm run, check the outputs on the bench (pi/dac_check.py)
and every NEEDS CHECKING item in docs/CONTROL.md.
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# Default plane checker (20 Nov: v7 accepts the launcher's close pass, v6 did not). The .hef runs on
# the Pi's Hailo; elsewhere (laptop replays) the .onnx. --verify picks another, --no-verify turns it off.
CHECKER = "results/verifier/models/plane_checker_v7"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pi"))

from control.controller import FlightPlan, Outputs, load_control_config  # noqa: E402
from control.dac import DryRunDAC  # noqa: E402
from live_track import (CameraSource, FrameSaver, LiveTracker, PatchSaver, VideoSource,  # noqa: E402
                        add_learned_args, apply_learned_args, boottime_ns)
from light_check import AutoGain, StartCheck  # noqa: E402
import target as saved_target  # noqa: E402
from vision.detector import load_config  # noqa: E402

LOG_COLS = ["frame", "t_s", "phase", "note", "throttle", "steering", "v_throttle", "v_steering",
            "status", "cue", "x", "y", "ye_m", "ze_m", "range_m", "target_x", "target_y", "track_ms", "cam_ms", "width", "roll",
            "i_steer", "i_throttle"]


class TargetLocator:
    """Median position of the target over the frames before release."""

    def __init__(self, detector, every=3, needed=5):
        self.det, self.every, self.needed = detector, every, needed
        self.found = []
        self.fixed = None

    def look(self, image, frame_no):
        if self.fixed is None and frame_no % self.every == 0:
            t, _ = self.det.detect_target(image)
            if t is not None:
                self.found.append((t.cx, t.cy))

    def position(self):
        if self.fixed is not None:
            return self.fixed
        if len(self.found) >= self.needed:
            return (statistics.median(p[0] for p in self.found),
                    statistics.median(p[1] for p in self.found))
        return None

    def lock(self):
        self.fixed = self.position()
        return self.fixed


def default_checker():
    """The default plane checker: CHECKER .hef where the Hailo library is installed (the Pi), else the
    .onnx; None if neither file is here."""
    import importlib.util
    exts = (".hef", ".onnx") if importlib.util.find_spec("hailo_platform") else (".onnx",)
    for ext in exts:
        path = REPO / (CHECKER + ext)
        if path.exists():
            return str(path)
    return None


SCAN_FRAMES = 10        # startup scene check: empty-scene frames swept at full size (vision/scenery.py)
SCAN_SECONDS = 1.5      # ... spread over this long, after ~10 frames for the camera to settle
SCAN_HITS = 1           # the plane is out of view, so a pair seen once is scenery. The rope by the glass
                        # door paired in only ~30% of frames (fly_173219: 7 of 23 full-size pictures
                        # before the launch): 10 frames, 1 hit finds it ~97% of the time, 6 frames and
                        # 2 hits only ~58%.


def camera_scan_frames(settings, cam_size, n=SCAN_FRAMES, seconds=SCAN_SECONDS):
    """n frames of the live camera (locked settings), from its own short stream, closed again."""
    cam = CameraSource(cam_size, 30, settings)
    it = iter(cam)
    every = max(int(30 * seconds / n), 1)
    frames, k = [], 0
    try:
        for frame, _, _ in it:
            k += 1
            if k > 10 and (k - 10) % every == 0:
                frames.append(frame.copy())
            if len(frames) >= n:
                break
    finally:
        it.close()                      # stops and closes the camera before the flight opens it
    return frames


def video_scan_frames(path, release_at, cam_size, n=SCAN_FRAMES):
    """n frames of a recording before --release-at (the pre-launch, empty scene)."""
    note = Path(path).with_suffix(".json")
    half = note.exists() and "scale_from_camera" in json.loads(note.read_text())
    end = release_at if release_at is not None else 1.0
    pre = []
    for i, (frame, t, _) in enumerate(VideoSource(path, size=cam_size if half else None)):
        if t >= end:
            break
        if i % 3 == 0:
            pre.append(frame)
    step = max(len(pre) // n, 1)
    return pre[::step][:n]


def scene_check(a, live, settings, cam_size):
    """Startup scene check (scenery guard on, i.e. --static-mask and not --no-static-guard): look at
    the empty scene for ~2 s before the flight starts, sweep it at full size in the tracker's windows
    with the tracker's colours and plane checker (vision/scenery.py), print the verdict, preload the
    spots into the tracker's guard and save <recordings>/scenery.json. With --no-scene-check (or too
    few frames): load scenery.json if it matches, as pi/pick_config.py / pi/scene_check.py wrote it.
    Returns the note for the flight log (None with the guard off)."""
    from vision import scenery
    tr = live.tracker
    if not tr._guard_on():
        return None
    relax, cell = tr.p["relax_tracking"], tr.p["static_cell_px"]

    def from_file():
        cells, note = scenery.load(a.recordings, settings, a.config, relax, cell)
        if cells is not None:
            tr.preload_scenery(cells)
        print(f"Scenery guard: {note}", flush=True)
        return note

    if a.no_scene_check:
        return from_file()
    t0 = time.perf_counter()
    if a.video:
        frames = video_scan_frames(a.video, a.release_at, cam_size)
    else:
        print(f"Scene check: keep the plane OUT of view - looking at the empty scene "
              f"(~{SCAN_SECONDS + 1:.0f} s) ...", flush=True)
        frames = camera_scan_frames(settings, cam_size)
    if len(frames) < 2:
        print("Scene check: too few frames.", flush=True)
        return from_file()
    cells, pairs = scenery.scan(frames, tr.det.cfg, relax, tr.verifier, hits=SCAN_HITS, cell=cell,
                                tile=int(tr.p["static_scan_px"]))
    tgt = tuple(float(v) for v in a.target_px.split(",")) if a.target_px else None
    lines = scenery.report(cells, pairs, tgt)
    for line in lines:
        print(line, flush=True)
    tr.preload_scenery(cells)
    saved = ""
    if not a.video:                     # a replay doesn't overwrite the live scenery file
        scenery.save(a.recordings, cells, pairs, settings, a.config, relax, len(frames), cell)
        saved = f", saved to {scenery.FILE}"
    took = time.perf_counter() - t0
    print(f"Scene check done in {took:.1f} s ({len(frames)} frames){saved}.", flush=True)
    return f"scene check at start ({took:.1f} s): {lines[0]}"


def main():
    p = argparse.ArgumentParser(description="Track the plane and steer it through the DAC.")
    p.add_argument("--arm", action="store_true", help="drive the DAC for real (default: dry run)")
    p.add_argument("--launch", choices=["throw", "runway", "throw-in"],
                   help="throw: spin up while held, then release; runway: rolls as soon as the motors "
                        "start, guidance after lift-off; throw-in: motors at --throw-throttle until the "
                        "plane is thrown into the picture, then guidance (default: sequence.launch)")
    p.add_argument("--out-of-view", action="store_true",
                   help="throw / runway: the plane starts OUT of the picture (e.g. the robot-dog launcher beside "
                        "the camera), so --static-mask and the startup scene check stay on, as for a throw-in: "
                        "the stand, rope and posters near the target are learned as scenery before the launch")
    p.add_argument("--throw-throttle", type=float, metavar="F",
                   help="throw-in: throttle while waiting for the plane (sequence.throw_in_throttle, default 0.8)")
    p.add_argument("--wait-max", type=float, metavar="S",
                   help="throw-in: motors off if the plane isn't seen within this long "
                        "(sequence.throw_in_max_s, default 6)")
    p.add_argument("--settle", type=float, metavar="S",
                   help="throw-in: after the plane is seen (throw: after the release), steering centred for "
                        "this long before guidance steers, at the same throttle as while held (--throw-throttle; "
                        "throw: the launch throttle) (sequence.throw_in_settle_s, default 0.5; "
                        "throw: sequence.throw_settle_s, default 0; 0 = off)")
    p.add_argument("--flight-s", type=float, metavar="S",
                   help="guided flight time: motors off this long after guidance starts "
                        "(sequence.flight_s, default 4.5). --max-run still ends the run first if it comes "
                        "sooner (it counts from when the motors started, before the launch)")
    p.add_argument("--servo-pin", type=int, metavar="GPIO",
                   help="launcher servo on this GPIO's hardware PWM (12, 13, 18 or 19; launcher.servo_pin): "
                        "held from the start, released at the release moment (--launch throw, only with --arm)")
    p.add_argument("--servo-hold", type=float, metavar="DEG", help="servo angle that holds the plane (launcher.hold_deg, default 0)")
    p.add_argument("--servo-release", type=float, metavar="DEG",
                   help="servo angle that lets it go (launcher.release_deg, default 180)")
    p.add_argument("--servo-continuous", action="store_true",
                   help="a continuous-rotation (360 deg) servo (launcher.continuous, the default): held = the "
                        "stop pulse, release = spin at --servo-spin-us for --servo-spin-s, then stop")
    p.add_argument("--servo-positional", action="store_true",
                   help="a normal 180 deg servo: hold / release at --servo-hold / --servo-release degrees")
    p.add_argument("--servo-spin-us", type=float, metavar="US",
                   help="continuous servo: release pulse (launcher.spin_us, default 2000; below the stop pulse = "
                        "the other way)")
    p.add_argument("--servo-spin-s", type=float, metavar="S",
                   help="continuous servo: release spin time (launcher.spin_s, default 1.1)")
    p.add_argument("--servo-rewind-s", type=float, metavar="S",
                   help="continuous servo: reset spin time, the other way (launcher.rewind_s, default 0.95)")
    p.add_argument("--servo-reset-after", type=float, metavar="S",
                   help="continuous servo: the launcher resets itself S s after the release starts "
                        "(launcher.reset_after_s, default 3; 0 = never)")
    p.add_argument("--servo-stop-us", type=float, metavar="US",
                   help="continuous servo: pulse at which it stands still (launcher.stop_us, default 1500)")
    p.add_argument("--button-pin", type=int, metavar="GPIO",
                   help="pushbutton between this GPIO and 3V3 (launcher.button_pin; with --servo-pin): a press while "
                        "the motors spin up with the plane held releases it now; after the release a press toggles "
                        "the latch (hold <-> release)")
    p.add_argument("--wait-button", action="store_true",
                   help="with --button-pin: no timed release - the motors spin up and the plane is released only "
                        "when the button is pressed (never pressed: motors off at --max-run, latch never opened)")
    p.add_argument("--button-at", type=float, nargs="+", metavar="S",
                   help="dry run / --video: pretend the button was pressed at these times (s from the start)")
    p.add_argument("--launch-throttle", type=float, metavar="F",
                   help="throw: throttle while held on the rail and during --settle after the release "
                        "(sequence.launch_throttle, default 1.0)")
    p.add_argument("--spinup", type=float, metavar="S",
                   help="throw: motors at launch throttle while the plane is held, before the release "
                        "(sequence.spinup_s, default 2.5)")
    p.add_argument("--find-within", type=float, metavar="S",
                   help="throw: motors off if the plane isn't tracked within S s of the release "
                        "(sequence.release_find_s, default 0 = off)")
    p.add_argument("--max-run", type=float, metavar="S",
                   help="hard limit: motors off this long after they start, whatever the phase "
                        "(sequence.max_run_s, default 8)")
    p.add_argument("--roll-max", type=float, metavar="S",
                   help="runway: longest floor roll before lift-off; not lifted off by then = motors off "
                        "(sequence.roll_max_s, default 1.5)")
    p.add_argument("--roll-steering", type=float, metavar="F",
                   help="runway: keep-straight steering on the floor roll, at most this (0..1 of full stick; "
                        "sequence.roll_steering, default 0 = centred). Try 0.15")
    p.add_argument("--horizon-y", type=float, metavar="PX",
                   help="runway lift-off and throw-in landed check: image row of the far floor line, full-size px (camera.horizon_y; "
                        "default the picture's centre). Click it in tools/pi_view.py")
    p.add_argument("--min-throttle", type=float, metavar="F",
                   help="lowest throttle guidance may ask for, 0..1 (guidance.min_throttle, default 0.73); "
                        "higher keeps thrust up in turns")
    p.add_argument("--kp-y", type=float, metavar="G",
                   help="guidance sideways gain: steering per metre the plane is off the camera->target line "
                        "(guidance.kp_y, default 0.4)")
    p.add_argument("--kd-y", type=float, metavar="G",
                   help="guidance sideways damping: steering per m/s of sideways drift (guidance.kd_y, default 2.0)")
    p.add_argument("--kp-z", type=float, metavar="G",
                   help="guidance height gain: throttle per metre above/below the line (guidance.kp_z, default 3.0)")
    p.add_argument("--kd-z", type=float, metavar="G",
                   help="guidance height damping: throttle per m/s of climb/sink (guidance.kd_z, default 1.5)")
    p.add_argument("--ki-y", type=float, metavar="G",
                   help="guidance sideways integral: steering per metre-second spent off the line "
                        "(guidance.ki_y, default 0 = off). Try 0.02-0.1")
    p.add_argument("--ki-z", type=float, metavar="G",
                   help="guidance height integral: throttle per metre-second above/below the line "
                        "(guidance.ki_z, default 0 = off). Try 0.05-0.3")
    p.add_argument("--i-limit-y", type=float, metavar="F",
                   help="most steering the sideways I term may add, +/- (guidance.i_limit_y, default 0.1)")
    p.add_argument("--i-limit-z", type=float, metavar="F",
                   help="most throttle the height I term may add or take off, +/- (guidance.i_limit_z, default 0.15)")
    p.add_argument("--trim-throttle", type=float, metavar="F",
                   help="throttle with no height error, 0..1 (guidance.trim_throttle, default 0.8)")
    p.add_argument("--max-throttle", type=float, metavar="F",
                   help="highest throttle guidance may ask for, 0..1 (guidance.max_throttle, default 1.0); lower "
                        "keeps a plane that climbs well from shooting back above the target. Not the settle time, "
                        "lost grace or launch")
    p.add_argument("--max-steering", type=float, metavar="F",
                   help="strongest turn guidance may ask for, 0..1 of full stick (guidance.max_steering, "
                        "default 0.7); lower = gentler turns")
    p.add_argument("--roll-range", type=float, metavar="DEG",
                   help="correct the range for banking: width / cos(roll), roll capped at DEG (e.g. 60; "
                        "plane.roll_range_max_deg). 0 = off (default)")
    p.add_argument("--max-range-rate", type=float, metavar="MPS",
                   help="the measured range may change at most this many m/s (e.g. 8; "
                        "plane.max_range_rate_mps). 0 = off (default)")
    p.add_argument("--bank-limit", type=float, metavar="DEG",
                   help="bank-angle limit: when the tracker sees the plane banked more than this (deg, either "
                        "way), steering is pushed towards level (guidance.bank_limit_deg, default 0 = off). "
                        "Try 30")
    p.add_argument("--bank-level", type=float, metavar="F",
                   help="steering towards level per degree past --bank-limit (guidance.bank_level_per_deg, "
                        "default 0.02)")
    p.add_argument("--hold-frames", type=int, metavar="N",
                   help="after N guidance frames in a row at --max-steering the same way, centre the steering "
                        "for --rest-frames (guidance.hold_frames, default 0 = off). Try 8")
    p.add_argument("--rest-frames", type=int, metavar="N",
                   help="frames of centred steering after --hold-frames (guidance.rest_frames, default 6)")
    p.add_argument("--lost-grace", type=float, metavar="S",
                   help="after the plane is lost (or its prediction leaves the picture), keep the motors on "
                        "for this long before cutting them, steering centred (guidance.lost_grace_s, default 0 = off)")
    p.add_argument("--lost-grace-throttle", type=float, metavar="F",
                   help="throttle during --lost-grace, 0..1 (guidance.lost_grace_throttle, default 1.0)")
    p.add_argument("--no-connect", action="store_true",
                   help="skip the connect pulse (receiver already connected, e.g. with pi/bench.py connect)")
    p.add_argument("--video", help="replay a recorded clip instead of the camera (always dry run)")
    p.add_argument("--pace", action="store_true",
                   help="--video: play at the clip's real speed, so timings match a live run")
    p.add_argument("--release-at", type=float,
                   help="replays: time (s) in the clip when the plane leaves the launcher")
    p.add_argument("--target-px", help="target position in the image, x,y (default: find the ball); 'saved' = "
                        "the point clicked in tools/pi_view.py's send mode (<recordings>/target.txt)")
    p.add_argument("--aim-balloon", type=float, metavar="RADII",
                   help="aim this many balloon radii above the balloon's centre (1 = its top edge, 0 = centre, "
                        "may be negative) instead of at --target-px. The balloon is found around --target-px at "
                        "the release and followed when the launch knocks the camera (26 Nov: 30-59 px). If no "
                        "balloon is found, the clicked target is used as before.")
    p.add_argument("--seconds", type=float, help="stop after this long (default: end of the run timer)")
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    p.add_argument("--control", default=REPO / "config" / "control.json")
    p.add_argument("--recordings", default=str(Path.home() / "recordings"))
    p.add_argument("--log", help="CSV of every frame's command (default: <recordings>/fly_<time>.csv)")
    p.add_argument("--left-motor", type=float, metavar="SCALE",
                   help="left motor gets this fraction of its command (outputs.left_motor_scale), e.g. 0.75")
    p.add_argument("--right-motor", type=float, metavar="SCALE",
                   help="right motor gets this fraction of its command (outputs.right_motor_scale)")
    p.add_argument("--save-video", action="store_true",
                   help="also record the camera (half size) to <recordings>/fly_<time>.mp4 + _pts.txt + .json")
    p.add_argument("--save-patches", action="store_true",
                   help="also save full-size patches around the plane to <recordings>/fly_<time>_patches/ "
                        "(the video is half size: too small to measure a far plane)")
    p.add_argument("--save-frames", type=int, metavar="N", default=0,
                   help="also save every N-th whole camera picture at full size to <recordings>/fly_<time>_frames/ "
                        "(JPEG, ~17 ms CPU each in the background; 3 = 10 a second)")
    p.add_argument("--auto-gain", action=argparse.BooleanOptionalAction, default=None,
                   help="at the start (arm phase, plane out of view) set the camera gain so the picture is as "
                        "bright as when camera.json was made (record.py check); white balance and shutter stay "
                        "locked. Up to 1.5x either way; camera.json is not changed (pi/light_check.py AutoGain). "
                        "On by default with the camera; --no-auto-gain keeps camera.json's gain")
    p.add_argument("--no-verify", action="store_true",
                   help=f"fly without the plane checker (by default {CHECKER}.hef on the Hailo, else .onnx)")
    p.add_argument("--no-scene-check", action="store_true",
                   help="skip the startup scene check (with --static-mask: ~2 s looking at the empty scene before "
                        "THROW IT IN, for spots that look like the plane); then <recordings>/scenery.json is "
                        "loaded if it matches, and the tracker learns scenery while waiting")
    p.add_argument("--colour-check", action="store_true",
                   help="also warn if the colour cue finds no wing pair in the plane's first second in view "
                        "(the light check on the first frames is always on)")
    add_learned_args(p)
    a = p.parse_args()
    a.target_from = "--target-px saved" if (a.target_px or "").strip().lower() == saved_target.SAVED \
        else "--target-px"
    a.target_px = saved_target.resolve(a.target_px, a.recordings)
    if a.target_from == "--target-px saved":
        print(f"Target from {Path(a.recordings) / saved_target.FILE}: {a.target_px}", flush=True)

    if a.arm and a.video:
        raise SystemExit("--arm is only for the live camera.")
    if a.save_video and a.video:
        raise SystemExit("--save-video is only for the live camera.")
    if a.no_verify:
        a.verify = None
    elif a.verify is None:
        a.verify = default_checker()
        if a.verify is None:
            print(f"WARNING: default plane checker {CHECKER}.hef/.onnx not found: flying without it "
                  "(give --verify, or --no-verify to silence this)", flush=True)
    det_cfg = apply_learned_args(load_config(a.config), a)
    cfg = load_control_config(a.control)
    if a.left_motor is not None:
        cfg["outputs"]["left_motor_scale"] = a.left_motor
    if a.right_motor is not None:
        cfg["outputs"]["right_motor_scale"] = a.right_motor
    seq = cfg["sequence"]
    if a.launch:
        seq["launch"] = a.launch.replace("-", "_")
    runway = seq["launch"] == "runway"
    throw_in = seq["launch"] == "throw_in"
    out_of_view = throw_in or a.out_of_view          # the plane isn't in the picture at the start
    if not out_of_view and det_cfg.get("tracker", {}).get("static_mask_s", 0) > 0:
        # the scenery mask learns the scene with the plane out of view; a plane sitting in view
        # from the start (runway, or held before a throw) would be masked as scenery
        print("Note: --static-mask needs the plane out of view at the start: --launch throw-in, or "
              "--out-of-view (e.g. the robot-dog launcher beside the camera); turned off.")
        det_cfg["tracker"]["static_mask_s"] = 0.0
    elif a.out_of_view and not throw_in and det_cfg.get("tracker", {}).get("static_mask_s", 0) > 0:
        print(f"{seq['launch']} launch with the plane out of view (--out-of-view): scenery mask "
              f"{det_cfg['tracker']['static_mask_s']:g} s and the scene check stay on - keep the plane "
              "out of the picture until the launch.", flush=True)
    if a.throw_throttle is not None:
        seq["throw_in_throttle"] = min(max(a.throw_throttle, 0.0), 1.0)
    if a.wait_max is not None:
        seq["throw_in_max_s"] = a.wait_max
    if a.max_run is not None:
        seq["max_run_s"] = a.max_run
    if a.settle is not None:
        seq["throw_in_settle_s"] = seq["throw_settle_s"] = max(a.settle, 0.0)
    if a.spinup is not None:
        seq["spinup_s"] = max(a.spinup, 0.0)
    if a.find_within is not None:
        seq["release_find_s"] = max(a.find_within, 0.0)
    if a.launch_throttle is not None:
        seq["launch_throttle"] = min(max(a.launch_throttle, 0.0), 1.0)
    launcher = cfg.setdefault("launcher", {})
    if a.servo_pin is not None:
        launcher["servo_pin"] = a.servo_pin
    if a.servo_hold is not None:
        launcher["hold_deg"] = a.servo_hold
    if a.servo_release is not None:
        launcher["release_deg"] = a.servo_release
    if a.servo_continuous:
        launcher["continuous"] = True
    if a.servo_positional:
        launcher["continuous"] = False
    for k, v in (("spin_us", a.servo_spin_us), ("spin_s", a.servo_spin_s), ("stop_us", a.servo_stop_us),
                 ("rewind_s", a.servo_rewind_s), ("reset_after_s", a.servo_reset_after)):
        if v is not None:
            launcher[k] = v
    if launcher.get("servo_pin") is not None and seq["launch"] != "throw":
        sys.exit("--servo-pin is for --launch throw (the plane held on the rail, released by the servo).")
    if a.button_pin is not None:
        launcher["button_pin"] = a.button_pin
    use_button = a.button_pin is not None or a.button_at or a.wait_button
    if use_button and launcher.get("servo_pin") is None:
        sys.exit("--button-pin / --wait-button / --button-at need --servo-pin (the button moves the launcher servo).")
    if a.wait_button:
        seq["spinup_s"] = seq["max_run_s"]          # released only by the button; else the run timer ends it
    if a.flight_s is not None:
        seq["flight_s"] = max(a.flight_s, 0.0)
    if a.roll_max is not None:
        seq["roll_max_s"] = a.roll_max
    if a.roll_steering is not None:
        seq["roll_steering"] = min(max(a.roll_steering, 0.0), 1.0)
    if a.horizon_y is not None:
        cfg["camera"]["horizon_y"] = a.horizon_y
    if a.min_throttle is not None:
        cfg["guidance"]["min_throttle"] = min(max(a.min_throttle, 0.0), 1.0)
    for k in ("kp_y", "kd_y", "kp_z", "kd_z", "ki_y", "ki_z", "i_limit_y", "i_limit_z"):
        if getattr(a, k) is not None:
            cfg["guidance"][k] = max(getattr(a, k), 0.0)
    if a.trim_throttle is not None:
        cfg["guidance"]["trim_throttle"] = min(max(a.trim_throttle, 0.0), 1.0)
    if a.max_throttle is not None:
        cfg["guidance"]["max_throttle"] = min(max(a.max_throttle, 0.0), 1.0)
    if cfg["guidance"].get("max_throttle", 1.0) < cfg["guidance"]["min_throttle"]:
        sys.exit(f"--max-throttle {cfg['guidance']['max_throttle']:g} is below --min-throttle "
                 f"{cfg['guidance']['min_throttle']:g}.")
    if a.max_steering is not None:
        cfg["guidance"]["max_steering"] = min(max(a.max_steering, 0.0), 1.0)
    if a.lost_grace is not None:
        cfg["guidance"]["lost_grace_s"] = max(a.lost_grace, 0.0)
    if a.lost_grace_throttle is not None:
        cfg["guidance"]["lost_grace_throttle"] = min(max(a.lost_grace_throttle, 0.0), 1.0)
    if a.roll_range is not None:
        cfg["plane"]["roll_range_max_deg"] = min(max(a.roll_range, 0.0), 89.0)
    if a.max_range_rate is not None:
        cfg["plane"]["max_range_rate_mps"] = max(a.max_range_rate, 0.0)
    if a.bank_limit is not None:
        cfg["guidance"]["bank_limit_deg"] = min(max(a.bank_limit, 0.0), 90.0)
    if a.bank_level is not None:
        cfg["guidance"]["bank_level_per_deg"] = max(a.bank_level, 0.0)
    if a.hold_frames is not None:
        cfg["guidance"]["hold_frames"] = max(a.hold_frames, 0)
    if a.rest_frames is not None:
        cfg["guidance"]["rest_frames"] = max(a.rest_frames, 1)
    if a.no_connect:
        seq["connect_pulse_s"] = 0.0
    if a.release_at is not None:            # line the plan up with the clip's launch
        seq["connect_pulse_s"] = 0.0        # no connect pulse in a replay
        seq["spinup_s"] = 0.0 if (runway or throw_in) else min(seq["spinup_s"], a.release_at)
        seq["arm_s"] = a.release_at - seq["spinup_s"]

    if a.arm:
        from control.dac import GP8413
        dac = GP8413()
    else:
        dac = DryRunDAC()
    outputs = Outputs(cfg, dac)
    plan = FlightPlan(cfg)
    state = {"released_servo": False}
    on_msg = ("\n>>> MOTORS ON - ROLLING <<<\n" if runway else
              f"\n>>> MOTORS ON {seq['throw_in_throttle']:.0%} - THROW IT IN <<<\n" if throw_in else
              "\n>>> RELEASE <<<\n")
    # launcher servo: the real one only with --arm on the camera (never on a dry run or a replay)
    from control.servo import make_servo
    try:
        servo = make_servo(launcher, real=a.arm and not a.video)
    except (RuntimeError, ValueError) as e:
        sys.exit(f"Launcher servo: {e}")
    if servo is not None:
        servo.hold()
        if not servo.is_holding():
            sys.exit(f"Launcher servo on GPIO {servo.pin} didn't read back as holding: not flying.")
        print(f"Launcher servo on GPIO {servo.pin}: "
              + (f"stopped ({servo.describe()})" if servo.continuous else f"holding at {servo.hold_deg:g} deg")
              + ("" if a.arm and not a.video else " (dry run: it won't move)"), flush=True)

    # pushbutton: real GPIO only on the camera (a dry run on the Pi reads it too; the servo stays dry)
    from control.servo import ToggleButton, toggle
    button = None
    if use_button and not a.video and a.button_at is None:
        bpin = int(launcher.get("button_pin") or 16)
        try:
            button = ToggleButton(bpin)
        except Exception as e:                      # not a Pi, pin busy, ...
            sys.exit(f"Pushbutton on GPIO {bpin}: {e}")
        print(f"Pushbutton on GPIO {bpin}: press during spin-up = release now; after it = toggle the latch.",
              flush=True)
    presses_at = sorted(a.button_at or [])

    def on_reset():
        state["launcher_reset"] = time.monotonic() - state["released_at"]
        print(f"Launcher reset by itself ({servo.rewind_us:g} us for {servo.rewind_s:g} s): started "
              f"{servo.reset_after_s:.1f} s after the release, done at {state['launcher_reset']:.1f} s.", flush=True)

    def on_release():
        if servo is not None:
            state["released_at"] = time.monotonic()
            if servo.continuous:
                servo.on_reset = on_reset
            servo.release()
            state["released_servo"] = True
        print(on_msg, flush=True)
    plan.on_release = on_release

    cam_size = (cfg["camera"]["width"], cfg["camera"]["height"])
    stem = time.strftime("fly_%H%M%S")
    video_path = Path(a.recordings) / f"{stem}.mp4" if a.save_video else None
    settings = None
    if a.video:
        note = Path(a.video).with_suffix(".json")             # a --save-video recording: scale it back up
        half = note.exists() and "scale_from_camera" in json.loads(note.read_text())
        if note.exists():                                     # its camera settings, for the light check
            settings = json.loads(note.read_text())
            settings = settings.get("settings", settings)
    else:
        cam_json = Path(a.recordings) / "camera.json"
        settings = json.loads(cam_json.read_text()) if cam_json.exists() else None
        if settings is None:
            print(f"No {cam_json}: camera on auto exposure (run record.py check first).")

    # The tracker (and its plane checker) first: the startup scene check uses the same checker, and
    # only one program can hold the Hailo. The scene check runs before the flight's camera stream
    # starts, so the flight's video, log and timing are exactly as without it.
    live = LiveTracker(det_cfg)
    outputs.safe()                       # sticks at zero throttle, centred, from here on
    scenery_note = scene_check(a, live, settings, cam_size)

    if a.video:
        source = VideoSource(a.video, pace=a.pace, size=cam_size if half else None)
    else:
        if video_path:
            video_path.parent.mkdir(parents=True, exist_ok=True)
        source = CameraSource(cam_size, 30, settings, record=video_path)
    patches = PatchSaver(Path(a.recordings if not a.video else REPO / "results") / f"{stem}_patches") \
        if a.save_patches else None
    frames = FrameSaver(Path(a.recordings if not a.video else REPO / "results") / f"{stem}_frames", a.save_frames) \
        if a.save_frames > 0 else None
    targets = TargetLocator(live.tracker.det)
    if a.target_px:
        targets.fixed = tuple(float(v) for v in a.target_px.split(","))
    auto_gain = None
    if a.auto_gain is not False:          # on unless --no-auto-gain
        if a.video or settings is None:
            if a.auto_gain:                   # only when asked for by name
                print("Note: --auto-gain needs the camera and its camera.json; off.")
        else:
            auto_gain = AutoGain(settings, source.set_gain)
            if auto_gain.start_msg:
                print(auto_gain.start_msg)
    # light vs --config on the first frames (arm phase); pi/light_check.py. With --auto-gain, on
    # frames after the gain has been set and settled (still in the 1 s arm phase).
    start_check = StartCheck(settings, a.config, plane_in_view=not out_of_view, colour_check=a.colour_check,
                             **({"sample": (22, 24, 26, 28, 29)} if auto_gain and not auto_gain.done else {}))

    log_path = a.log or str(Path(a.recordings if not a.video else REPO / "results") / f"{stem}.csv")
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "w", newline="")
    log = csv.writer(fh)
    log.writerow(LOG_COLS)
    state.update({"last_print": 0.0, "aborted": False, "target": None, "t_first": None})
    cmd_ms = []     # camera capture (or paced replay frame) -> DAC command written
    want_backdrop = bool(live.tracker.p.get("silhouette")) or a.aim_balloon is not None
    pre_frames = []     # a few frames before the release: their median is the empty balloon

    def on_state(s, info):
        n, t = info["frame"], info["t"]
        if state["t_first"] is None:
            state["t_first"] = t
        el = 0.0 if plan.t0 is None else t - plan.t0
        n_press = button.take() if button is not None else 0
        while presses_at and el >= presses_at[0]:
            presses_at.pop(0)
            n_press += 1
        for _ in range(n_press):
            if not plan.released:
                if plan.trigger_release(el):
                    print(f"\n>>> BUTTON at {el:.2f} s: RELEASE NOW <<<", flush=True)
                else:
                    print(f"Button at {el:.2f} s ignored: the motors aren't spinning up yet.", flush=True)
            elif servo is not None:
                print(f"Button at {el:.2f} s: launcher servo -> {toggle(servo).upper()}", flush=True)
        if el < plan.release_t:
            targets.look(info["image"], n)
            if want_backdrop and n % 6 == 0:            # the empty balloon, for the silhouette cue
                pre_frames.append(info["image"].copy())
                del pre_frames[:-5]
        elif state["target"] is None and not state["aborted"]:
            state["target"] = targets.lock()
            state["clicked"] = state["target"]
            if state["target"] is None and a.arm:
                state["aborted"] = True
                print("No target found before release - aborting (motors off). "
                      "Check the target colour settings or give --target-px.", flush=True)
            if want_backdrop and state["target"] is not None:
                state["backdrop"] = learn_backdrop(live.tracker, pre_frames or [info["image"]], state["target"],
                                                   need=a.aim_balloon is not None)
                if live.tracker.p.get("silhouette"):
                    print(f"Silhouette cue: {state['backdrop']}", flush=True)
                pre_frames.clear()
                if a.aim_balloon is not None:
                    bd = live.tracker.backdrop
                    if bd is None:
                        state["aim"] = f"no balloon found around {state['target']}: flying to the clicked target"
                    else:
                        state["aim_bd"], state["aim_hist"] = bd, []
                        state["target"] = aim_point(bd, a.aim_balloon, state["aim_hist"])
                        state["aim"] = (f"{a.aim_balloon:g} radii above the {bd.kind} balloon's centre "
                                        f"({bd.cx:.0f},{bd.cy:.0f}) r {bd.r:.0f} px -> "
                                        f"({state['target'][0]:.0f},{state['target'][1]:.0f}), following the balloon")
                    print(f"Aim: {state['aim']}", flush=True)
        cmd = plan.step(s, t, state["target"])
        if patches:
            patches.add(n, info["image"], s)
        if state["aborted"]:
            cmd.throttle, cmd.steering, cmd.phase, cmd.note = 0.0, 0.0, "abort", "no target"
        v_thr, v_steer = outputs.send(cmd)
        if info["capture_ns"]:
            cmd_ms.append((boottime_ns() - info["capture_ns"]) / 1e6)
        if frames:                  # after the DAC command, so it adds nothing to the reaction time
            frames.add(n, info["image"])
        if state.get("aim_bd") is not None:     # after the DAC command too: the next frame's target
            bd = state["aim_bd"]
            if not live.tracker.p.get("silhouette"):
                bd.follow(info["image"])        # (with the cue on, the tracker already did this frame)
            state["target"] = aim_point(bd, a.aim_balloon, state["aim_hist"])
        if auto_gain is not None:
            for line in auto_gain.add(n, info["image"]):
                print(line, flush=True)
        for line in start_check.add(n, t, info["image"], s.status, s.cue):     # after the DAC command too
            print(line, flush=True)
        e = cmd.errors
        note = cmd.note + (f"; {s.note}" if getattr(s, "note", None) else "")
        if getattr(s, "note", None):
            print(f"{el:5.1f}s tracker: {s.note}", flush=True)
        log.writerow([n, round(el, 3), cmd.phase, note, round(cmd.throttle, 3), round(cmd.steering, 3),
                      round(v_thr, 3), round(v_steer, 3), s.status, s.cue or "",
                      "" if s.x is None else round(s.x, 1), "" if s.y is None else round(s.y, 1),
                      *(round(e[k], 3) if k in e else "" for k in ("ye", "ze", "range")),
                      *(tuple(round(v, 1) for v in state["target"]) if state["target"] else ("", "")),
                      round(info["track_ms"], 1), round(1000 * (t - state["t_first"]), 1),
                      "" if not s.width else round(s.width, 1), "" if s.roll is None else round(s.roll, 1),
                      *(round(e[k], 3) if k in e else "" for k in ("i_steer", "i_throttle"))])
        now = time.perf_counter()
        if now - state["last_print"] >= 0.5:
            err = f"  ye {e['ye']:+.2f} m  ze {e['ze']:+.2f} m  range {e['range']:.1f} m" if e else ""
            print(f"{el:5.1f}s {cmd.phase:<7} thr {cmd.throttle:.2f} ({v_thr:.2f} V)  "
                  f"steer {cmd.steering:+.2f} ({v_steer:.2f} V)  {s.status:<9}{err}  {cmd.note}", flush=True)
            state["last_print"] = now

    seconds = a.seconds or (plan.connect_t + seq["arm_s"] + seq["max_run_s"] + 1.0)
    print(f"{'ARMED - DRIVING THE DAC' if a.arm else 'DRY RUN (DAC untouched)'}; "
          f"{seq['launch']} launch, {'motors on' if (runway or throw_in) else 'release'} at {plan.release_t:.1f} s"
          + (f" ({seq['throw_in_throttle']:g} until the plane is seen, max {seq['throw_in_max_s']:g} s; "
             f"then still {seq['throw_in_throttle']:g} and straight for {seq['throw_in_settle_s']:g} s)"
             if throw_in else "")
          + (f" (motors at {seq['launch_throttle']:g} while held "
             + ("until the button is pressed" if a.wait_button else f"for {seq['spinup_s']:g} s")
             + ((f", servo GPIO {launcher['servo_pin']} continuous: spin {launcher.get('spin_us', 2000):g} us "
                 f"for {launcher.get('spin_s', 0.4):g} s"
                 + (f", resets itself {launcher['reset_after_s']:g} s later" if launcher.get("reset_after_s") else "")
                 if launcher.get("continuous") else
                 f", servo GPIO {launcher['servo_pin']} {launcher.get('hold_deg', 0):g} -> "
                 f"{launcher.get('release_deg', 180):g} deg") if launcher.get("servo_pin") is not None else "")
             + (f"; then straight for {seq['throw_settle_s']:g} s" if seq.get("throw_settle_s") else "")
             + (f"; motors off if not tracked within {seq['release_find_s']:g} s" if seq.get("release_find_s") else "")
             + ")" if not (runway or throw_in) else "")
          + (f" (roll steering up to {seq['roll_steering']:g})" if runway and seq.get("roll_steering") else "")
          + "; "
          f"settings {Path(a.control).name} "
          f"(span {cfg['plane']['span_m']} m); motors left x{cfg['outputs'].get('left_motor_scale', 1.0):g} "
          f"right x{cfg['outputs'].get('right_motor_scale', 1.0):g} (floor roll only); "
          f"min throttle {cfg['guidance']['min_throttle']:g}; "
          + (f"max throttle {cfg['guidance']['max_throttle']:g}; " if cfg["guidance"].get("max_throttle", 1.0) < 1.0 else "")
          + f"max steering {cfg['guidance']['max_steering']:g}; "
          + f"gains kp_y {cfg['guidance']['kp_y']:g} kd_y {cfg['guidance']['kd_y']:g} kp_z {cfg['guidance']['kp_z']:g} "
            f"kd_z {cfg['guidance']['kd_z']:g} trim {cfg['guidance']['trim_throttle']:g}; "
          + (f"integral ki_y {cfg['guidance'].get('ki_y', 0):g} (limit {cfg['guidance'].get('i_limit_y', 0.1):g}) "
             f"ki_z {cfg['guidance'].get('ki_z', 0):g} (limit {cfg['guidance'].get('i_limit_z', 0.15):g}); "
             if cfg["guidance"].get("ki_y") or cfg["guidance"].get("ki_z") else "")
          + (f"range roll-corrected (roll up to {cfg['plane']['roll_range_max_deg']:g} deg); "
             if cfg["plane"].get("roll_range_max_deg") else "")
          + (f"range rate up to {cfg['plane']['max_range_rate_mps']:g} m/s; "
             if cfg["plane"].get("max_range_rate_mps") else "")
          + (f"bank limit {cfg['guidance']['bank_limit_deg']:g} deg "
             f"({cfg['guidance'].get('bank_level_per_deg', 0.02):g}/deg towards level); "
             if cfg["guidance"].get("bank_limit_deg", 0) > 0 else "")
          + (f"steering centred for {cfg['guidance'].get('rest_frames', 6)} frames after "
             f"{cfg['guidance']['hold_frames']} at the cap; "
             if cfg["guidance"].get("hold_frames", 0) > 0 else "")
          + (f"motors kept at {cfg['guidance'].get('lost_grace_throttle', 1.0):g} for "
             f"{cfg['guidance']['lost_grace_s']:g} s after a loss; "
             if cfg["guidance"].get("lost_grace_s", 0) > 0 else "")
          + (f"plane checker {Path(a.verify).name}; " if a.verify else "no plane checker; ")
          + ("camera gain set at the start (auto gain); " if auto_gain is not None and not auto_gain.done else "")
          + f"guided flight {seq['flight_s']:g} s; run limit {seq['max_run_s']:g} s; "
          + (f"landed at the floor line y {cfg['camera']['horizon_y']:g}: motors off; "
             if throw_in and cfg["camera"].get("horizon_y") is not None
             else ("landed check off (no camera.horizon_y); " if throw_in else ""))
          + f"log {log_path}", flush=True)
    try:
        outputs.safe()
        summary = live.run(source, on_state=on_state, seconds=seconds, quiet=True)
    finally:
        outputs.safe()
        dac.close()
        if button is not None:
            button.close()
        if servo is not None and state["released_servo"]:
            if servo.continuous:
                if servo.reset_pending:     # the run ended before the automatic reset: let it happen
                    print("Waiting for the launcher's automatic reset...", flush=True)
                t_end = time.monotonic() + servo.reset_after_s + servo.spin_s + servo.rewind_s + 2.0
                while (servo.spinning or servo.reset_pending) and time.monotonic() < t_end:
                    time.sleep(0.01)
                reset = state.get("launcher_reset")
                servo.hold()
                print("Launcher servo stopped; " + (f"reset by itself (done {reset:.1f} s after the release)."
                      if reset is not None else "NOT reset: run pi/servo.py rewind."))
            else:
                servo.hold()            # rail ready to reload; the plane has gone
                print(f"Launcher servo back at hold ({servo.hold_deg:g} deg).")
        fh.close()
        if patches:
            saved, dropped = patches.close()
            print(f"Patches: {saved} saved to {patches.folder}" + (f", {dropped} dropped" if dropped else ""))
        if frames:
            saved, dropped = frames.close()
            print(f"Full-size frames: {saved} saved to {frames.folder}" + (f", {dropped} dropped" if dropped else ""))
    print(f"\n{summary['frames']} frames, {summary['fps']:.1f} fps. Sticks back to zero throttle, "
          f"centred steering. Log: {log_path}")
    flight = flight_note(a, cfg, start_check.info, state.get("clicked", state["target"]))
    if auto_gain is not None:
        flight["auto_gain"] = auto_gain.info
    flight["checker"] = Path(a.verify).name if a.verify else None
    if state.get("backdrop") and live.tracker.p.get("silhouette"):
        flight["silhouette"] = state["backdrop"]
    if a.aim_balloon is not None:
        flight["aim_balloon"] = a.aim_balloon
        flight["aim"] = state.get("aim", "no target at the release")
    if scenery_note is not None:
        flight["scenery"] = scenery_note
    if video_path:
        save_video_extras(video_path, source, settings, log_path, summary["frames"], flight)
    save_flight_note(log_path, flight)
    late = summary["learned_late_frames"]
    cmd_ms.sort()
    lat = (f"; camera capture to DAC command {statistics.fmean(cmd_ms):.1f} ms mean "
           f"(95%: {cmd_ms[int(0.95 * (len(cmd_ms) - 1))]:.1f}, max {cmd_ms[-1]:.1f})" if cmd_ms else "")
    print(f"Tracker {summary['track_ms_mean']:.1f} ms/frame (95%: {summary['track_ms_p95']:.1f}){lat}"
          + (f"; YOLO {summary['learned_calls']} calls, answers late by "
             f"{statistics.fmean(late):.1f} frames (max {max(late):.1f})" if late else ""))


def aim_point(bd, radii, hist=None, n=5):
    """--aim-balloon: radii balloon radii above the balloon's centre (1 = top edge). hist: a list
    of recent centres; the median of the last n is used. After the knock the camera shakes
    +-30-50 px from frame to frame for about a second (fly_092830); the median keeps the lasting
    shift without putting that shake into the steering."""
    cx, cy = bd.centre()
    if hist is not None:
        hist.append((cx, cy))
        del hist[:-n]
        cx = sorted(h[0] for h in hist)[len(hist) // 2]
        cy = sorted(h[1] for h in hist)[len(hist) // 2]
    return cx, cy - radii * bd.r


def learn_backdrop(tracker, frames, target, need=False):
    """Silhouette cue: the empty balloon from the median of a few frames before the release (only a
    square around the target, so the release frame isn't held up), handed to the tracker; the
    balloon must also be found in those frames on their own (all but one). Returns a line for
    the log and the flight note."""
    import numpy as np
    from vision.backdrop import DEFAULTS
    img = frames[-1].copy()
    if len(frames) > 1:
        s = int(DEFAULTS["search_px"] + DEFAULTS["max_r"] + 10)
        h, w = img.shape[:2]
        x0, y0 = max(int(target[0]) - s, 0), max(int(target[1]) - s, 0)
        x1, y1 = min(int(target[0]) + s, w), min(int(target[1]) + s, h)
        img[y0:y1, x0:x1] = np.median(np.stack([f[y0:y1, x0:x1] for f in frames]), axis=0).astype(img.dtype)
    bd = tracker.set_backdrop(img, target, confirm=frames if len(frames) > 2 else (), need=need)
    if bd is None:
        return "no balloon found around the target: off"
    return f"{bd.kind} balloon at ({bd.cx:.0f},{bd.cy:.0f}) r {bd.r:.0f} px"


def flight_note(a, cfg, light, target):
    """What tools/score_flight.py needs to know about the run, for the flight's .json."""
    return {"config": Path(str(a.config)).name, "light": light.get("light"), "light_check": light,
            "control": Path(str(a.control)).name, "launch": cfg["sequence"]["launch"],
            "target_px": None if target is None else [round(v, 1) for v in target],
            "target_from": getattr(a, "target_from", "--target-px") if a.target_px else "found",
            "horizon_y": cfg["camera"].get("horizon_y"), "max_steering": cfg["guidance"]["max_steering"],
            "span_m": cfg["plane"]["span_m"], "armed": bool(a.arm),
            "out_of_view": bool(getattr(a, "out_of_view", False)),
            "guidance": {k: cfg["guidance"].get(k) for k in ("kp_y", "kd_y", "kp_z", "kd_z", "ki_y", "ki_z",
                                                             "i_limit_y", "i_limit_z", "trim_throttle",
                                                             "min_throttle", "max_throttle", "lost_grace_s",
                                                             "lost_grace_throttle")},
            "sequence": {k: cfg["sequence"].get(k) for k in ("throw_in_throttle", "throw_in_settle_s",
                                                             "flight_s", "max_run_s")}}


def save_flight_note(log_path, flight):
    """<log>.json: the flight note, merged into a --save-video note of the same name; a .json not
    written by fly.py is left alone."""
    path = Path(log_path).with_suffix(".json")
    note = json.loads(path.read_text()) if path.exists() else {}
    if note and not str(note.get("made_by", "")).startswith("pi/fly.py"):
        print(f"Not writing the flight note: {path} exists and isn't fly.py's.")
        return
    note.setdefault("made_by", "pi/fly.py")
    note["flight"] = flight
    path.write_text(json.dumps(note, indent=2))


def save_video_extras(video_path, source, settings, log_path, frames_tracked, flight=None):
    """After a --save-video run: the frame-times file and a settings note, like record.py's."""
    from record import pts_from_mp4, pts_text
    try:
        times = pts_from_mp4(video_path)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"Video {video_path}, but couldn't read its frame times ({e}).")
        return
    times = [t - times[0] for t in times] if times else times
    video_path.with_name(f"{video_path.stem}_pts.txt").write_text(pts_text(times))
    note = {**(settings or {}), "width": source.record_size[0], "height": source.record_size[1],
            "bitrate": source.bitrate, "scale_from_camera": 0.5, "made_by": "pi/fly.py --save-video",
            "log": str(log_path), "frames_in_video": len(times), "frames_tracked": frames_tracked}
    if flight:
        note["flight"] = flight
    video_path.with_suffix(".json").write_text(json.dumps(note, indent=2))
    missed = len(times) - frames_tracked
    print(f"Video {video_path} ({len(times)} frames, {video_path.stat().st_size / 1e6:.0f} MB)"
          + (f"; the tracker missed {missed} of them" if missed > 0 else ""))


if __name__ == "__main__":
    main()
