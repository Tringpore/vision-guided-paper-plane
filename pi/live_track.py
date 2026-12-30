"""Track the plane live from the Pi camera.

    python3 pi/live_track.py [--seconds 20] [--log ~/recordings/live01.csv]
    python3 pi/live_track.py --video data/flight02.mp4      # same loop, recorded frames
    python3 pi/live_track.py --learned results/yolo/onnx_224/flight08.onnx   # + YOLO (experimental)

Camera settings are locked from <recordings>/camera.json, written by
`record.py check` - so live tracking sees the same colours as the clips the
detector was tuned on. Prints a status line twice a second and logs every
frame to CSV (position, velocity, roll, which cue, and timings).

For the controller: import LiveTracker and pass a function that is called
with every frame's TrackState (see docs/TRACKER.md):

    from live_track import LiveTracker, CameraSource
    LiveTracker(cfg).run(CameraSource(...), on_state=my_controller_step)
"""

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from vision.detector import Detector, load_config  # noqa: E402
from vision.tracker import SEARCHING, Tracker  # noqa: E402

LOG_COLS = ["frame", "t_ms", "status", "cue", "x", "y", "vx", "vy", "width", "roll", "roll_rate",
            "pos_std", "misses", "track_ms", "latency_ms"]


def boottime_ns():
    """The clock the camera stamps frames with (CLOCK_BOOTTIME on Linux)."""
    try:
        return time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    except AttributeError:          # not Linux (testing with --video)
        return time.monotonic_ns()


class PatchSaver:
    """Full-size picture patches around the plane, for measuring far planes later.

    The flight video (--save-video) is half size, which loses a far plane's
    few-pixel wings. This saves, for every frame where the tracker knows where
    the plane is (tracking or coasting), a full-size square around it as
    <folder>/<frame>_<x0>_<y0>.jpg (x0, y0 = the patch's top-left corner in the
    camera picture). Side: 3x the plane's width, 256-512 px. JPEG encoding and
    writing happen in a background thread; if it falls behind, patches are
    dropped - the flight loop never waits.
    """

    def __init__(self, folder, quality=92, queue_size=8):
        import queue
        import threading
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.quality, self.saved, self.dropped = quality, 0, 0
        self.q = queue.Queue(maxsize=queue_size)
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def add(self, n, frame, state):
        if state.status == SEARCHING or state.x is None:
            return
        side = int(min(512, max(256, 3 * (state.width or 0))))
        H, W = frame.shape[:2]
        x0 = int(min(max(0, state.x - side / 2), max(0, W - side)))
        y0 = int(min(max(0, state.y - side / 2), max(0, H - side)))
        try:
            self.q.put_nowait((n, x0, y0, frame[y0:y0 + side, x0:x0 + side].copy()))
        except Exception:           # queue full: drop rather than slow the flight loop
            self.dropped += 1

    def _work(self):
        import cv2
        while True:
            item = self.q.get()
            if item is None:
                return
            n, x0, y0, patch = item
            ok, buf = cv2.imencode(".jpg", patch, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                (self.folder / f"{n:06d}_{x0}_{y0}.jpg").write_bytes(buf.tobytes())
                self.saved += 1

    def close(self):
        self.q.put(None)
        self.thread.join(timeout=5)
        return self.saved, self.dropped


class FrameSaver(PatchSaver):
    """Whole full-size camera pictures, every `every`-th frame, as
    <folder>/<frame>.jpg - including before the tracker first finds the plane
    and after it loses it, which the patches miss. A full-size JPEG takes
    ~16-17 ms of CPU on the Pi 5, so every frame would cost half a core; every
    3rd (10 a second) is the default. Same background thread and dropping as
    PatchSaver: the flight loop never waits. The frame is not copied (each
    camera/video frame is a new array that nothing draws on)."""

    def __init__(self, folder, every=3, quality=85, queue_size=4):
        super().__init__(folder, quality, queue_size)
        self.every = max(1, int(every))

    def add(self, n, frame, state=None):
        if n % self.every:
            return
        try:
            self.q.put_nowait((n, None, None, frame))
        except Exception:           # queue full: drop rather than slow the flight loop
            self.dropped += 1

    def _work(self):
        import cv2
        while True:
            item = self.q.get()
            if item is None:
                return
            n, _, _, frame = item
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                (self.folder / f"{n:06d}.jpg").write_bytes(buf.tobytes())
                self.saved += 1


# ---- frame sources: each yields (frame, t_seconds, capture_time_ns or None) ----

class CameraSource:
    """Pi camera via Picamera2, with exposure / white balance / focus locked.

    record: also save the camera's frames to this .mp4 (H.264) while tracking,
    at half size (record_scale) from the camera's own second stream. The Pi 5
    encodes in software: at full size the encoder slowed the tracker from ~19
    to ~30 ms per frame and frames were missed; at half size it costs nothing
    measurable (README "Recording the flight")."""

    def __init__(self, size=(2304, 1296), fps=30, settings=None, record=None, record_scale=0.5,
                 bitrate=7_000_000):
        from picamera2 import Picamera2       # only on the Pi
        from libcamera import controls
        self.cam = Picamera2()
        self.record, self.fps, self.bitrate = record, fps, bitrate
        self.record_size = (int(size[0] * record_scale) // 2 * 2, int(size[1] * record_scale) // 2 * 2)
        ctrl = {"FrameRate": fps}
        if settings:
            ctrl.update({
                "AeEnable": False, "AwbEnable": False,
                "ExposureTime": int(settings["shutter_us"]),
                "AnalogueGain": float(settings["gain"]),
                "ColourGains": tuple(float(g) for g in settings["awb_gains"]),
                "AfMode": controls.AfModeEnum.Manual,
                "LensPosition": float(settings["lens_position"]),
            })
        cfg = self.cam.create_video_configuration(
            main={"size": size, "format": "RGB888"},    # RGB888 arrays are BGR order, as OpenCV wants
            lores={"size": self.record_size} if record else None,
            encode="lores" if record else "main",
            controls=ctrl, buffer_count=4)
        self.cam.configure(cfg)

    def set_gain(self, gain):
        """Change the locked analogue gain while running (fly.py --auto-gain); it takes a few frames."""
        self.cam.set_controls({"AnalogueGain": float(gain)})

    def __iter__(self):
        if self.record:
            from picamera2.encoders import LibavH264Encoder
            from picamera2.outputs import PyavOutput
            enc = LibavH264Encoder(bitrate=self.bitrate, framerate=self.fps)
            enc.preset = "ultrafast"                    # least CPU taken from the tracker
            self.cam.start_recording(enc, PyavOutput(str(self.record)))
        else:
            self.cam.start()
        try:
            while True:
                req = self.cam.capture_request()
                try:
                    frame = req.make_array("main")
                    ts = req.get_metadata()["SensorTimestamp"]      # ns, start of exposure
                finally:
                    req.release()
                yield frame, ts / 1e9, ts
        finally:
            if self.record:
                self.cam.stop_recording()
            else:
                self.cam.stop()
            self.cam.close()


class VideoSource:
    """A recorded clip, fed through the same loop (for testing on the laptop).

    pace: hand frames out at their real times (30 fps), as the camera would, and
    stamp each with the time it was handed out, so latency (and a background
    YOLO's lateness) is measured as in flight. Off: as fast as possible.
    size: (w, h) to scale frames to when the clip is a different size (a
    half-size fly.py --save-video recording replayed at the camera's size)."""

    def __init__(self, path, pace=False, size=None):
        self.pace, self.size = pace, size
        import cv2
        sys.path.insert(0, str(REPO / "tools"))
        from labels import load_timestamps
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open video: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        pts = Path(path).with_name(f"{Path(path).stem}_pts.txt")
        self.times = load_timestamps(pts) if pts.exists() else None

    def __iter__(self):
        f, start, t_first = 0, time.perf_counter(), None
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    return
                if self.size and (frame.shape[1], frame.shape[0]) != tuple(self.size):
                    frame = self.cv2.resize(frame, tuple(self.size), interpolation=self.cv2.INTER_LINEAR)
                t_ms = self.times[f] if self.times and f < len(self.times) else f * 1000 / self.fps
                stamp = None
                if self.pace:
                    t_first = t_ms if t_first is None else t_first
                    wait = start + (t_ms - t_first) / 1000 - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                    stamp = boottime_ns()
                yield frame, t_ms / 1000, stamp
                f += 1
        finally:
            self.cap.release()      # stopping early (--seconds) left FFmpeg's threads running


# ---- optional YOLO (README "Learned detector"): off unless --learned is given ----

def add_learned_args(p):
    p.add_argument("--learned", metavar="WEIGHTS",
                   help="also use the YOLO plane detector (.onnx runs on the CPU via OpenCV)")
    p.add_argument("--learned-imgsz", type=int, default=224,
                   help="YOLO input size; must match the size the .onnx was exported at")
    p.add_argument("--learned-inline", action="store_true",
                   help="run YOLO inside the tracker step instead of in a background thread")
    p.add_argument("--verify", metavar="WEIGHTS",
                   help="plane checker (vision/verifier.py): each colour wing pair must look like the "
                        "plane to it (.hef on the Hailo, ~1 ms; .onnx on the CPU). Off by default")
    p.add_argument("--verify-threshold", type=float, default=None,
                   help="checker score a pair needs (default: the colour file's, else 0.5)")
    p.add_argument("--static-mask", type=float, default=0.0, metavar="S",
                   help="ignore colour pairs in spots where one has stayed S seconds (posters, lettering). "
                        "0 = off")
    p.add_argument("--no-static-guard", action="store_true",
                   help="with --static-mask: don't learn scenery while waiting (full-size sweep) and let the "
                        "tracker jump onto it while following (tracker.static_guard; on by default)")
    p.add_argument("--no-hover", action="store_true",
                   help="planes never hover: don't drop a track whose measured positions stay put (a rope, a "
                        "sign; tracker.hover, on by default)")
    p.add_argument("--hover-s", type=float, default=0.0, metavar="S",
                   help="seconds a track may stay put (with its width steady) before it is dropped as not the "
                        "plane (tracker.hover_s, default 0.6; with no width measured: hover_long_s, 1.0)")
    p.add_argument("--search-scale", type=float, default=0.0,
                   help="look for the plane in a picture shrunk by this much while waiting (e.g. 0.25; "
                        "faster). 0 = off")
    p.add_argument("--motion-leash", type=int, default=0, metavar="N",
                   help="motion may hold the track for at most N frames after colour last saw the plane "
                        "(e.g. 8): stops it wandering onto the floor, walls and people. 0 = no limit")
    p.add_argument("--colour-rescue", action="store_true",
                   help="when only motion or nothing holds the track, look wider for a colour pair the "
                        "plane checker accepts and jump to it (needs --verify): follows sharp turns")
    p.add_argument("--full-size-below", type=float, default=0.0, metavar="PX",
                   help="while following a plane narrower than PX (e.g. 60), look at its window at full "
                        "size: finds far planes more often, ~0.1-0.3 ms. 0 = off")
    p.add_argument("--bank-pairs", action="store_true",
                   help="keep the wing pair in a bank: when no ordinary pair fits, accept a banked one "
                        "(wingtips far apart, past 75 deg or vertical) near the prediction, about the expected "
                        "width, close to the predicted roll (and checker-approved with --verify). Gives roll in "
                        "turns. Off by default")
    p.add_argument("--bank-rescue", action="store_true",
                   help="with --bank-pairs and --colour-rescue: the rescue also takes banked pairs")
    p.add_argument("--width-hold", action="store_true",
                   help="while width isn't measured (motion, coasting, banked pairs), hold it instead of "
                        "letting it run on at its last rate (range-from-width jumped after gaps). Off by default")
    p.add_argument("--relax-tracking", action="store_true",
                   help="inside the window around the plane (and the rescue square) use the colour file's "
                        "tracker.track_colours (e.g. darker cyan) instead of its strict colours; the whole-picture "
                        "search stays strict. Off by default")
    p.add_argument("--motion-colour", type=int, default=0, metavar="N",
                   help="only use a motion blob if its box holds at least N pixels of the plane's colours "
                        "(0 = off, default)")
    p.add_argument("--verify-motion", action="store_true",
                   help="with --verify: only use a motion blob if the plane checker says it looks like the plane. "
                        "Off by default")
    p.add_argument("--silhouette", action="store_true",
                   help="fly.py: over the target balloon, follow the plane as a dark shape on it (the balloon is "
                        "found around the target at the release and its empty picture learned; vision/backdrop.py). "
                        "Off by default")


def apply_learned_args(cfg, a):
    """Turn the --learned options into tracker settings (cfg is changed in place)."""
    if a.learned:
        cfg.setdefault("tracker", {}).update(
            learned_weights=str(a.learned), learned_imgsz=a.learned_imgsz,
            learned_async=not a.learned_inline)
    tr = cfg.setdefault("tracker", {})
    if getattr(a, "verify", None):
        tr["verify_weights"] = str(a.verify)
    if getattr(a, "verify_threshold", None) is not None:
        tr["verify_threshold"] = a.verify_threshold
    if getattr(a, "static_mask", 0):
        tr["static_mask_s"] = a.static_mask
    if getattr(a, "no_static_guard", False):
        tr["static_guard"] = False
    if getattr(a, "no_hover", False):
        tr["hover"] = False
    if getattr(a, "hover_s", 0):
        tr["hover_s"] = a.hover_s
    if getattr(a, "search_scale", 0):
        tr["search_scale"] = a.search_scale
    if getattr(a, "motion_leash", 0):
        tr["motion_leash"] = a.motion_leash
    if getattr(a, "colour_rescue", False):
        tr["colour_rescue"] = True
    if getattr(a, "full_size_below", 0):
        tr["full_size_below"] = a.full_size_below
    if getattr(a, "bank_pairs", False):
        tr["bank_pairs"] = True
    if getattr(a, "bank_rescue", False):
        tr["bank_rescue"] = True
    if getattr(a, "width_hold", False):
        tr["width_hold"] = True
    if getattr(a, "relax_tracking", False):
        tr["relax_tracking"] = True
    if getattr(a, "verify_motion", False):
        tr["verify_motion"] = True
    if getattr(a, "motion_colour", 0):
        tr["motion_colour_px"] = a.motion_colour
    if getattr(a, "silhouette", False):
        tr["silhouette"] = True
    if tr.get("relax_tracking") and not tr.get("track_colours"):
        print("WARNING: --relax-tracking does nothing: this colour file has no tracker.track_colours", flush=True)
    if tr.get("verify_motion") and not tr.get("verify_weights"):
        print("WARNING: --verify-motion does nothing without --verify (the plane checker)", flush=True)
    return cfg


# ---- the live loop ----

class LiveTracker:
    def __init__(self, cfg):
        self.tracker = Tracker(Detector(cfg), cfg)

    def run(self, source, on_state=None, seconds=None, log_path=None, quiet=False):
        """Track every frame from source. on_state(state, info) is called per frame.

        info: {"frame", "t" (s, camera clock), "track_ms", "latency_ms" (capture
        to result, camera only), "image" (the frame), "capture_ns" (camera
        clock, or None)}. Returns a summary dict.
        """
        log = None
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            fh = open(log_path, "w", newline="")
            log = csv.writer(fh)
            log.writerow(LOG_COLS)

        track_ms, latency_ms, gaps = [], [], []
        start = time.perf_counter()
        last_print, t0, t_prev, n = start, None, None, 0
        try:
            for frame, t, cap_ns in source:
                if t0 is None:
                    t0 = t
                if t_prev is not None:
                    gaps.append(t - t_prev)
                t_prev = t

                a = time.perf_counter()
                s = self.tracker.step(frame, t)
                dt_ms = (time.perf_counter() - a) * 1000
                lat = (boottime_ns() - cap_ns) / 1e6 if cap_ns else None
                track_ms.append(dt_ms)
                if lat is not None:
                    latency_ms.append(lat)

                info = {"frame": n, "t": t, "track_ms": dt_ms, "latency_ms": lat, "image": frame,
                        "capture_ns": cap_ns}
                if on_state:
                    on_state(s, info)
                if log:
                    vals = [s.x, s.y, s.vx, s.vy, s.width, s.roll, s.roll_rate, s.pos_std]
                    log.writerow([n, round((t - t0) * 1000, 2), s.status, s.cue or ""]
                                 + ["" if v is None else round(v, 2) for v in vals]
                                 + [s.misses, round(dt_ms, 2), "" if lat is None else round(lat, 2)])

                now = time.perf_counter()
                if not quiet and now - last_print >= 0.5:
                    recent = track_ms[-15:]
                    where = (f"x {s.x:6.0f} y {s.y:6.0f} roll {'-' if s.roll is None else f'{s.roll:+4.0f}'}"
                             if s.status != SEARCHING else "")
                    lat_s = f"  latency {statistics.fmean(latency_ms[-15:]):5.1f} ms" if latency_ms else ""
                    print(f"{n / (now - start):5.1f} fps  track {statistics.fmean(recent):5.1f} ms{lat_s}"
                          f"  {s.status:<9} {s.cue or '':<6} {where}", flush=True)
                    last_print = now
                n += 1
                if seconds and now - start >= seconds:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            if log:
                fh.close()
            if self.tracker.async_learned is not None:
                self.tracker.async_learned.close()
            if getattr(self.tracker, "verifier", None) is not None:
                self.tracker.verifier.close()       # release the Hailo before Python exits
                self.tracker.verifier = None

        elapsed = time.perf_counter() - start
        period = statistics.median(gaps) if gaps else 0
        pct = lambda xs, q: sorted(xs)[int(q * (len(xs) - 1))] if xs else None
        return {
            "frames": n, "seconds": elapsed, "fps": n / elapsed if elapsed else 0,
            "track_ms_mean": statistics.fmean(track_ms) if track_ms else None,
            "track_ms_p95": pct(track_ms, 0.95),
            "latency_ms_mean": statistics.fmean(latency_ms) if latency_ms else None,
            "latency_ms_p95": pct(latency_ms, 0.95),
            "dropped": sum(max(0, round(g / period) - 1) for g in gaps) if period else 0,
            "learned_calls": self.tracker.learned_calls,
            "learned_late_frames": ([a / period for a in self.tracker.learned_ages]
                                    if period else []),
        }


def cpu_temp():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


def main():
    p = argparse.ArgumentParser(description="Track the plane live from the Pi camera.")
    p.add_argument("--seconds", type=float, help="stop after this long (default: until Ctrl+C)")
    p.add_argument("--log", help="CSV log of every frame (default: <recordings>/live_<time>.csv)")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--size", default="2304x1296")
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--recordings", default=str(Path.home() / "recordings"),
                   help="folder with camera.json from 'record.py check'")
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    p.add_argument("--video", help="use a recorded clip instead of the camera")
    p.add_argument("--pace", action="store_true", help="--video: play at the clip's real speed")
    add_learned_args(p)
    a = p.parse_args()

    cfg = apply_learned_args(load_config(a.config), a)
    if a.video:
        source = VideoSource(a.video, pace=a.pace)
    else:
        cam_json = Path(a.recordings) / "camera.json"
        settings = json.loads(cam_json.read_text()) if cam_json.exists() else None
        if settings is None:
            print(f"No {cam_json} - camera on auto exposure. Run 'record.py check' first "
                  "so colours match the tuned settings.")
        w, h = (int(v) for v in a.size.lower().split("x"))
        source = CameraSource((w, h), a.fps, settings)

    log = None if a.no_log else (a.log or str(Path(a.recordings) / time.strftime("live_%H%M%S.csv")))
    print(f"Tracking ({cfg['plane_mode']} mode, motion at {Detector(cfg).motion_scale():g} scale). "
          f"Ctrl+C to stop.{'  Log: ' + log if log else ''}")
    summary = LiveTracker(cfg).run(source, seconds=a.seconds, log_path=log)

    s = summary
    lat = (f", latency mean {s['latency_ms_mean']:.1f} ms (95%: {s['latency_ms_p95']:.1f})"
           if s["latency_ms_mean"] is not None else "")
    print(f"\n{s['frames']} frames in {s['seconds']:.1f} s = {s['fps']:.1f} fps; tracker "
          f"{s['track_ms_mean']:.1f} ms/frame (95%: {s['track_ms_p95']:.1f}){lat}; "
          f"~{s['dropped']} frames dropped; CPU {cpu_temp() or '?'} C")
    if a.learned:
        late = s["learned_late_frames"]
        print(f"YOLO: {s['learned_calls']} calls" + (
            f", {len(late)} answers used, late by {statistics.fmean(late):.1f} frames "
            f"(max {max(late):.1f})" if late else ""))


if __name__ == "__main__":
    main()
