"""How fast does the detector run? Meant for the Pi, works anywhere.

    python3 pi/benchmark.py                      # live camera (on the Pi)
    python3 pi/benchmark.py --video clip.mp4     # recorded frames (any machine)

Reports, for each camera size:
  1. camera: how many frames per second the camera actually delivers
  2. detect: time per frame for each processing scale, marking mode (single /
     wings), motion on/off, and whole frame vs a tracker-sized search window
  3. live loop: capture + detect together with your current settings

At 30 fps the whole loop has 33 ms per frame, and the tracker and controller
need some of that too.
"""

import argparse
import copy
import statistics
import sys
import time
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from vision.detector import Detector, load_config  # noqa: E402

WINDOW = 400    # search window size (full-size px) used for the "window" rows


def parse_size(s):
    w, h = s.lower().split("x")
    return int(w), int(h)


def cpu_temp():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


# ---- frame sources ----

class CameraSource:
    def __init__(self):
        from picamera2 import Picamera2   # only on the Pi
        self.cam = Picamera2()

    def start(self, size, fps):
        self.cam.stop()
        cfg = self.cam.create_video_configuration(
            main={"size": size, "format": "RGB888"},   # RGB888 arrays are BGR order, as OpenCV wants
            controls={"FrameRate": fps}, buffer_count=6)
        self.cam.configure(cfg)
        self.cam.start()
        time.sleep(1.0)     # let exposure settle

    def grab(self):
        return self.cam.capture_array("main")

    def close(self):
        self.cam.stop()
        self.cam.close()


class VideoSource:
    """Stands in for the camera: frames from a file, resized to the asked size."""

    def __init__(self, path, n=90):
        cap = cv2.VideoCapture(str(path))
        self.raw = []
        while len(self.raw) < n:
            ok, f = cap.read()
            if not ok:
                break
            self.raw.append(f)
        if not self.raw:
            raise SystemExit(f"No frames in {path}")
        self.frames, self.i = [], 0

    def start(self, size, fps):
        self.frames = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in self.raw]
        self.i = 0

    def grab(self):
        f = self.frames[self.i % len(self.frames)]
        self.i += 1
        return f

    def close(self):
        pass


# ---- measurements ----

def camera_fps(src, seconds):
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        src.grab()
        n += 1
    return n / (time.perf_counter() - t0)


def time_detect(cfg, frames, window):
    """ms per frame for one detector setup, over the given frames."""
    det = Detector(cfg)
    for f in frames[:5]:
        det.learn_background(f)
    roi = None
    if window:
        h, w = frames[0].shape[:2]
        roi = (w / 2 - WINDOW / 2, h / 2 - WINDOW / 2, w / 2 + WINDOW / 2, h / 2 + WINDOW / 2)
    times = []
    for f in frames:
        t0 = time.perf_counter()
        det.detect(f, roi=roi, find_target=False)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return statistics.fmean(times), times[int(0.95 * (len(times) - 1))]


def live_loop(src, cfg, seconds):
    det = Detector(cfg)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        det.detect(src.grab(), find_target=False)
        n += 1
    return n / (time.perf_counter() - t0)


def main():
    p = argparse.ArgumentParser(description="Measure detector speed.")
    p.add_argument("--video", help="use frames from this video instead of the camera")
    p.add_argument("--sizes", default="2304x1296,1280x720", help="camera sizes, comma separated")
    p.add_argument("--scales", default="1,0.5,0.25", help="process_scale values to try")
    p.add_argument("--fps", type=float, default=30, help="frame rate to ask the camera for")
    p.add_argument("--frames", type=int, default=40, help="frames timed per setup")
    p.add_argument("--seconds", type=float, default=3, help="duration of the live measurements")
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    a = p.parse_args()

    base = load_config(a.config)
    src = VideoSource(a.video) if a.video else CameraSource()
    scales = [float(s) for s in a.scales.split(",")]
    print(f"Source: {'video ' + a.video if a.video else 'camera'}   "
          f"CPU temp at start: {cpu_temp() or '?'} C")
    budget = 1000 / a.fps

    try:
        for size in map(parse_size, a.sizes.split(",")):
            src.start(size, a.fps)
            print(f"\n=== {size[0]}x{size[1]} ===")
            if not a.video:
                print(f"camera delivers {camera_fps(src, a.seconds):.1f} fps (asked for {a.fps:g})")
            frames = [src.grab().copy() for _ in range(a.frames)]

            print(f"{'scale':>5}  {'marking':<7} {'motion':<6} {'area':<6} "
                  f"{'mean ms':>8} {'95% ms':>7} {'max fps':>8}")
            for scale in scales:
                for mode in ("single", "wings"):
                    for motion in (True, False):
                        for window in (False, True):
                            cfg = copy.deepcopy(base)
                            cfg.update(process_scale=scale, plane_mode=mode)
                            cfg["motion"]["enabled"] = motion
                            mean, p95 = time_detect(cfg, frames, window)
                            flag = "" if mean < budget else "  too slow for 30 fps"
                            print(f"{scale:>5g}  {mode:<7} {'on' if motion else 'off':<6} "
                                  f"{'window' if window else 'full':<6} {mean:>8.1f} {p95:>7.1f} "
                                  f"{1000 / mean:>8.0f}{flag}")

            fps = live_loop(src, base, a.seconds)
            print(f"live loop with your settings (scale {base['process_scale']}, "
                  f"{base['plane_mode']}, motion {'on' if base['motion']['enabled'] else 'off'}, "
                  f"full frame): {fps:.1f} fps")
    finally:
        src.close()
    print(f"\nCPU temp at end: {cpu_temp() or '?'} C  (the Pi 5 slows itself down above ~85 C)")
    print("'window' rows are what matters once the tracker is running: it only searches "
          f"a ~{WINDOW} px box around where it expects the plane.")


if __name__ == "__main__":
    main()
