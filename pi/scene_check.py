"""Quick pre-flight check: does anything in the empty scene look like the plane?

    python3 pi/scene_check.py --config config/detector_pinkblue_evening.json            # camera, plane OUT of view
    python3 pi/scene_check.py --config $CFG --target-px $TGT                            # also flag spots near the target
    python3 pi/scene_check.py --config $CFG --frames data/venue_22nov/flights/fly_173219_frames --first 0-15

With the camera's locked settings (<recordings>/camera.json), looks at the empty
scene for --seconds, sweeps a few frames at full size in the tracker's 400 px
windows with the colours it uses around the plane (vision/scenery.py) and
prints every spot where a pink-cyan "wing pair" shows up in 2 or more frames,
with the plane checker's score. It writes <recordings>/scenery.json, which
fly.py loads (same --config, same camera lock, --static-mask 1): the tracker
then can't jump onto those spots, from the first frame (22 Nov 2026: the red
barrier rope by the glass door, next to the target).

pi/pick_config.py does the same at the end; run this one between flights, or
after re-locking the camera, when the colour file stays the same. Only one
program can use the camera: close pi_view / fly.py first. Changes no camera
settings.
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pi"))

import cv2  # noqa: E402

from vision import scenery  # noqa: E402
from vision.detector import load_config  # noqa: E402

CHECKER = "results/verifier/models/plane_checker_v7"


def default_checker():
    import importlib.util
    exts = (".hef", ".onnx") if importlib.util.find_spec("hailo_platform") else (".onnx",)
    for ext in exts:
        if (REPO / (CHECKER + ext)).exists():
            return str(REPO / (CHECKER + ext))
    return None


def camera_frames(settings, seconds, n):
    from live_track import CameraSource
    cam = CameraSource((2304, 1296), 30, settings)
    it = iter(cam)
    frames, t0, k = [], time.perf_counter(), 0
    for frame, _, _ in it:
        k += 1
        if k > 10 and k % max(int(30 * seconds / n), 1) == 0:     # skip the first frames (settling)
            frames.append(frame.copy())
        if len(frames) >= n or time.perf_counter() - t0 > seconds + 3:
            break
    it.close()
    return frames


def folder_frames(folder, first, n):
    files = sorted(Path(folder).glob("*.jpg"))
    if first:
        a, b = (int(x) for x in first.split("-"))
        files = [f for f in files if a <= int(f.stem) <= b]
    step = max(len(files) // n, 1)
    return [cv2.imread(str(f)) for f in files[::step][:n]]


def main():
    p = argparse.ArgumentParser(description="Does anything in the empty scene look like the plane?")
    p.add_argument("--config", required=True, help="the colour file fly.py will use (--config)")
    p.add_argument("--relax-tracking", action="store_true", help="only if fly.py will use --relax-tracking")
    p.add_argument("--target-px", help="x,y: flag spots near the target ('saved' = pi_view.py's click)")
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--n", type=int, default=6, help="frames to sweep (2+)")
    p.add_argument("--checker", help="plane checker (.hef/.onnx); default v7, 'none' = without")
    p.add_argument("--recordings", default=str(Path.home() / "recordings"))
    p.add_argument("--frames", help="a folder of full-size NNNNNN.jpg pictures instead of the camera (test)")
    p.add_argument("--first", help="--frames: only frames a-b (the empty scene before the launch)")
    p.add_argument("--no-save", action="store_true", help="don't write <recordings>/scenery.json")
    a = p.parse_args()
    import target as saved_target
    a.target_px = saved_target.resolve(a.target_px, a.recordings)

    cam_json = Path(a.recordings) / "camera.json"
    settings = json.loads(cam_json.read_text()) if cam_json.exists() else None
    if a.frames:
        frames = folder_frames(a.frames, a.first, a.n)
        note = Path(a.frames.rstrip("/").removesuffix("_frames") + ".json")
        if note.exists():
            settings = json.loads(note.read_text())
    else:
        if settings is None:
            print(f"Note: no {cam_json}: camera on auto exposure (run record.py check first).")
        print(f"Keep the plane OUT of view: looking at the empty scene for {a.seconds:.0f} s ...", flush=True)
        frames = camera_frames(settings, a.seconds, a.n)
    if len(frames) < 2:
        sys.exit("Not enough frames.")
    checker = None
    ck = a.checker or default_checker()
    if ck and ck != "none" and Path(ck).exists():
        from vision.verifier import PlaneVerifier
        checker = PlaneVerifier(ck)
    cells, pairs = scenery.scan(frames, load_config(a.config), a.relax_tracking, checker)
    if checker is not None and hasattr(checker, "close"):
        checker.close()
    tgt = tuple(float(v) for v in a.target_px.split(",")) if a.target_px else None
    if settings:
        print(f"Camera lock: colour gains {settings.get('awb_gains')}, gain {settings.get('gain')}, "
              f"shutter {settings.get('shutter_us')} us")
    for line in scenery.report(cells, pairs, tgt):
        print(line)
    if not a.no_save and not a.frames:
        path = scenery.save(a.recordings, cells, pairs, settings, a.config, a.relax_tracking, len(frames))
        print(f"Written to {path}: fly.py --config {Path(a.config).name}"
              + (" --relax-tracking" if a.relax_tracking else "") + " --static-mask 1 will load it.")


if __name__ == "__main__":
    main()
