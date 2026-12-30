"""Which colour settings to fly with, from the live camera (or a recorded clip).

    python3 pi/pick_config.py                    # camera; keep the plane OUT of view for the first 3 s
    python3 pi/pick_config.py --with-plane       # then hold the plane in view (flat, seen from behind) for 4 s
    python3 pi/pick_config.py --with-plane --wings pinkgreen    # the older pink-green plane's files
    python3 pi/pick_config.py --video data/fly_171316.mp4 --empty 0-170 --plane 183-249

1. Light: the picture's median brightness and the locked camera settings
   (~/recordings/camera.json: gain, colour gains) say which lighting the
   settings were tuned for - daylight, low light or artificial light
   (TUNING_LOG 3.11).
2. False planes: each candidate colour file is run on the frames with no plane
   in view. Every frame with a wing pair there is a false "plane" (the poster,
   lettering, glass, people). The plane checker (--checker, the Hailo .hef by
   default) is applied too, as it would be in flight.
3. With --with-plane (or --plane frames): how often each file finds the plane.

It then recommends the file with no false planes that finds the plane best,
preferring the one tuned for the measured light, and prints the fly.py options.
Run it at the venue after `record.py check`, with the camera where it will be.
Changes no settings.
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

from vision.detector import Detector, load_config  # noqa: E402

from light_check import (CONFIGS, DARK_BELOW, FADE_DARKER, PINKCYAN, PINKCYAN_PREFER, PINKCYAN_TUNED_FOR,  # noqa: E402,F401
                         TUNED_FOR, lighting)              # (lighting: TUNING_LOG 3.11)

CHECKER = "results/verifier/models/plane_checker_v7.hef"     # from the repo folder (v7: 20 Nov)
# No --relax-tracking since 22 Nov 2026: its looser colours made the red barrier rope + teal glass a
# wing pair next to the target (fly_170303, fly_170643); without it the tracker stayed off the rope.
FLY_OPTIONS = ("--search-scale 0.25 --motion-leash 60 --verify-motion --colour-rescue "
               "--bank-pairs --width-hold --full-size-below 120")
SCENERY_FRAMES = 6          # empty-scene frames swept at full size for vision/scenery.py


def candidates(wings, extra=()):
    """{name: colour file} to compare: the pink-cyan plane's (default) or the pink-green plane's."""
    names = dict(PINKCYAN if wings == "pinkcyan" else CONFIGS)
    for c in extra or []:
        names[Path(c).stem.replace("detector_", "", 1)] = c
    return names


def rank_key(kind, wings):
    """Sort key for (name, path, false, found): no false planes first, then most plane frames found,
    then the file preferred for the measured light."""
    prefer = PINKCYAN_PREFER.get(kind) if wings == "pinkcyan" else kind

    def key(r):
        name, _, false, found = r
        return (false > 0, -(found or 0), name != prefer)
    return key


def tuned_for(name):
    return PINKCYAN_TUNED_FOR.get(name) or TUNED_FOR.get(name)


def grab(source, seconds, every=3):
    frames, t0 = [], time.perf_counter()
    for i, (frame, _, _) in enumerate(source):
        if i % every == 0:
            frames.append(frame.copy())
        if time.perf_counter() - t0 >= seconds:
            break
    return frames


def video_frames(path, ranges, every=3):
    want = set()
    for r in ranges.split(","):
        a, b = (int(x) for x in r.split("-"))
        want |= set(range(a, b + 1, every))
    cap, out, f = cv2.VideoCapture(str(path)), [], 0
    while True:
        ok, img = cap.read()
        if not ok or f > max(want):
            break
        if f in want:
            out.append(img if img.shape[1] == 2304 else cv2.resize(img, (2304, 1296)))
        f += 1
    return out


def score(cfg_path, empty, plane, checker):
    cfg = load_config(cfg_path)
    det = Detector(cfg)
    thr = cfg.get("tracker", {}).get("verify_threshold", 0.5)

    def pairs(img):
        ps = det.detect(img, find_target=False, learn=False).plane_colour[:3]
        if checker is not None:
            ps = [p for p in ps if checker.prob(img, p.cx, p.cy, p.w) >= thr]
        return ps
    false = sum(1 for f in empty if pairs(f))
    found = sum(1 for f in plane if pairs(f)) if plane else None
    return false, found


def main():
    p = argparse.ArgumentParser(description="Pick the colour settings for the current light.")
    p.add_argument("--video", help="a recorded clip instead of the camera")
    p.add_argument("--empty", default="0-90", help="--video: frames with no plane in view, e.g. 0-90,200-260")
    p.add_argument("--plane", help="--video: frames with the plane in view")
    p.add_argument("--with-plane", action="store_true", help="camera: also check with the plane held in view")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--checker", default=str(CHECKER), help="plane checker (.hef/.onnx/.pt); 'none' = without")
    p.add_argument("--recordings", default=str(Path.home() / "recordings"))
    p.add_argument("--configs", nargs="*", help="extra colour files to compare")
    p.add_argument("--wings", choices=("pinkcyan", "pinkgreen"), default="pinkcyan",
                   help="which plane's colour files to compare: pinkcyan (detector_pinkblue*, default) or "
                        "pinkgreen (daylight/daylight2/lowlight/artificial)")
    p.add_argument("--relax-tracking", action="store_true",
                   help="scenery check with the relaxed tracking colours (only if fly.py will use --relax-tracking)")
    p.add_argument("--target-px", help="x,y: flag scenery spots near the target")
    p.add_argument("--no-scenery", action="store_true",
                   help="skip the full-size scenery check (and don't write <recordings>/scenery.json)")
    a = p.parse_args()

    cam_json = Path(a.recordings) / "camera.json"
    settings = json.loads(cam_json.read_text()) if cam_json.exists() else None
    if a.video:
        vjson = Path(a.video).with_suffix(".json")
        if vjson.exists():
            j = json.loads(vjson.read_text())
            settings = j.get("settings", j)
        empty = video_frames(a.video, a.empty)
        plane = video_frames(a.video, a.plane) if a.plane else []
    else:
        from live_track import CameraSource
        cam = CameraSource((2304, 1296), 30, settings)
        it = iter(cam)
        print(f"Keep the plane OUT of view: looking at the empty scene for {a.seconds:.0f} s ...", flush=True)
        empty = grab(it, a.seconds)
        plane = []
        if a.with_plane:
            print("Now hold the plane IN view, flat, seen from behind, and move it around (4 s) ...", flush=True)
            time.sleep(1.5)
            plane = grab(it, 4.0)
        it.close()

    kind, v, gain, blue = lighting(settings, empty)
    print(f"\nLight: {kind} (picture brightness {v:.0f}/255, camera gain {gain}, blue colour gain {blue})")
    lock_v = (settings or {}).get("brightness")
    if lock_v and v < lock_v * (1 - FADE_DARKER):
        print(f"  The picture is {100 * (1 - v / lock_v):.0f}% darker than when the camera was locked "
              f"(brightness {lock_v:.0f} -> {v:.0f}): the light is fading. Redo `record.py check`, then run this again.")
    if v > 190 or v < DARK_BELOW:
        print(f"  The picture is {'very bright' if v > 190 else 'dark'} for the locked camera settings: "
              "the light has changed since `record.py check`. Redo it, then run this again.")
    checker = None
    if a.checker != "none" and Path(a.checker).exists():
        from vision.verifier import PlaneVerifier
        checker = PlaneVerifier(a.checker)
    names = candidates(a.wings, a.configs)
    rows = []
    for name, path in names.items():
        full = REPO / path if not Path(path).is_absolute() else Path(path)
        if not full.exists():
            continue
        false, found = score(full, empty, plane, checker)
        rows.append((name, path, false, found))
        found_txt = f", plane found in {found}/{len(plane)} frames" if plane else ""
        print(f"  {name:<16} false planes in {false}/{len(empty)} empty frames{found_txt}")

    if not rows:
        sys.exit("None of the colour files exist here.")
    best = sorted(rows, key=rank_key(kind, a.wings))[0]
    print(f"\nUse: --config {best[1]}" + (f"  (tuned for {tuned_for(best[0])})" if tuned_for(best[0]) else ""))
    if not a.no_scenery and empty:
        # Full size, in the tracker's 400 px windows, with the colours it uses around the plane: finds
        # pairs the whole-picture check above can't (the rope by the glass door, 22 Nov 2026).
        from vision import scenery
        best_path = REPO / best[1] if not Path(best[1]).is_absolute() else Path(best[1])
        step = max(len(empty) // SCENERY_FRAMES, 1)
        sample = empty[::step][:SCENERY_FRAMES]
        print(f"\nChecking the empty scene at full size for spots that look like the plane ({len(sample)} frames) ...",
              flush=True)
        cells, pairs = scenery.scan(sample, load_config(best_path), a.relax_tracking, checker)
        tgt = tuple(float(v) for v in a.target_px.split(",")) if a.target_px else None
        for line in scenery.report(cells, pairs, tgt):
            print(line)
        if not a.video:
            path = scenery.save(a.recordings, cells, pairs, settings, best[1], a.relax_tracking, len(sample))
            print(f"  Written to {path} (fly.py loads it with --config {best[1]}"
                  + (" --relax-tracking" if a.relax_tracking else "") + " and --static-mask 1).")
    if checker is not None:
        checker.close() if hasattr(checker, "close") else None
    if best[2] > 0:
        print("  Every file still sees false planes here: aim the camera away from them "
              "(check with tools/pi_view.py --track), or redo record.py check.")
    if not plane:
        print("  (Only false planes were checked. Add --with-plane to also check the plane is found.)")
    if a.wings == "pinkgreen" and best[0] != kind:
        print(f"  Note: the light looks like {kind}, but {best[0]}'s file did better on this scene.")
    if best[0] == "pinkblue":
        print("  Note: detector_pinkblue.json is for bright daylight only; under the hall lamps the "
              "floor can merge with the cyan wing. Prefer the lamps or evening file if they find the plane too.")
    print("Plane checker on: add --verify " + (a.checker if checker else "<.hef>") + f" {FLY_OPTIONS}"
          " to the fly.py command (and --static-mask 1 with --launch throw-in).")


if __name__ == "__main__":
    main()
