"""Record test clips on the Pi with locked camera settings.

Runs on the Pi. Wraps rpicam-vid so every clip uses the same settings, gets
the next free name, and comes with its frame timestamps and a notes file.

    python3 pi/record.py check [--focus-m 5] [--max-shutter-us 4000]
        Lets auto-exposure settle for 3 s, prints what it chose, and saves
        locked settings (same brightness, shutter capped so the plane doesn't
        blur) to <dir>/camera.json. Run once per session, at the venue, with
        the camera where it will be during flights.

    python3 pi/record.py rec [-t 15] [--note "pink/lime wings, cloudy"] [--prefix flight]
        Records <dir>/flight01.mp4 (next free number) with the saved settings,
        plus flight01_pts.txt (frame times) and flight01.json (settings + note),
        then checks for dropped frames.

    python3 pi/record.py list
        Shows the clips recorded so far and their notes.

<dir> is ~/recordings unless you pass --dir. Copy clips to the laptop with:
    scp pi5:~/recordings/flight01* data/
"""

import argparse
import csv
import json
import re
import signal
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

DEFAULT_SETTINGS = {
    "width": 2304,
    "height": 1296,
    "framerate": 30,
    "shutter_us": 4000,         # short exposure = less motion blur
    "gain": 4.0,
    "awb_gains": [1.8, 1.6],    # red, blue
    "lens_position": 0.2,       # dioptres = 1 / focus distance in m (0.2 = 5 m)
    "bitrate": 20_000_000,      # high, so small far-away detail survives compression
}
MAX_GAIN = 16.0
LOG_FIELDS = ["file", "started", "seconds", "frames", "dropped", "note"]


# ---- pure helpers (tested on the laptop) ----

def next_name(folder, prefix):
    """Next unused <prefix>NN name in folder, e.g. flight03."""
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)\.mp4$")
    used = [int(m.group(1)) for p in Path(folder).glob(f"{prefix}*.mp4")
            if (m := pat.match(p.name))]
    return f"{prefix}{max(used, default=0) + 1:02d}"


def parse_metadata(text):
    """Per-frame metadata dicts from rpicam's --metadata JSON output.

    Handles both a JSON list and back-to-back JSON objects.
    """
    text = text.strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        pass
    dec, out, i = json.JSONDecoder(), [], 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return out
        try:
            obj, end = dec.raw_decode(text, i)
            out.append(obj)
            i = end
        except json.JSONDecodeError:
            i += 1


def suggest_settings(meta, base, max_shutter_us, focus_m):
    """Locked settings that keep auto-exposure's brightness but cap the shutter.

    Brightness ~ shutter x gain, so a shorter shutter is made up with gain.
    """
    s = dict(base)
    exp = float(meta["ExposureTime"])
    gain = float(meta.get("AnalogueGain", 1.0)) * float(meta.get("DigitalGain", 1.0))
    if exp > max_shutter_us:
        gain *= exp / max_shutter_us
        exp = max_shutter_us
    s["shutter_us"] = int(round(exp))
    s["gain"] = round(min(gain, MAX_GAIN), 2)
    if "ColourGains" in meta:
        s["awb_gains"] = [round(float(g), 3) for g in meta["ColourGains"]]
    s["lens_position"] = round(1.0 / focus_m, 3)
    return s


def build_command(s, out_mp4, seconds):
    # No --save-pts: the Pi 5's (software) libav encoder refuses it for .mp4.
    # The mp4 stores every frame's time anyway; pts_from_mp4 reads them back.
    return [
        "rpicam-vid", "-n", "-t", str(int(seconds * 1000)),
        "--width", str(s["width"]), "--height", str(s["height"]),
        "--framerate", str(s["framerate"]),
        "--shutter", str(s["shutter_us"]), "--gain", str(s["gain"]),
        "--awbgains", f"{s['awb_gains'][0]},{s['awb_gains'][1]}",
        "--autofocus-mode", "manual", "--lens-position", str(s["lens_position"]),
        "--codec", "libav", "-b", str(s["bitrate"]),
        "-o", str(out_mp4),
    ]


def pts_text(times_ms):
    """Frame times in the rpicam --save-pts file format."""
    return "# timecode format v2\n" + "".join(f"{t:.3f}\n" for t in times_ms)


def pts_from_mp4(path):
    """Frame times (ms) stored in an mp4, via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True).stdout
    return sorted(float(x) * 1000 for x in out.split() if x.strip())


def analyse_pts(text, framerate):
    """Frame count and roughly how many frames were dropped, from a pts file."""
    times = [float(line) for line in map(str.strip, text.splitlines())
             if line and not line.startswith("#")]     # header: "# timecode format v2"
    if len(times) < 2:
        return len(times), 0, None
    gaps = [b - a for a, b in zip(times, times[1:])]
    nominal = 1000.0 / framerate
    dropped = sum(max(0, round(g / nominal) - 1) for g in gaps)
    return len(times), dropped, statistics.median(gaps)


# ---- commands ----

def run_camera(cmd):
    """Run rpicam-vid to the end, or until Ctrl+C, without corrupting the file.

    Ctrl+C in the terminal reaches rpicam-vid too, and it closes the mp4
    properly if given time - so keep waiting for it instead of exiting (an
    mp4 cut off mid-write can't be opened). A second Ctrl+C asks it again;
    a third gives up and kills it.
    Returns (exit code, error output, stopped early?).
    """
    with tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err, text=True)
        presses = 0
        while True:
            try:
                proc.wait()
                break
            except KeyboardInterrupt:
                presses += 1
                if presses == 1:
                    print("\nStopping early - finishing the file...")
                elif presses == 2:
                    proc.send_signal(signal.SIGINT)
                else:
                    print("Killing the camera - this file will probably be unreadable.")
                    proc.kill()
        err.seek(0)
        return proc.returncode, err.read(), presses > 0


def load_settings(folder):
    path = Path(folder) / "camera.json"
    if path.exists():
        return {**DEFAULT_SETTINGS, **json.loads(path.read_text())}, path
    return dict(DEFAULT_SETTINGS), None


def locked_brightness(s, seconds=1.0):
    """Median picture brightness (HSV value, 0-255, on a 576x324 picture) with the locked settings s,
    from one still. fly.py / pick_config.py compare the picture with it later: 19 Nov 2026 the
    picture slowly faded from ~148 to 133 on one lock and the plane was lost, with no warning."""
    import cv2
    import numpy as np
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "lock.jpg"
        cmd = ["rpicam-still", "-n", "-t", str(int(seconds * 1000)), "--width", "576", "--height", "324",
               "--shutter", str(s["shutter_us"]), "--gain", str(s["gain"]),
               "--awbgains", f"{s['awb_gains'][0]},{s['awb_gains'][1]}",
               "--autofocus-mode", "manual", "--lens-position", str(s["lens_position"]), "-o", str(out)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        img = cv2.imread(str(out))
    if img is None:
        raise RuntimeError("no picture from rpicam-still")
    img = cv2.resize(img, (576, 324), interpolation=cv2.INTER_AREA)
    return float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]))


def cmd_check(a):
    folder = Path(a.dir)
    folder.mkdir(parents=True, exist_ok=True)
    base, _ = load_settings(folder)
    with tempfile.TemporaryDirectory() as tmp:
        meta_path = Path(tmp) / "meta.json"
        # rpicam-hello writes no metadata; raw video thrown away does. Same
        # frame rate as recording, so auto-exposure has the same time limit.
        cmd = ["rpicam-vid", "-n", "-t", "3000", "--codec", "yuv420", "-o", "/dev/null",
               "--width", str(base["width"]), "--height", str(base["height"]),
               "--framerate", str(base["framerate"]),
               "--metadata", str(meta_path), "--metadata-format", "json"]
        print("Letting auto-exposure settle for 3 s...")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        frames = parse_metadata(meta_path.read_text())
    if not frames:
        sys.exit("No metadata came back from the camera.")
    meta = frames[-1]   # last frame = settled values
    print(f"Auto chose: shutter {meta['ExposureTime']} us, analogue gain "
          f"{meta.get('AnalogueGain', 1):.2f}, colour gains {meta.get('ColourGains')}, "
          f"lux {meta.get('Lux', '?')}")

    s = suggest_settings(meta, base, a.max_shutter_us, a.focus_m)
    print(f"Locked:     shutter {s['shutter_us']} us, gain {s['gain']}, "
          f"awb {s['awb_gains']}, focus {a.focus_m} m (lens {s['lens_position']})")
    if s["gain"] >= MAX_GAIN:
        print("Warning: gain hit the limit - the scene is dark for this shutter speed. "
              "Expect a dim, grainy picture; allow a longer --max-shutter-us if blur is OK.")
    try:
        s["brightness"] = round(locked_brightness(s), 1)
        print(f"Picture brightness with these settings: {s['brightness']:.0f}/255 (fly.py and pick_config.py "
              "warn when the picture gets noticeably darker than this).")
    except (OSError, subprocess.CalledProcessError, RuntimeError, ImportError) as e:
        s.pop("brightness", None)
        print(f"Couldn't measure the picture brightness ({e}); the fading-light warning is off for this lock.")
    path = folder / "camera.json"
    path.write_text(json.dumps(s, indent=2))
    print(f"Saved {path}. Record a short test clip and look at it before the real takes.")


def cmd_rec(a):
    folder = Path(a.dir)
    folder.mkdir(parents=True, exist_ok=True)
    s, src = load_settings(folder)
    if src is None:
        print("No camera.json yet - using defaults. Run 'check' first at the venue.")
    name = next_name(folder, a.prefix)
    mp4, pts, notes = folder / f"{name}.mp4", folder / f"{name}_pts.txt", folder / f"{name}.json"
    cmd = build_command(s, mp4, a.seconds)

    started = datetime.now().isoformat(timespec="seconds")
    print(f"Recording {name}.mp4 for {a.seconds:g} s - keep the scene empty for the first 2 s, "
          f"then launch. (Ctrl+C stops early and still saves.)")
    code, err, stopped_early = run_camera(cmd)
    if code != 0 and not (stopped_early and mp4.exists()):
        errors = [l for l in err.splitlines() if "rror" in l]
        sys.exit("rpicam-vid failed:\n" + "\n".join(errors[-5:] or err.splitlines()[-5:]))

    frames = dropped = None
    try:
        pts.write_text(pts_text(pts_from_mp4(mp4)))
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"Couldn't read frame times from the video ({e}).")
    if pts.exists():
        frames, dropped, median_gap = analyse_pts(pts.read_text(), s["framerate"])
        msg = f"{frames} frames"
        if median_gap:
            msg += f", median gap {median_gap:.1f} ms"
        print(msg + (f", ~{dropped} dropped" if dropped else ", none dropped"))
        if dropped and dropped > 0.02 * frames:
            print("Warning: more than 2% of frames dropped - the Pi can't keep up. "
                  "Try a smaller --width/--height or lower bitrate in camera.json.")
    else:
        print("Warning: no timestamp file was written.")

    seconds = a.seconds
    if stopped_early and frames:
        seconds = round(frames / s["framerate"], 1)
    notes.write_text(json.dumps({
        "file": mp4.name, "started": started, "seconds": seconds, "stopped_early": stopped_early,
        "note": a.note, "frames": frames, "dropped": dropped, "settings": s, "command": cmd,
    }, indent=2))
    log = folder / "log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"file": mp4.name, "started": started, "seconds": seconds,
                    "frames": frames, "dropped": dropped, "note": a.note})
    print(f"Saved {mp4}\nCopy to the laptop:  scp pi5:{folder}/{name}* data/")


def cmd_list(a):
    log = Path(a.dir) / "log.csv"
    if not log.exists():
        print("Nothing recorded yet.")
        return
    for row in csv.DictReader(open(log)):
        print(f"{row['file']:<16} {row['started']}  {row['seconds']:>4}s  "
              f"frames {row['frames'] or '?':>4}  dropped {row['dropped'] or '?':>3}  {row['note']}")


def main():
    p = argparse.ArgumentParser(description="Record test clips with locked camera settings.")
    p.add_argument("--dir", default=str(Path.home() / "recordings"), help="where clips go")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="measure the scene and save locked settings")
    c.add_argument("--focus-m", type=float, default=5.0, help="focus distance in metres")
    c.add_argument("--max-shutter-us", type=int, default=4000, help="longest exposure allowed")
    c.set_defaults(func=cmd_check)

    r = sub.add_parser("rec", help="record a clip")
    r.add_argument("-t", "--seconds", type=float, default=15.0)
    r.add_argument("--note", default="", help="what this clip is, e.g. 'pink wings, 5 m static'")
    r.add_argument("--prefix", default="flight", help="file name prefix, e.g. static or empty")
    r.set_defaults(func=cmd_rec)

    sub.add_parser("list", help="show recorded clips").set_defaults(func=cmd_list)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
