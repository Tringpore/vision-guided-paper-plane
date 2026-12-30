"""See the Pi camera live on the laptop (like rpicam-hello, over ssh).

    python tools/pi_view.py                 # pi5, auto exposure
    python tools/pi_view.py --locked        # with the venue's locked settings (record.py check)
    python tools/pi_view.py --host pi5
    python tools/pi_view.py --locked --track config/detector_artificial.json
    python tools/pi_view.py --locked --track CONFIG --raw-track   # colour file only
    python tools/pi_view.py --locked --track CONFIG --static-mask 0   # see a plane sitting still
    python tools/pi_view.py --locked --send     # each click saves the target on the Pi

The Pi streams MJPEG (rpicam-vid, half size) down the ssh connection itself,
so nothing is installed and no ports are opened. The window shows a crosshair
on the picture centre. Click anywhere to print that point in full-size camera
pixels, ready for `fly.py --target-px x,y`. q or Esc quits (and stops the
camera on the Pi).

Send mode (--send, or press t to switch it on and off): a click also saves
the point on the Pi straight away, in ~/recordings/target.txt, and
`fly.py --target-px saved` (or scene_check.py --target-px saved) flies to it.
The saved target is drawn as a green ring (yellow while it is being sent,
red if sending failed); the one already on the Pi is shown at the start. The
send reuses the stream's ssh connection, so it takes a fraction of a second. Only one program can use the camera at a time, so close
this before running fly.py / record.py / live_track.py on the Pi.

--track CONFIG: also run the tracker on the live picture (here on the laptop)
with those colour settings, and draw what it decides, as tools/view_tracker.py
does: yellow box = search window, green boxes = the two wings and the pair
(magenta = a motion blob used instead), white cross = the tracker's estimate,
cyan = velocity and trail; the top bar shows TRACKING / COASTING / SEARCHING.
The picture here is the half-size, compressed stream (scaled back up), so it
is close to, but not exactly, what the tracker on the Pi sees. Use --locked
so the colours match the flight.

With --track the tracker uses the flight settings by default (--flight-settings,
see FLIGHT below: plane checker v7 as .onnx - the .hef only runs on the Pi's AI
hat - search-scale 0.25, relax-tracking, motion-leash 60, verify-motion,
colour-rescue, bank-pairs, width-hold, full-size-below 120, static-mask 1), so
the view shows what the flight tracker would do. The tracker flags of
pi/live_track.py (--verify, --motion-leash, --motion-colour, ...) are accepted
too and win over those defaults, even at 0: --static-mask 0 turns the scenery
mask off (to see a plane sitting still), as do --motion-leash 0,
--search-scale 0 and --full-size-below 0 for theirs; --verify none runs without
the plane checker. --raw-track: only the colour file's settings (plus any
tracker flags given), as before.
"""

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pi"))
sys.path.insert(0, str(REPO / "tools"))

from live_track import add_learned_args, apply_learned_args  # noqa: E402
import target as saved_target  # noqa: E402  (pi/target.py)

FULL = (2304, 1296)     # the camera size fly.py / record.py use

# The tracker flags the flights use (README "Check tracking" / fly.py), as
# pi/live_track.py argument names. The laptop runs the checker's .onnx.
FLIGHT = {
    "verify": str(REPO / "results/verifier/models/plane_checker_v7.onnx"),
    "search_scale": 0.25,
    "relax_tracking": True,
    "motion_leash": 60,
    "verify_motion": True,
    "colour_rescue": True,
    "bank_pairs": True,
    "width_hold": True,
    "full_size_below": 120,
    "static_mask": 1.0,
}


def build_parser():
    p = argparse.ArgumentParser(description="Live view of the Pi camera.")
    p.add_argument("--host", default="pi5")
    p.add_argument("--locked", action="store_true",
                   help="use ~/recordings/camera.json's shutter, gain, colour gains and focus")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--send", action="store_true",
                   help="start in send mode: a click saves the target on the Pi "
                        "(~/recordings/target.txt, for fly.py --target-px saved); t toggles")
    p.add_argument("--track", metavar="CONFIG",
                   help="also run the tracker with these colour settings and draw its decisions")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--flight-settings", action="store_true",
                      help="with --track: fill in the flight tracker flags not given (the default)")
    mode.add_argument("--raw-track", action="store_true",
                      help="with --track: only the colour file's tracker settings (and flags given), "
                           "no flight defaults")
    add_learned_args(p)
    # The flight-default flags start as None, so a flag given at its plain
    # default (--static-mask 0, --motion-leash 0) still counts as given and
    # wins over FLIGHT. tracker_config puts the real defaults back.
    p.real_defaults = {k: p.get_default(k) for k in FLIGHT}
    p.set_defaults(**{k: None for k in FLIGHT})
    return p


# Number flags where 0 means "off": given as 0 they turn that setting off
# (pi/live_track.py's apply_learned_args ignores a 0 and keeps the colour file's).
ZERO_OFF = {"static_mask": "static_mask_s", "search_scale": "search_scale",
            "motion_leash": "motion_leash", "full_size_below": "full_size_below"}
NO_CHECKER = ("", "none", "off")


def tracker_config(a, parser=None):
    """The tracker config for --track: the colour file, then (unless --raw-track)
    the flight defaults for every tracker flag left at its default, then the
    tracker flags. Returns (cfg, one line saying which settings are on)."""
    from vision.detector import load_config
    if not Path(a.track).exists():
        msg = f"--track: no such colour file: {a.track}"
        if parser is not None:
            parser.error(msg)
        raise FileNotFoundError(msg)
    parser = parser or build_parser()   # for the flags' defaults
    given = {k for k in FLIGHT if getattr(a, k) is not None}
    for k in FLIGHT:
        if k not in given:
            setattr(a, k, parser.real_defaults[k] if a.raw_track else FLIGHT[k])
    no_checker = isinstance(a.verify, str) and a.verify.strip().lower() in NO_CHECKER
    if no_checker:
        a.verify = None
        if "verify_motion" not in given:
            a.verify_motion = False     # it needs the checker
    cfg = apply_learned_args(load_config(a.track), a)
    tr = cfg["tracker"]
    if no_checker:
        tr.pop("verify_weights", None)
    for k, key in ZERO_OFF.items():
        if k in given and not getattr(a, k):
            tr[key] = 0
    on = [f"checker {Path(tr['verify_weights']).name}" if tr.get("verify_weights") else "no checker"]
    for key, label in (("search_scale", "search-scale"), ("motion_leash", "motion-leash"),
                       ("full_size_below", "full-size-below"), ("static_mask_s", "static-mask"),
                       ("motion_colour_px", "motion-colour")):
        if tr.get(key):
            on.append(f"{label} {tr[key]:g}")
    for key in ("relax_tracking", "verify_motion", "colour_rescue", "bank_pairs", "bank_rescue",
                "width_hold"):
        if tr.get(key):
            on.append(key.replace("_", "-"))
    if tr.get("learned_weights"):
        on.append(f"learned {Path(tr['learned_weights']).name}")
    kind = "--raw-track, no flight defaults" if a.raw_track else "flight settings"
    return cfg, f"Tracker: {kind} from {a.track}: " + ", ".join(on)


# One ssh connection for the stream; target sends ride on it (ControlMaster), so
# they don't wait for a new login. %C = a hash of host/port/user.
# CONTROL = ["-o", "ControlMaster=auto",
#            "-o", f"ControlPath={Path(tempfile.gettempdir()) / 'pi_view_%C'}"]

CONTROL = []
REMOTE_FILE = f"~/recordings/{saved_target.FILE}"
QUICK = ["-o", "ConnectTimeout=5", "-o", "BatchMode=yes"]   # sends: fail fast, never prompt


def send_target(host, xy, ssh=("ssh",)):
    """Save x,y (full-size px) on the Pi; returns the text read back. Raises on failure."""
    text = f"{int(round(xy[0]))},{int(round(xy[1]))}"
    remote = (f"mkdir -p ~/recordings && echo {text} > {REMOTE_FILE}.tmp && "
              f"mv -f {REMOTE_FILE}.tmp {REMOTE_FILE} && cat {REMOTE_FILE}")
    r = subprocess.run([*ssh, *CONTROL, *QUICK, host, remote], capture_output=True, text=True, timeout=15,
                       stdin=subprocess.DEVNULL)
    back = r.stdout.strip()
    if r.returncode != 0 or back != text:
        raise RuntimeError((r.stderr.strip() or f"read back {back!r}")[-200:])
    return back


def read_target(host, ssh=("ssh",)):
    """The target already saved on the Pi as (x, y), or None."""
    r = subprocess.run([*ssh, *CONTROL, *QUICK, host, f"cat {REMOTE_FILE} 2>/dev/null"],
                       capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
    try:
        return saved_target.parse(r.stdout) if r.returncode == 0 else None
    except ValueError:
        return None


class TargetSender:
    """Sends clicked targets to the Pi in the background (the picture keeps
    moving) and remembers what is saved there, for drawing. Only the newest
    click is sent if several come while one is on its way."""

    def __init__(self, host, ssh=("ssh",)):
        self.host, self.ssh = host, tuple(ssh)
        self.lock = threading.Lock()
        self.xy, self.state, self.msg = None, "none", ""   # state: none / sending / saved / failed
        self.pending = None
        self.busy = False

    def load(self):
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            xy = read_target(self.host, self.ssh)
        except Exception:
            return
        with self.lock:
            if xy is not None and self.state == "none":
                self.xy, self.state, self.msg = xy, "saved", "on the Pi"

    def send(self, xy):
        with self.lock:
            self.xy, self.state, self.msg = xy, "sending", "sending..."
            self.pending = xy
            if self.busy:
                return
            self.busy = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            with self.lock:
                xy, self.pending = self.pending, None
                if xy is None:
                    self.busy = False
                    return
            try:
                back = send_target(self.host, xy, self.ssh)
                ok, msg = True, f"saved on the Pi: {back}"
            except Exception as e:
                ok, msg = False, f"send FAILED: {e}"
            print(f"Target {msg}" if ok else msg, flush=True)
            with self.lock:
                if self.pending is None:        # a newer click is shown instead
                    self.state, self.msg = ("saved" if ok else "failed"), msg

    def draw(self, img, scale):
        with self.lock:
            xy, state, msg = self.xy, self.state, self.msg
        if xy is None:
            return
        colour = {"saved": (0, 220, 0), "sending": (0, 220, 255), "failed": (0, 0, 255)}[state]
        p = (int(round(xy[0] * scale)), int(round(xy[1] * scale)))
        cv2.circle(img, p, 14, colour, 2)
        cv2.drawMarker(img, p, colour, cv2.MARKER_CROSS, 10, 1)
        label = f"TARGET {int(round(xy[0]))},{int(round(xy[1]))} {msg}"
        org = (min(p[0] + 18, img.shape[1] - 8 * len(label)), max(p[1] - 18, 16))
        cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)


def draw_mode(img, send_mode):
    text = ("SEND MODE: click = save target on the Pi (t = off)" if send_mode
            else "click = print target px (t = send mode)")
    colour = (0, 220, 0) if send_mode else (220, 220, 220)
    org = (8, img.shape[0] - 10)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)


def main():
    p = build_parser()
    a = p.parse_args()
    tracker = trail = None
    if a.track:     # before the camera starts: a bad file or checker stops here
        from vision.detector import Detector
        from vision.tracker import SEARCHING, Tracker
        from view_tracker import draw
        cfg, line = tracker_config(a, p)
        print(line, flush=True)
        tracker, trail, n = Tracker(Detector(cfg), cfg), deque(maxlen=a.fps), 0

    w, h = FULL[0] // 2, FULL[1] // 2
    cmd = ["rpicam-vid", "-t", "0", "-n", "--codec", "mjpeg", "-q", "70", "--width", str(w),
           "--height", str(h), "--mode", f"{FULL[0]}:{FULL[1]}", "--framerate", str(a.fps), "-o", "-"]
    if a.locked:
        s = json.loads(subprocess.run(["ssh", a.host, "cat ~/recordings/camera.json"],
                                      check=True, capture_output=True, text=True).stdout)
        cmd += ["--shutter", str(s["shutter_us"]), "--gain", str(s["gain"]),
                "--awbgains", f"{s['awb_gains'][0]},{s['awb_gains'][1]}",
                "--autofocus-mode", "manual", "--lens-position", str(s["lens_position"])]
    # no -t: a terminal would mangle the binary stream. When this quits, rpicam-vid's
    # next write fails and it stops by itself.
    proc = subprocess.Popen(["ssh", *CONTROL, a.host, shlex.join(cmd) + " 2>/dev/null"],
                            stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, bufsize=0)

    sender = TargetSender(a.host)
    sender.load()                       # show the target already saved on the Pi
    mode = {"send": a.send}

    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            xy = (x * FULL[0] // w, y * FULL[1] // h)
            print(f"--target-px {xy[0]},{xy[1]}", flush=True)
            if mode["send"]:
                sender.send(xy)

    name = f"{a.host} camera ({'locked' if a.locked else 'auto'}) - click = target px, t = send mode, q = quit"
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, w, h)
    cv2.setMouseCallback(name, click)
    t0 = time.monotonic()
    buf = b""
    try:
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                print("Stream ended (camera busy? another program may be using it).")
                break
            buf += chunk
            end = buf.rfind(b"\xff\xd9")                 # newest complete JPEG in the buffer
            start = buf.rfind(b"\xff\xd8", 0, end) if end > 0 else -1
            if start < 0:
                continue
            img = cv2.imdecode(np.frombuffer(buf[start:end + 2], np.uint8), cv2.IMREAD_COLOR)
            buf = buf[end + 2:]
            if img is None:
                continue
            if tracker is not None:
                t = time.monotonic() - t0
                full = cv2.resize(img, FULL, interpolation=cv2.INTER_LINEAR)   # tracker settings are full-size px
                st = tracker.step(full, t)
                if st.status == SEARCHING:
                    trail.clear()
                else:
                    trail.append((st.x, st.y))
                draw(img, st, tracker.last, trail, {}, n, 1000 * t, w / FULL[0], 1.0)
                n += 1
            cx, cy = img.shape[1] // 2, img.shape[0] // 2
            cv2.drawMarker(img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 40, 1)
            sender.draw(img, w / FULL[0])
            draw_mode(img, mode["send"])
            cv2.imshow(name, img)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("t"):
                mode["send"] = not mode["send"]
                print(f"Send mode {'ON: clicks save the target on the Pi' if mode['send'] else 'off'}.",
                      flush=True)
    finally:
        proc.terminate()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
