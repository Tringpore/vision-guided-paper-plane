"""Which light the camera sees, and whether a colour file is tuned for it.

Used by pi/pick_config.py (to pick a colour file) and pi/fly.py (to warn at
the start of a flight when the --config file was tuned for another light:
16 Nov 2026, the hall went from daylight to the evening lamps and flights
went on with detector_daylight2.json, which never found the plane).

The light (TUNING_LOG 3.11) comes from the locked camera settings
(~/recordings/camera.json: gain, colour gains) and the picture's median
brightness. Only cv2/numpy: cheap to import.
"""

from pathlib import Path

import cv2
import numpy as np

# colour file per light, from the repo folder (pick_config.py compares these)
CONFIGS = {"daylight": "config/detector_daylight.json", "daylight2": "config/detector_daylight2.json",
           "lowlight": "config/detector_lowlight.json",
           "artificial": "config/detector_artificial.json"}
# which light class each of them is tuned for, and in words
LIGHT_OF = {"daylight": "daylight", "daylight2": "daylight", "lowlight": "lowlight", "artificial": "artificial"}
TUNED_FOR = {"daylight": "daylight, gain ~2.6",
             "daylight2": "bright daylight with the camera on the floor, gain ~7",
             "lowlight": "dim light / dusk",
             "artificial": "the hall's lamps in the evening, gain ~10-16"}
# the file to suggest for each light
SUGGEST = {"daylight": "config/detector_daylight2.json", "lowlight": "config/detector_lowlight.json",
           "artificial": "config/detector_artificial.json"}

# The pink-cyan plane (17-18 Nov 2026, TUNING_LOG 3.18): pick_config.py compares these by default
# (--wings pinkcyan). The light class alone doesn't pick one (the hall lamps with daylight from the
# windows measured as "daylight"), so the counts decide and PINKCYAN_PREFER only breaks ties.
PINKCYAN = {"pinkblue": "config/detector_pinkblue.json",
            "pinkblue_lamps": "config/detector_pinkblue_lamps.json",
            "pinkblue_evening": "config/detector_pinkblue_evening.json"}
PINKCYAN_TUNED_FOR = {"pinkblue": "bright daylight only (never under the hall lamps)",
                      "pinkblue_lamps": "hall lamps with daylight from the windows",
                      "pinkblue_evening": "hall lamps in the evening, after a fresh record.py check"}
PINKCYAN_PREFER = {"daylight": "pinkblue_lamps", "lowlight": "pinkblue_evening",
                   "artificial": "pinkblue_evening"}

# Picture brightness (median, 0-255) below which the locked camera settings are too dark for every
# file not tuned for low light: 18 Nov 2026, on a lock from 17:05 the picture went 161 -> 99 as the
# daylight faded, with no warning; at 101 and 99 the wings were too dark and the plane was never
# found (fly_173127, fly_173312), at 106-115 it still was.
DARK_BELOW = 110

# Fading light: warn when the picture is this much darker than when the camera was locked
# (camera.json "brightness", measured by record.py check). 19 Nov 2026, one lock from 16:55
# (brightness ~148): 147-150 while tracking worked; from 140 (-5%) the wings were too dark
# for the lamp file and late flights lost the plane or never found it.
FADE_DARKER = 0.05


def picture_brightness(frames):
    """Median HSV brightness (0-255) over the frames, each shrunk to 576x324."""
    return float(np.median([np.median(cv2.cvtColor(cv2.resize(f, (576, 324)), cv2.COLOR_BGR2HSV)[..., 2])
                            for f in frames]))


def light_kind(settings, v):
    """daylight / lowlight / artificial from the camera settings and the picture brightness v."""
    gain = (settings or {}).get("gain", 0.0)
    blue = (settings or {}).get("awb_gains", [0, 0])[1]
    if blue >= 3.0 or gain >= 9.0:
        kind = "artificial"     # lamp-corrected colour balance, or the high gain of an evening hall
    elif v < 105:
        kind = "lowlight"
    else:
        kind = "daylight"
    return kind, gain, blue


def lighting(settings, frames):
    """daylight / lowlight / artificial from the camera settings and the picture (TUNING_LOG 3.11)."""
    v = picture_brightness(frames)
    kind, gain, blue = light_kind(settings, v)
    return kind, v, gain, blue


def config_name(cfg_path):
    """CONFIGS key of a colour file (by file name), or None for any other file."""
    stem = Path(str(cfg_path)).stem
    name = stem[len("detector_"):] if stem.startswith("detector_") else stem
    return name if name in CONFIGS else None


def check(settings, frames, cfg_path):
    """Compare the light with the colour file's. Returns (info dict, warning text or None)."""
    kind, v, gain, blue = lighting(settings, frames)
    name = config_name(cfg_path)
    tuned = LIGHT_OF.get(name)
    info = {"light": kind, "brightness": round(v, 1), "gain": gain, "blue_gain": blue,
            "config": Path(str(cfg_path)).name, "config_light": tuned,
            "match": None if tuned is None else tuned == kind}
    lock_v = (settings or {}).get("brightness")
    info["lock_brightness"] = lock_v
    why = f"camera gain {gain:g}, blue colour gain {blue:g}, picture brightness {v:.0f}/255"
    msg = None
    if tuned is not None and tuned != kind:
        msg = (f"WARNING: the light looks like {kind} ({why}), but --config is {info['config']} "
               f"(tuned for {TUNED_FOR[name]}). The plane may never be found: run pi/pick_config.py"
               f" (or try --config {SUGGEST[kind]}).")
    elif v > 190 or v < 50:
        msg = (f"WARNING: the picture is {'very bright' if v > 190 else 'very dark'} ({why}) for the locked "
               "camera settings: the light has changed since `record.py check`. Redo it and pi/pick_config.py.")
    elif lock_v and v < lock_v * (1 - FADE_DARKER):
        msg = (f"WARNING: the picture is {100 * (1 - v / lock_v):.0f}% darker than when the camera was locked "
               f"(brightness {lock_v:.0f} -> {v:.0f}): the light is fading and the wings may get too dark "
               "to find. Redo `record.py check` and pi/pick_config.py.")
    elif v < DARK_BELOW and tuned != "lowlight":
        msg = (f"WARNING: the picture is dark ({why}) for the locked camera settings: the light has "
               "probably faded since `record.py check`, and the wings may be too dark to find. "
               "Redo it and pi/pick_config.py.")
    info["warning"] = msg
    return info, msg


def describe(info):
    """One line for the console when there is nothing to warn about."""
    stem = Path(info["config"]).stem
    if info["match"]:
        tuned = f"{info['config']} is tuned for it"
    elif stem[len("detector_"):] in PINKCYAN:
        tuned = f"{info['config']} is a pink-cyan file: light not compared, brightness ok"
    else:
        tuned = f"{info['config']} is not one of pi/pick_config.py's light files, not compared"
    return (f"Light: {info['light']} (camera gain {info['gain']:g}, blue colour gain {info['blue_gain']:g}, "
            f"picture brightness {info['brightness']:.0f}/255); {tuned}.")


GAIN_GAMMA = 0.58      # picture brightness ~ gain ** 0.58 (Pi camera, 20 Nov 2026: gain x1.25 -> brightness 131 -> 149)


class AutoGain:
    """pi/fly.py --auto-gain: at the start of a flight (arm phase, plane not yet in view), set the
    camera's analogue gain so the picture is as bright as when the camera was locked (camera.json
    "brightness", from record.py check). White balance and shutter stay locked: only the gain moves,
    so brightness changes without changing the colours (20 Nov 2026: a fresh record.py check also
    re-picked the white balance, the walls turned cyan and the plane was lost; later the evening
    light faded 143 -> 127 and the pink wing dropped below the colour file's limit).

    Frames measure_from..measure_from+measure_n-1 are measured (median brightness, as the light
    check does); then the gain becomes gain * (target / measured) ** (1 / GAIN_GAMMA), limited to
    max_change either way and to [gain_min, gain_max]; settle frames later the picture is measured
    again for the report. Measured on the Pi 20 Nov 2026: a new gain shows 9 frames after it is set,
    and brightness goes with gain ** 0.58 (the camera's tone curve), not in proportion.
    gain_max is record.py's MAX_GAIN (16; it was 12 until 25 Nov 2026).
    set_gain(g) changes the camera's gain. add() returns the lines to print. Never blocks.
    """

    def __init__(self, settings, set_gain, target=None, measure_from=2, measure_n=8, settle=10, verify_n=5,
                 tol=0.03, max_change=1.5, gain_min=1.0, gain_max=16.0):
        self.settings, self.set_gain = settings, set_gain
        self.target = target if target is not None else (settings or {}).get("brightness")
        self.gain0 = float((settings or {}).get("gain", 0.0))
        self.measure_from, self.measure_n, self.settle, self.verify_n = measure_from, measure_n, settle, verify_n
        self.tol, self.max_change, self.gain_min, self.gain_max = tol, max_change, gain_min, gain_max
        self.before, self.after, self.gain = [], [], self.gain0
        self.changed_at = None
        self.done = not self.target or not self.gain0
        self.info = {"target": self.target, "gain_from": self.gain0}
        self.start_msg = None if not self.done else (
            "Auto gain off: camera.json has no picture brightness or gain (run record.py check).")

    def new_gain(self, measured):
        """The gain that should bring the picture to the target, within the limits."""
        g = self.gain0 * (self.target / max(measured, 1.0)) ** (1.0 / GAIN_GAMMA)
        g = min(max(g, self.gain0 / self.max_change), self.gain0 * self.max_change)
        # never below the locked gain's own limit: a camera.json gain above gain_max (an older cap of
        # 12, record.py allows 16) must not be cut while the picture is already too dark
        # (25 Nov 2026, fly_183515: locked at 14.86 under the lamps, cut to 12, picture 140 -> 118)
        return round(min(max(g, self.gain_min), max(self.gain_max, self.gain0)), 2)

    def add(self, n, image):
        if self.done:
            return []
        out = []
        last = self.measure_from + self.measure_n - 1
        if self.measure_from <= n <= last:
            self.before.append(picture_brightness([image]))
            if n == last:
                b = float(np.median(self.before))
                self.info["picture_before"] = round(b, 1)
                if abs(b / self.target - 1) <= self.tol:
                    self.done = True
                    self.info["gain_to"] = self.gain0
                    out.append(f"Auto gain: picture {b:.0f}, target {self.target:.0f}: gain {self.gain0:g} kept.")
                else:
                    self.gain = self.new_gain(b)
                    self.set_gain(self.gain)
                    if self.settings is not None:
                        self.settings["gain"] = self.gain     # the light check reads it
                    self.changed_at = n
        elif self.changed_at is not None and n > self.changed_at + self.settle:
            self.after.append(picture_brightness([image]))
            if len(self.after) == self.verify_n:
                a = float(np.median(self.after))
                self.done = True
                self.info.update(gain_to=self.gain, picture_after=round(a, 1))
                out.append(f"Auto gain: picture {self.info['picture_before']:.0f} -> {a:.0f} (target "
                           f"{self.target:.0f}): gain {self.gain0:g} -> {self.gain:g}.")
                if abs(a / self.target - 1) > 0.08:
                    why = ("the gain limit" if self.gain in (self.gain_min, max(self.gain_max, self.gain0))
                           or abs(self.gain / self.gain0 - self.max_change) < 0.01
                           or abs(self.gain0 / self.gain - self.max_change) < 0.01 else "a change in view")
                    out.append(f"WARNING: auto gain could not reach the target brightness ({a:.0f} vs "
                               f"{self.target:.0f}, {why}): the light has changed a lot. Redo record.py check "
                               "and pi/pick_config.py.")
        return out


class StartCheck:
    """pi/fly.py: the light check on the first frames (arm phase, before any steering), and with
    colour_check whether the colour cue finds the plane in its first colour_s seconds in view.

    plane_in_view: the plane is in the picture from the start (runway, held for a throw); else
    (throw-in) the colour window starts when the tracker first holds the plane. Costs a 576x324
    resize of 5 frames; the colour count only reads the tracker's state. Never blocks.
    """

    def __init__(self, settings, cfg_path, plane_in_view=True, colour_check=False,
                 sample=(0, 3, 6, 9, 12), colour_s=1.0):
        self.settings, self.cfg_path = settings, cfg_path
        self.plane_in_view, self.colour_check, self.colour_s = plane_in_view, colour_check, colour_s
        self.sample, self.small = set(sample), []
        self.info = {"config": Path(str(cfg_path)).name}
        self.t_start = None         # colour window start
        self.colour = self.frames = 0
        self.colour_done = not colour_check

    def add(self, n, t, image, status=None, cue=None):
        """One frame; returns the lines to print (usually none)."""
        out = []
        if n in self.sample and len(self.small) < len(self.sample):
            self.small.append(cv2.resize(image, (576, 324), interpolation=cv2.INTER_AREA))
            if len(self.small) == len(self.sample):
                info, msg = check(self.settings, self.small, self.cfg_path)
                self.info.update(info)
                out.append(msg or describe(info))
        if not self.colour_done:
            if self.t_start is None and (self.plane_in_view or status == "tracking"):
                self.t_start = t
            if self.t_start is not None:
                self.frames += 1
                self.colour += cue == "colour"
                if t - self.t_start >= self.colour_s:
                    self.colour_done = True
                    self.info["colour_check"] = {"frames": self.frames, "colour_frames": self.colour}
                    if self.colour == 0:
                        where = "with the plane in view" if self.plane_in_view else "after the plane was first seen"
                        out.append(f"WARNING: no colour pair in the first {self.colour_s:g} s {where} "
                                   f"({self.frames} frames): the colours of {self.info['config']} may not "
                                   "match the light. Run pi/pick_config.py.")
        return out
