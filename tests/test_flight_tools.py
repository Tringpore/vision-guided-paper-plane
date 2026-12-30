"""pi/light_check.py (light vs colour file, used by fly.py) and tools/score_flight.py."""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
sys.path.insert(0, str(REPO / "tools"))

import light_check  # noqa: E402
import score_flight as sf  # noqa: E402

# 16 Nov 2026, data/venue_16nov: camera.json (afternoon) and the evening flights' settings
AFTERNOON = {"gain": 7.07, "awb_gains": [2.156, 1.745]}
EVENING = {"gain": 16.0, "awb_gains": [1.387, 2.918]}


def grey(v):
    return np.full((1296, 2304, 3), v, np.uint8)


def test_light_kind_on_16_nov_settings():
    assert light_check.lighting(AFTERNOON, [grey(170)])[0] == "daylight"
    assert light_check.lighting({"gain": 4.8, "awb_gains": [2.1, 1.7]}, [grey(150)])[0] == "daylight"
    assert light_check.lighting(EVENING, [grey(120)])[0] == "artificial"
    assert light_check.lighting({"gain": 2.6, "awb_gains": [2.0, 1.8]}, [grey(80)])[0] == "lowlight"
    kind, v, gain, blue = light_check.lighting(EVENING, [grey(120)])
    assert (v, gain, blue) == (120.0, 16.0, 2.918)


def test_pick_config_still_uses_the_same_lighting():
    pytest.importorskip("vision.detector")
    sys.path.insert(0, str(REPO))
    import pick_config
    assert pick_config.lighting is light_check.lighting
    assert pick_config.CONFIGS["daylight2"] == "config/detector_daylight2.json"


def test_warns_when_the_colour_file_is_for_another_light():
    info, msg = light_check.check(EVENING, [grey(120)], "config/detector_daylight2.json")
    assert info["light"] == "artificial" and info["config_light"] == "daylight" and info["match"] is False
    assert msg.startswith("WARNING: the light looks like artificial (camera gain 16")
    assert "detector_daylight2.json" in msg and "pick_config.py" in msg and "detector_artificial.json" in msg
    info, msg = light_check.check(AFTERNOON, [grey(170)], "config/detector_artificial.json")
    assert info["light"] == "daylight" and "detector_daylight2.json" in msg


def test_no_warning_when_it_matches_or_is_unknown():
    info, msg = light_check.check(EVENING, [grey(120)], REPO / "config" / "detector_artificial.json")
    assert msg is None and info["match"] is True
    assert light_check.check(AFTERNOON, [grey(170)], "config/detector_daylight.json")[1] is None
    info, msg = light_check.check(EVENING, [grey(120)], "config/detector.json")
    assert msg is None and info["match"] is None
    assert "not compared" in light_check.describe(info)
    # a picture far too bright for the locked settings warns whatever the file
    assert "very bright" in light_check.check(AFTERNOON, [grey(230)], "config/detector.json")[1]


def test_start_check_light_once_and_colour_window():
    sc = light_check.StartCheck(EVENING, "config/detector_daylight2.json", plane_in_view=True,
                                colour_check=True, sample=(0, 3), colour_s=1.0)
    lines = []
    for n in range(40):
        lines += sc.add(n, n / 30, grey(120), "tracking", "motion")
    assert len(lines) == 2 and lines[0].startswith("WARNING: the light") and "no colour pair" in lines[1]
    assert sc.info["match"] is False and sc.info["colour_check"]["colour_frames"] == 0
    # throw-in: the window starts when the plane is first held; colour seen = no warning
    sc = light_check.StartCheck(EVENING, "config/detector_artificial.json", plane_in_view=False,
                                colour_check=True, sample=(0,))
    out = [sc.add(n, n / 30, grey(120), "searching" if n < 20 else "tracking",
                  "colour" if n % 2 else "motion") for n in range(60)]
    assert sum(out, [])[0].startswith("Light: artificial") and len(sum(out, [])) == 1
    assert sc.info["colour_check"]["colour_frames"] > 0
    # off by default: no colour lines
    sc = light_check.StartCheck(EVENING, "config/detector_artificial.json", sample=(0,))
    lines = sum((sc.add(n, n / 30, grey(120), "tracking", "none") for n in range(60)), [])
    assert lines == [light_check.describe(sc.info)] and "colour_check" not in sc.info


def test_fly_flight_note_merges_into_its_video_note(tmp_path):
    pytest.importorskip("vision.detector")
    import fly
    log = tmp_path / "fly_120000.csv"
    log.write_text("")
    (tmp_path / "fly_120000.json").write_text(json.dumps({"gain": 16.0, "made_by": "pi/fly.py --save-video"}))
    fly.save_flight_note(log, {"config": "detector_artificial.json", "horizon_y": 680})
    note = json.loads((tmp_path / "fly_120000.json").read_text())
    assert note["gain"] == 16.0 and note["flight"]["horizon_y"] == 680
    other = tmp_path / "x.csv"
    (tmp_path / "x.json").write_text(json.dumps({"something": 1}))
    fly.save_flight_note(other, {"config": "a"})
    assert "flight" not in json.loads((tmp_path / "x.json").read_text())


# ---- score_flight -------------------------------------------------------------------------------

COLS = ["frame", "t_s", "phase", "note", "throttle", "steering", "v_throttle", "v_steering", "status", "cue",
        "x", "y", "ye_m", "ze_m", "range_m", "target_x", "target_y", "track_ms", "cam_ms", "width"]


def plane_path(n):
    """Synthetic throw-in: in view from frame 30, down to the floor (y 760) by frame 60, slides left to 70."""
    if n < 30:
        return None
    if n <= 60:
        return 1500 - 10 * (n - 30), 300 + 460 * (n - 30) / 30
    return 1200 - 10 * min(n - 60, 10), 760


def make_flight(folder, track_until=45, left=False):
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / "fly_120000"
    rng = np.random.default_rng(0)
    scene = (rng.integers(90, 110, (1296, 2304, 3))).astype(np.uint8)
    scene = cv2.GaussianBlur(scene, (5, 5), 0)
    (folder / "fly_120000_frames").mkdir(exist_ok=True)
    rows = []
    for n in range(0, 90):
        p = plane_path(n)
        if n % 3 == 0:
            img = scene.copy()
            if p:
                x, y = int(p[0]), int(p[1])
                cv2.rectangle(img, (x - 30, y - 6), (x, y + 6), (60, 200, 60), -1)       # green wing
                cv2.rectangle(img, (x, y - 6), (x + 30, y + 6), (200, 60, 200), -1)      # magenta wing
            cv2.imwrite(str(folder / "fly_120000_frames" / f"{n:06d}.jpg"), img)
        phase = "arm" if n < 10 else "wait" if n < 30 else "settle" if n < 35 else "guide"
        seen = p is not None and n <= track_until
        if left and n > track_until:
            phase, note = "guide", "left the picture: lost_throttle, centred"
        else:
            note = ""
        steer = 0.4 if 38 <= n <= 47 else (0.1 if phase == "guide" else 0.0)
        x, y = (p if seen else ("", ""))
        if left and seen:
            x, y = 1500 + 20 * (n - 30), 20 if n == track_until else 100
        rows.append([n, round(n / 30, 3), phase, note, 0.8, steer, 0, 0, "tracking" if seen else "searching",
                     ("colour" if n % 2 else "motion") if seen else "", x, y, "", "", "", 1148, 646, 5,
                     round(1000 * n / 30, 1), 60 if seen else ""])
    with open(f"{stem}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        w.writerows(rows)
    return stem


def test_score_follows_the_plane_to_the_floor(tmp_path):
    stem = make_flight(tmp_path)
    s = sf.score(sf.flight_files(f"{stem}.csv"), horizon_y=700, max_steering=0.4)
    assert s["launch_t"] == 1.0
    L = s["landed"]
    assert L["from"] == "pictures" and L["frame"] == 60
    assert abs(L["x"] - 1200) < 15 and abs(L["y"] - 760) < 15
    assert abs(s["rest_px"][0] - 1100) < 15
    assert s["lost_before_landing"] and s["lost_s_before_landing"] == pytest.approx(0.5, abs=0.05)
    m = s["miss"]
    assert m["dx_px"] == L["x"] - 1148 and m["angle_deg"] == pytest.approx(np.degrees(np.arctan2(m["dx_px"], 1770)), abs=0.01)
    assert m["range_from"] == "plane width" and m["range_m"] == pytest.approx(1770 * 0.3 / 60, abs=0.1)
    assert s["flight_s"] == pytest.approx(1.0, abs=0.05)
    assert s["tracked_s"]["colour"] + s["tracked_s"]["motion"] == pytest.approx(16 / 30, abs=0.04)
    assert s["max_steering_held"] == 0.4 and s["saturated_s"] == pytest.approx(10 / 30, abs=0.01)
    one = sf.line(s)
    assert one.startswith("fly_120000; landed") and "lost before landing" in one
    # --target-range: miss in metres at the target's distance
    s2 = sf.score(sf.flight_files(stem), horizon_y=700, target_range=10.0, search=True)
    assert s2["miss"]["lateral_m"] == pytest.approx(10.0 * s2["miss"]["dx_px"] / 1770, abs=0.01)
    assert s2["steering_cap_from"] == "inferred" and s2["steering_cap"] == 0.4


def test_score_plane_that_left_the_picture(tmp_path):
    stem = make_flight(tmp_path, track_until=40, left=True)
    s = sf.score(sf.flight_files(stem), horizon_y=700)
    assert s["landed"] is None and s["verdict"].startswith("left the picture (top)")
    assert s["followed"]["source"] == "not followed"


def test_score_all_table(tmp_path, capsys):
    make_flight(tmp_path)
    sys.argv = ["score_flight.py", "--all", str(tmp_path), "--horizon-y", "700", "--json", str(tmp_path / "s.json")]
    sf.main()
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("flight") and out[1].startswith("fly_120000")
    assert json.loads((tmp_path / "s.json").read_text())["landed"]["frame"] == 60


def test_touchdown_and_cap_helpers():
    pts = [(0, 100, 300), (3, 100, 500), (6, 100, 690), (9, 90, 760), (12, 80, 765)]
    assert sf.touchdown(pts, 700) == (9, 90, 760)
    assert sf.touchdown(pts[:2], 700) is None
    assert sf.inferred_cap([0.1, 0.25, 0.25, 0.25, -0.3, 0.0]) == 0.25
    assert sf.flight_files("a/fly_1_frames")["csv"] == Path("a/fly_1.csv")
    assert sf.flight_files("a/fly_1.mp4")["json"] == Path("a/fly_1.json")


# ---- 18 Nov 2026: picture darker than the lock, and the pink-cyan files in pick_config ----

def test_warns_when_the_picture_has_got_dark_for_the_lock():
    # fly_173127: brightness 101 on a lock made an hour earlier, the plane never found
    info, msg = light_check.check(AFTERNOON, [grey(100)], "config/detector_pinkblue_lamps.json")
    assert msg.startswith("WARNING: the picture is dark") and "record.py check" in msg
    info, msg = light_check.check(EVENING, [grey(100)], "config/detector_artificial.json")
    assert info["match"] is True and "picture is dark" in msg
    # bright enough: no warning, and the pink-cyan file is named as such
    info, msg = light_check.check(AFTERNOON, [grey(140)], "config/detector_pinkblue_evening.json")
    assert msg is None and "pink-cyan file" in light_check.describe(info)
    # the low-light file is meant for a dark picture
    low = {"gain": 2.6, "awb_gains": [2.0, 1.8]}
    assert light_check.check(low, [grey(90)], "config/detector_lowlight.json")[1] is None


def test_pick_config_compares_the_pink_cyan_files_by_default():
    pytest.importorskip("vision.detector")
    sys.path.insert(0, str(REPO))
    import pick_config
    assert set(pick_config.candidates("pinkcyan")) == {"pinkblue", "pinkblue_lamps", "pinkblue_evening"}
    assert set(pick_config.candidates("pinkgreen")) == set(light_check.CONFIGS)
    assert "foo" in pick_config.candidates("pinkcyan", ["config/detector_foo.json"])
    for path in pick_config.candidates("pinkcyan").values():
        assert (REPO / path).exists()
    rows = [("pinkblue", "a", 0, 10), ("pinkblue_lamps", "b", 0, 10), ("pinkblue_evening", "c", 0, 10)]
    # a tie: the lamps file for "daylight" (hall lamps + windows), the evening file under evening lamps
    assert sorted(rows, key=pick_config.rank_key("daylight", "pinkcyan"))[0][0] == "pinkblue_lamps"
    assert sorted(rows, key=pick_config.rank_key("artificial", "pinkcyan"))[0][0] == "pinkblue_evening"
    # the counts come first: no false planes, then most plane frames found
    rows2 = [("pinkblue_lamps", "b", 2, 12), ("pinkblue_evening", "c", 0, 9), ("pinkblue", "a", 0, 11)]
    assert sorted(rows2, key=pick_config.rank_key("daylight", "pinkcyan"))[0][0] == "pinkblue"
    assert pick_config.CHECKER.endswith("plane_checker_v7.hef")


def test_warns_when_the_light_fades_since_the_lock():
    # 19 Nov 2026: lock brightness ~148; flights at 147 were fine, at 140 and below the plane was lost
    locked = dict(AFTERNOON, brightness=148.0)
    assert light_check.check(locked, [grey(147)], "config/detector_pinkblue_lamps.json")[1] is None
    info, msg = light_check.check(locked, [grey(137)], "config/detector_pinkblue_lamps.json")
    assert msg.startswith("WARNING: the picture is 7% darker than when the camera was locked") and "148 -> 137" in msg
    assert info["lock_brightness"] == 148.0
    # without a measured lock (older camera.json) there is no fading check
    assert light_check.check(AFTERNOON, [grey(137)], "config/detector_pinkblue_lamps.json")[1] is None


def test_fly_has_a_flight_time_flag():
    import subprocess
    out = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--flight-s" in out.stdout and "sequence.flight_s" in out.stdout


# ---- --auto-gain (pi/light_check.py AutoGain) ----------------------------------------------------

class FakeCamera:
    """A picture whose brightness follows gain ** 0.58, as the Pi camera's did; a new gain shows 9 frames
    after it is set (both measured on the Pi, 20 Nov 2026)."""

    def __init__(self, level, gain):
        self.level, self.gain0, self.gain, self.calls = level, gain, gain, []
        self.n, self.pending = 0, None

    def set_gain(self, g):
        self.calls.append(g)
        self.pending = (self.n + 9, g)

    def frame(self):
        if self.pending and self.n >= self.pending[0]:
            self.gain, self.pending = self.pending[1], None
        self.n += 1
        return grey(min(255, int(round(self.level * (self.gain / self.gain0) ** 0.58))))


def run_auto_gain(level, settings, n=40, **kw):
    cam = FakeCamera(level, settings["gain"])
    ag = light_check.AutoGain(settings, cam.set_gain, **kw)
    lines = sum((ag.add(i, cam.frame()) for i in range(n)), [])
    return ag, cam, lines


def test_auto_gain_brings_a_faded_picture_back_to_the_lock_brightness():
    # 20 Nov 2026 evening: lock 143 at gain 4.37, picture faded to 127
    settings = {"gain": 4.37, "awb_gains": [1.841, 2.046], "brightness": 143.0}
    ag, cam, lines = run_auto_gain(127, settings)
    assert cam.calls == [pytest.approx(4.37 * (143 / 127) ** (1 / 0.58), abs=0.01)]
    assert settings["gain"] == cam.calls[0] and settings["awb_gains"] == [1.841, 2.046]   # colours untouched
    assert ag.done and ag.info["picture_before"] == 127 and abs(ag.info["picture_after"] - 143) <= 2
    assert len(lines) == 1 and "gain 4.37 -> 5.36" in lines[0] and "WARNING" not in lines[0]


def test_auto_gain_leaves_a_picture_that_is_already_right():
    settings = {"gain": 4.37, "awb_gains": [1.841, 2.046], "brightness": 143.0}
    ag, cam, lines = run_auto_gain(141, settings)
    assert cam.calls == [] and settings["gain"] == 4.37
    assert lines == ["Auto gain: picture 141, target 143: gain 4.37 kept."]


def test_auto_gain_is_limited_and_warns_when_it_cannot_reach_the_target():
    settings = {"gain": 4.0, "awb_gains": [1.8, 2.0], "brightness": 150.0}
    ag, cam, lines = run_auto_gain(60, settings)
    assert cam.calls == [6.0]                                  # at most 1.5x
    assert any(l.startswith("WARNING: auto gain could not reach") and "gain limit" in l for l in lines)


def test_auto_gain_never_cuts_a_high_lock_gain_on_a_dark_picture():
    # 25 Nov 2026, fly_183515: lamps, locked at gain 14.86 (record.py allows 16); the old cap of 12
    # cut it to 12 although the picture was already too dark (140 -> 118)
    settings = {"gain": 14.86, "awb_gains": [1.223, 3.592], "brightness": 140.0}
    ag, cam, lines = run_auto_gain(135, settings)
    assert cam.calls and cam.calls[0] >= 14.86 and cam.calls[0] <= 16.0
    assert ag.info["picture_after"] >= 135


def test_auto_gain_cap_is_record_py_max_gain():
    sys.path.insert(0, str(REPO / "pi"))
    import record
    ag = light_check.AutoGain({"gain": 12.0, "awb_gains": [1.2, 3.6], "brightness": 150.0}, lambda g: None)
    assert ag.gain_max == record.MAX_GAIN
    assert ag.new_gain(60.0) == record.MAX_GAIN            # 1.5x of 12 = 18, held at 16
    # a lock gain above the cap is kept, not cut, when the picture is dark
    high = light_check.AutoGain({"gain": 17.0, "awb_gains": [1.2, 3.6], "brightness": 150.0}, lambda g: None)
    assert high.new_gain(100.0) == 17.0


def test_auto_gain_is_off_without_a_locked_brightness():
    ag = light_check.AutoGain({"gain": 4.0, "awb_gains": [1.8, 2.0]}, lambda g: None)
    assert ag.done and "Auto gain off" in ag.start_msg and ag.add(5, grey(100)) == []


def test_fly_has_an_auto_gain_flag():
    import subprocess
    out = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--auto-gain" in out.stdout and "--no-auto-gain" in out.stdout
    assert "--no-verify" in out.stdout


def test_fly_defaults_to_checker_v7(monkeypatch):
    import importlib.util
    sys.path.insert(0, str(REPO / "pi"))
    import fly
    assert fly.CHECKER.endswith("plane_checker_v7")
    real = importlib.util.find_spec
    for hailo, ext in ((True, ".hef"), (False, ".onnx")):
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda name, *a: (object() if hailo else None) if name == "hailo_platform" else real(name, *a))
        monkeypatch.setattr(fly.Path, "exists", lambda self: True)
        assert fly.default_checker().endswith("plane_checker_v7" + ext)
    monkeypatch.setattr(fly.Path, "exists", lambda self: False)
    assert fly.default_checker() is None
