import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))

from record import (DEFAULT_SETTINGS, MAX_GAIN, analyse_pts, build_command,  # noqa: E402
                    next_name, parse_metadata, pts_text, suggest_settings)


def test_next_name_skips_used_numbers(tmp_path):
    assert next_name(tmp_path, "flight") == "flight01"
    for n in ("flight01.mp4", "flight02.mp4", "flight07.mp4", "static01.mp4", "flight03_pts.txt"):
        (tmp_path / n).write_text("")
    assert next_name(tmp_path, "flight") == "flight08"
    assert next_name(tmp_path, "static") == "static02"
    assert next_name(tmp_path, "empty") == "empty01"


def test_parse_metadata_list_and_concatenated():
    as_list = '[\n{"ExposureTime": 100},\n{"ExposureTime": 200}\n]'
    as_stream = '{"ExposureTime": 100}\n{"ExposureTime": 200}\n'
    for text in (as_list, as_stream):
        assert [m["ExposureTime"] for m in parse_metadata(text)] == [100, 200]


def test_suggest_settings_caps_shutter_and_keeps_brightness():
    meta = {"ExposureTime": 16000, "AnalogueGain": 2.0, "DigitalGain": 1.0,
            "ColourGains": [1.91234, 1.55555]}
    s = suggest_settings(meta, DEFAULT_SETTINGS, max_shutter_us=4000, focus_m=4)
    assert s["shutter_us"] == 4000
    assert s["gain"] == pytest.approx(8.0)          # 16000 x 2 = 4000 x 8
    assert s["awb_gains"] == [1.912, 1.556]
    assert s["lens_position"] == 0.25


def test_suggest_settings_short_exposure_untouched_and_gain_capped():
    s = suggest_settings({"ExposureTime": 2000, "AnalogueGain": 1.5}, DEFAULT_SETTINGS, 4000, 5)
    assert (s["shutter_us"], s["gain"]) == (2000, 1.5)
    dark = suggest_settings({"ExposureTime": 66000, "AnalogueGain": 8}, DEFAULT_SETTINGS, 4000, 5)
    assert dark["gain"] == MAX_GAIN


def test_build_command_locks_everything():
    cmd = build_command(DEFAULT_SETTINGS, "f.mp4", 15)
    joined = " ".join(cmd)
    for part in ("rpicam-vid", "-t 15000", "--width 2304", "--height 1296", "--framerate 30",
                 "--shutter 4000", "--gain 4.0", "--awbgains 1.8,1.6",
                 "--autofocus-mode manual", "--lens-position 0.2", "--codec libav",
                 "-o f.mp4"):
        assert part in joined
    assert "--save-pts" not in joined     # the Pi 5's libav encoder rejects it for mp4


def test_pts_text_round_trips_through_the_label_tools_reader():
    sys.path.insert(0, str(REPO / "tools"))
    from labels import load_timestamps
    text = pts_text([1000.0, 1033.3, 1066.7])
    assert text.startswith("# timecode format v2\n")
    assert analyse_pts(text, 30)[:2] == (3, 0)
    p = Path(__file__).parent / "_tmp_pts.txt"
    try:
        p.write_text(text)
        assert load_timestamps(p) == [0.0, 33.3, 66.7]
    finally:
        p.unlink()


def test_analyse_pts_counts_drops():
    good = "# timecode format v2\n" + "\n".join(f"{i * 33.333:.3f}" for i in range(30))
    assert analyse_pts(good, 30)[:2] == (30, 0)
    times = [i * 33.333 for i in range(30)]
    del times[10:12]                                 # two frames missing
    gappy = "# timecode format v2\n" + "\n".join(f"{t:.3f}" for t in times)
    frames, dropped, median = analyse_pts(gappy, 30)
    assert (frames, dropped) == (28, 2)
    assert median == pytest.approx(33.333, abs=0.01)
