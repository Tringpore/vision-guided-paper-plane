"""tools/pi_view.py --track: the tracker config built from the arguments
(no camera or ssh needed)."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import pi_view  # noqa: E402
from vision.detector import load_config  # noqa: E402


@pytest.fixture
def colour_file(tmp_path):
    """A colour file with its own tracker settings, which --raw-track must keep."""
    f = tmp_path / "detector_test.json"
    f.write_text(json.dumps({"tracker": {"motion_leash": 7, "search_scale": 0.5,
                                         "track_colours": {}}}))
    return f


def build(argv):
    p = pi_view.build_parser()
    return pi_view.tracker_config(p.parse_args(argv), p)


def test_track_uses_flight_settings_by_default(colour_file):
    cfg, line = build(["--track", str(colour_file)])
    tr = cfg["tracker"]
    assert tr["verify_weights"].endswith("plane_checker_v7.onnx")
    assert Path(tr["verify_weights"]).exists()
    assert tr["motion_leash"] == 60
    assert tr["verify_motion"] is True
    assert tr["static_mask_s"] == 1
    assert tr["search_scale"] == 0.25
    assert tr["relax_tracking"] and tr["colour_rescue"] and tr["bank_pairs"] and tr["width_hold"]
    assert tr["full_size_below"] == 120
    assert "flight settings" in line and "plane_checker_v7.onnx" in line


def test_flight_settings_switch_same_as_default(colour_file):
    assert build(["--track", str(colour_file), "--flight-settings"])[0] == \
        build(["--track", str(colour_file)])[0]


def test_flags_given_win_over_flight_defaults(colour_file):
    cfg, _ = build(["--track", str(colour_file), "--motion-leash", "20", "--motion-colour", "30",
                    "--verify", "other.onnx"])
    tr = cfg["tracker"]
    assert tr["motion_leash"] == 20
    assert tr["motion_colour_px"] == 30
    assert tr["verify_weights"] == "other.onnx"
    assert tr["search_scale"] == 0.25          # the rest still filled in


def test_flags_given_at_zero_turn_flight_settings_off(colour_file):
    """--static-mask 0 used to be taken as 'not given', so the flight's 1 s came back
    and a plane sitting still in the view was never tracked."""
    cfg, line = build(["--track", str(colour_file), "--static-mask", "0", "--motion-leash", "0",
                       "--search-scale", "0", "--full-size-below", "0"])
    tr = cfg["tracker"]
    assert tr["static_mask_s"] == 0 and "static-mask" not in line
    assert tr["motion_leash"] == 0          # not the flight's 60, nor the colour file's 7
    assert tr["search_scale"] == 0 and tr["full_size_below"] == 0
    assert tr["verify_weights"].endswith("plane_checker_v7.onnx")      # the rest still filled in
    assert tr["bank_pairs"] and tr["width_hold"]


@pytest.mark.parametrize("off", ["none", ""])
def test_verify_none_runs_without_the_checker(colour_file, off):
    cfg, line = build(["--track", str(colour_file), "--verify", off])
    tr = cfg["tracker"]
    assert "verify_weights" not in tr and not tr.get("verify_motion")
    assert "no checker" in line
    assert tr["static_mask_s"] == 1          # the other flight settings stay


def test_raw_track_keeps_colour_file_settings(colour_file):
    cfg, line = build(["--track", str(colour_file), "--raw-track"])
    tr = cfg["tracker"]
    assert tr["motion_leash"] == 7
    assert tr["search_scale"] == 0.5
    assert tr == load_config(colour_file)["tracker"]     # nothing added
    assert "raw-track" in line and "no checker" in line


def test_raw_track_and_flight_settings_exclusive(colour_file):
    with pytest.raises(SystemExit):
        build(["--track", str(colour_file), "--raw-track", "--flight-settings"])


def test_missing_colour_file_stops(tmp_path):
    with pytest.raises(SystemExit):
        build(["--track", str(tmp_path / "nope.json")])
