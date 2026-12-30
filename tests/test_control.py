import copy
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from control.controller import (DEFAULTS, Command, FlightPlan, Guidance, Outputs,  # noqa: E402
                                load_control_config)
from control.dac import FULL_SCALE_CODE, FULL_SCALE_V, MAX_CODE, MAX_V, DryRunDAC, volts_to_code  # noqa: E402
from vision.tracker import COASTING, SEARCHING, TRACKING, TrackState  # noqa: E402

CX, CY = DEFAULTS["camera"]["width"] / 2, DEFAULTS["camera"]["height"] / 2


def cfg():
    """DEFAULTS without the connect pulse (its own test turns it on)."""
    c = copy.deepcopy(DEFAULTS)
    c["sequence"]["connect_pulse_s"] = 0.0
    return c


def state(x=CX, y=CY, vx=0.0, vy=0.0, width=100.0, status=TRACKING):
    return TrackState(status, x=x, y=y, vx=vx, vy=vy, width=width, cue="colour")


# ---- DAC ----

def test_volts_to_code_scale_and_cap():
    assert volts_to_code(0) == 0
    assert volts_to_code(-1) == 0
    assert volts_to_code(2.5) == round(FULL_SCALE_CODE / 2)
    assert MAX_CODE == 21626
    assert volts_to_code(MAX_V) == MAX_CODE
    assert volts_to_code(5.0) == MAX_CODE          # never above 3.3 V, whatever is asked
    assert MAX_CODE * FULL_SCALE_V / FULL_SCALE_CODE == pytest.approx(3.3, abs=1e-3)


def test_dry_run_dac_remembers_writes():
    dac = DryRunDAC()
    assert dac.volts == {0: None, 1: None}
    assert dac.set_volts(1, 1.0) == volts_to_code(1.0)
    dac.set_volts(0, 9.0)
    assert dac.volts[1] == pytest.approx(1.0, abs=1e-3)
    assert dac.volts[0] == pytest.approx(MAX_V, abs=1e-3)
    assert dac.writes == 2


# ---- outputs ----

def test_outputs_volts_mapping():
    c = cfg()
    c["outputs"]["steering_sign"] = 1                   # the mapping itself (the venue uses -1)
    out = Outputs(c, DryRunDAC())
    assert out.volts(Command(0.0, 0.0, "x")) == pytest.approx((3.3, 1.65))   # throttle reversed: off = 3.3 V
    assert out.volts(Command(1.0, 0.0, "x")) == pytest.approx((0.0, 1.65))
    assert out.volts(Command(0.5, 0.5, "x")) == pytest.approx((1.65, 1.65 + 0.825))
    assert out.volts(Command(0.5, -1.0, "x"))[1] == pytest.approx(0.0)


def test_outputs_steering_sign_flips_and_clips():
    c = cfg()
    c["outputs"]["steering_sign"] = -1
    out = Outputs(c, DryRunDAC())
    assert out.volts(Command(0.0, 0.5, "x"))[1] == pytest.approx(1.65 - 0.825)
    c["outputs"]["steering_gain"] = 3.0
    out = Outputs(c, DryRunDAC())
    assert out.volts(Command(0.0, 0.9, "x"))[1] == pytest.approx(0.0)       # clipped at full deflection
    assert out.volts(Command(0.0, -0.9, "x"))[1] == pytest.approx(3.3)


def test_outputs_send_uses_channels_and_safe_is_zero_and_centred():
    dac = DryRunDAC()
    c = cfg()
    c["outputs"]["steering_sign"] = 1
    out = Outputs(c, dac)
    out.send(Command(1.0, 0.5, "x"))
    assert dac.volts[0] == pytest.approx(0.0, abs=1e-3)        # throttle channel (full = 0 V)
    assert dac.volts[1] == pytest.approx(2.475, abs=1e-3)      # steering channel
    out.safe()
    assert dac.volts[0] == pytest.approx(3.3, abs=1e-3)        # off
    assert dac.volts[1] == pytest.approx(1.65, abs=1e-3)


# ---- flight plan ----

def test_flight_plan_phases_at_configured_times():
    c = cfg()
    c["sequence"]["connect_pulse_s"] = 0.0                        # no connect pulse
    plan = FlightPlan(c)
    calls = []
    plan.on_release = lambda: calls.append(1)
    s, tgt = state(), (CX, CY)
    t0 = 100.0                                   # any clock
    seen = {}
    for i in range(0, 1000):
        t = i * 0.01
        cmd = plan.step(s, t0 + t, tgt)
        seen.setdefault(cmd.phase, t)
        if cmd.phase == "arm":
            assert cmd.throttle == 0.0
        if cmd.phase == "spinup":
            assert cmd.throttle == DEFAULTS["sequence"]["launch_throttle"]
            assert cmd.steering == 0.0
        if cmd.phase == "done":
            assert (cmd.throttle, cmd.steering) == (0.0, 0.0)
    assert seen["arm"] == 0.0
    assert seen["spinup"] == pytest.approx(1.0)
    assert seen["guide"] == pytest.approx(3.5)
    assert seen["done"] == pytest.approx(3.5 + 4.5)               # flight_s after release
    assert calls == [1]



def test_connect_pulse_comes_first_and_shifts_the_rest():
    c = cfg()
    c["sequence"].update(connect_pulse_s=1.0, connect_wait_s=3.0)
    plan = FlightPlan(c)
    s, tgt = state(), (CX, CY)
    seen, thr = {}, {}
    for i in range(0, 1400):
        t = i * 0.01
        cmd = plan.step(s, t, tgt)
        seen.setdefault(cmd.phase, t)
        thr[round(t, 2)] = cmd.throttle
    assert seen["connect"] == 0.0
    assert thr[0.5] == 0.0 and thr[1.5] == 1.0 and thr[2.5] == 0.0 and thr[4.9] == 0.0   # off, full, off
    assert seen["arm"] == pytest.approx(5.0)
    assert seen["spinup"] == pytest.approx(6.0)
    assert seen["guide"] == pytest.approx(8.5)
    assert seen["done"] == pytest.approx(8.5 + 4.5)



def runway_plan(**seq):
    c = cfg()
    c["camera"]["horizon_y"] = None             # these floors are drawn about the picture's centre row
    c["sequence"].update(launch="runway", **seq)
    return FlightPlan(c)


def test_runway_rolls_full_and_centred_then_stops_if_it_never_lifts_off():
    plan = runway_plan()
    calls = []
    plan.on_release = lambda: calls.append(1)
    s, tgt = state(x=CX + 200, y=CY + 300), (CX, CY)          # sits still: never seen lifting off
    seen = {}
    for i in range(0, 1000):
        t = i * 0.01
        cmd = plan.step(s, t, tgt)
        seen.setdefault(cmd.phase, t)
        if cmd.phase == "roll":
            assert (cmd.throttle, cmd.steering) == (1.0, 0.0)   # far right of the line: still centred
    assert "spinup" not in seen
    assert seen["roll"] == pytest.approx(1.0)                   # motors on right after arming
    assert "guide" not in seen                                  # never guided on the floor
    assert seen["done"] == pytest.approx(1.0 + 1.5)             # roll_max_s: motors off
    cmd = plan.step(state(y=CY - 400), 2.6, tgt)                # even if it then looks lifted off
    assert (cmd.phase, cmd.throttle, cmd.steering) == ("done", 0.0, 0.0) and "no lift-off" in cmd.note
    assert calls == [1]
    assert plan.guidance.start_range == DEFAULTS["plane"]["runway_range_m"]


def test_runway_guides_once_the_plane_lifts_off():
    plan = runway_plan()
    tgt = (CX, CY)
    y0, w0 = CY + 300, 40.0
    plan.step(state(y=y0, width=w0), 0.0, tgt)                  # arming: sitting on the floor
    # rolling away along the floor: smaller, and higher in the picture - but on the floor
    for i, t in enumerate((1.0, 1.2, 1.4)):
        w = w0 * (1 - 0.1 * (i + 1))
        floor_y = CY + (y0 - CY) * w / w0
        assert plan.step(state(y=floor_y, width=w), t, tgt).phase == "roll"
    w = 28.0
    floor_y = CY + (y0 - CY) * w / w0
    assert plan.step(state(y=floor_y - 0.4 * w, width=w), 1.6, tgt).phase == "roll"   # not high enough
    assert plan.step(state(y=floor_y - 0.6 * w, width=w), 1.7, tgt).phase == "guide"  # lifted off


def test_runway_waits_roll_min_s_and_ignores_a_lost_track():
    plan = runway_plan()
    tgt = (CX, CY)
    plan.step(state(y=CY + 300, width=40.0), 0.0, tgt)
    high = state(y=CY, width=40.0)                              # looks well off the floor
    assert plan.step(high, 1.1, tgt).phase == "roll"            # before roll_min_s
    assert plan.step(TrackState(SEARCHING), 1.4, tgt).phase == "roll"
    assert plan.step(high, 1.4, tgt).phase == "guide"


def test_run_timer_cuts_even_if_flight_not_over():
    c = cfg()
    c["sequence"].update(flight_s=100.0, connect_pulse_s=0.0)
    plan = FlightPlan(c)
    s, tgt = state(), (CX, CY)
    plan.step(s, 0.0, tgt)
    assert plan.step(s, 1.0 + 7.9, tgt).phase == "guide"
    cmd = plan.step(s, 1.0 + 8.0, tgt)                             # max_run_s since spin-up
    assert (cmd.phase, cmd.throttle, cmd.steering) == ("done", 0.0, 0.0)
    assert "run timer" in cmd.note


def test_plane_lost_cuts_to_lost_throttle_and_no_target_holds_trim_centred():
    trim = DEFAULTS["guidance"]["trim_throttle"]
    plan = FlightPlan(cfg())
    plan.step(state(), 0.0, (CX, CY))
    cmd = plan.step(TrackState(SEARCHING), 4.0, (CX, CY))
    assert (cmd.phase, cmd.throttle, cmd.steering) == ("guide", DEFAULTS["guidance"]["lost_throttle"], 0.0)
    assert DEFAULTS["guidance"]["lost_throttle"] == 0.0 and "plane lost" in cmd.note
    cmd = plan.step(state(x=CX + 300), 4.1, None)
    assert (cmd.phase, cmd.throttle, cmd.steering) == ("guide", trim, 0.0)
    assert "no target" in cmd.note


# ---- guidance ----

def test_plane_right_of_target_steers_positive():
    g = Guidance(cfg())
    thr, steer, e = g.command(state(x=CX + 200), (CX, CY))
    assert e["ye"] > 0
    assert steer > 0                       # right motor faster -> turns left, back to the line
    thr, steer, e = g.command(state(x=CX - 200), (CX, CY))
    assert e["ye"] < 0 and steer < 0


def test_plane_above_line_throttles_down_but_not_below_min():
    c = cfg()
    gd = c["guidance"]
    g = Guidance(c)
    thr, steer, e = g.command(state(y=CY - 20), (CX, CY))
    assert e["ze"] > 0
    assert gd["min_throttle"] <= thr < gd["trim_throttle"]
    thr, _, _ = g.command(state(y=CY - 600), (CX, CY))
    assert thr == gd["min_throttle"]
    thr, _, _ = g.command(state(y=CY + 100), (CX, CY))          # below the line: more throttle
    assert thr > gd["trim_throttle"]


def test_on_the_line_gives_trim_and_no_steering():
    g = Guidance(cfg())
    thr, steer, e = g.command(state(x=CX + 50, y=CY - 30), (CX + 50, CY - 30))
    assert thr == pytest.approx(DEFAULTS["guidance"]["trim_throttle"])
    assert steer == pytest.approx(0.0)


def test_latency_projects_forward_with_velocity():
    g = Guidance(cfg())
    e = g.errors(state(x=CX, vx=1000.0), (CX, CY))
    assert e["ye"] > 0                                  # will be right of the line when the command acts



def test_flying_straight_away_off_the_line_is_drifting():
    g = Guidance(cfg())
    off = state(x=CX, vx=0.0)                                   # angle not changing
    tgt = (CX + 100, CY)                                        # line to the right of the plane
    assert g.errors(off, tgt)["ye_rate"] == pytest.approx(0.0)  # before release: no range rate
    e = g.errors(off, tgt, 0.5)
    assert e["ye"] < 0 and e["ye_rate"] < 0                      # left of the line, and getting further


def test_range_from_width_clamped():
    c = cfg()
    g = Guidance(c)
    f, span = c["camera"]["focal_px"], c["plane"]["span_m"]
    assert g.range_m(state(width=100)) == pytest.approx(f * span / 100)
    assert g.range_m(state(width=1e6)) == c["plane"]["min_range_m"]
    assert g.range_m(state(width=1)) == c["plane"]["max_range_m"]
    assert g.range_m(TrackState(TRACKING, x=0, y=0, vx=0, vy=0)) == c["plane"]["max_range_m"]  # no width


def test_range_capped_by_time_since_release():
    c = cfg()
    p = c["plane"]
    g = Guidance(c)
    far = state(width=2)                                       # width says ~max range
    assert g.range_m(far, 0.0) == pytest.approx(p["release_range_m"])
    assert g.range_m(far, -1.0) == pytest.approx(p["release_range_m"])
    assert g.range_m(far, 0.5) == pytest.approx(p["release_range_m"] + p["max_speed_mps"] * 0.5)
    assert g.range_m(state(width=100), 10.0) == pytest.approx(g.range_m(state(width=100)))
    assert g.errors(far, (CX, CY), 0.25)["range"] == pytest.approx(3.0)


def test_flight_plan_passes_time_since_release():
    plan = FlightPlan(cfg())
    plan.step(state(), 0.0, (CX, CY))
    cmd = plan.step(state(width=2), 3.5 + 0.25, (CX, CY))
    assert cmd.errors["range"] == pytest.approx(1.0 + 8.0 * 0.25)


def test_config_file_matches_defaults():
    on_disk = load_control_config(REPO / "config" / "control.json")
    assert on_disk == DEFAULTS


# ---- the whole script, dry run on a synthetic clip ----

def test_fly_dry_run_on_synthetic_clip(tmp_path):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    rng = np.random.default_rng(0)
    for i in range(60):                                         # 2 s
        img = rng.integers(80, 110, (240, 320, 3), dtype=np.uint8)
        cv2.rectangle(img, (40 + 3 * i, 120), (70 + 3 * i, 128), (60, 60, 60), -1)
        vw.write(img)
    vw.release()
    control = load_control_config()
    control["sequence"].update(connect_pulse_s=0.0, arm_s=0.2, spinup_s=0.3, flight_s=0.5, max_run_s=2.0)
    ctl = tmp_path / "control.json"
    ctl.write_text(json.dumps(control))
    log = tmp_path / "fly.csv"
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip),
                        "--target-px", "160,120", "--control", str(ctl), "--log", str(log)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "DRY RUN" in r.stdout and "RELEASE" in r.stdout
    rows = list(csv.DictReader(open(log)))
    assert len(rows) == 60
    phases = [row["phase"] for row in rows]
    assert phases[0] == "arm" and "spinup" in phases and "guide" in phases
    assert phases[-1] == "done"
    assert float(rows[-1]["throttle"]) == 0.0


def test_plane_configs_extend_control_json(tmp_path):
    base = load_control_config(REPO / "config" / "control.json")
    for name, span in (("control_stock.json", 0.25), ("control_custom.json", 0.60)):
        c = load_control_config(REPO / "config" / name)
        assert c["plane"]["span_m"] == span
        assert c["outputs"] == base["outputs"] and c["sequence"] == base["sequence"]
    (tmp_path / "control.json").write_text(json.dumps({"guidance": {"kp_y": 9.0}}))
    (tmp_path / "plane.json").write_text(json.dumps({"_extends": "control.json", "plane": {"span_m": 1.0}}))
    c = load_control_config(tmp_path / "plane.json")
    assert (c["guidance"]["kp_y"], c["plane"]["span_m"]) == (9.0, 1.0)
    assert c["guidance"]["kd_y"] == DEFAULTS["guidance"]["kd_y"]


def test_fly_save_video_refuses_replays_and_logs_camera_time(tmp_path):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(10):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--save-video"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "only for the live camera" in r.stderr
    log = tmp_path / "fly.csv"
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip),
                        "--target-px", "160,120", "--seconds", "0.3", "--log", str(log)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(open(log)))
    assert float(rows[0]["cam_ms"]) == 0.0 and abs(float(rows[3]["cam_ms"]) - 100.0) < 1


def test_a_prediction_that_left_the_picture_is_not_chased():
    # fly_202516: the plane rolled out on the left; guidance steered full
    # stick at a coasting position off the picture, and it flipped.
    plan = FlightPlan(cfg())
    plan.step(state(), 0.0, (CX, CY))
    gone = state(x=-150.0, y=CY, vx=-900.0, status=COASTING)
    cmd = plan.step(gone, 4.0, (CX, CY))
    assert (cmd.phase, cmd.throttle, cmd.steering) == ("guide", 0.0, 0.0) and "left the picture" in cmd.note
    inside = state(x=40.0, y=CY, status=COASTING)                   # coasting, still in view: guided
    assert plan.step(inside, 4.1, (CX, CY)).steering != 0.0


def test_guidance_steering_is_capped_at_max_steering():
    plan = FlightPlan(cfg())
    plan.step(state(), 0.0, (CX, CY))
    far = state(x=CX + 1000, vx=2000.0)                             # huge error: would be full stick
    cmd = plan.step(far, 4.0, (CX, CY))
    assert abs(cmd.steering) == pytest.approx(DEFAULTS["guidance"]["max_steering"])
    c = cfg()
    c["guidance"]["max_steering"] = 1.0
    plan = FlightPlan(c)
    plan.step(state(), 0.0, (CX, CY))
    assert abs(plan.step(far, 4.0, (CX, CY)).steering) == pytest.approx(1.0)


def test_motor_scales_trim_one_side_and_leave_safe_alone():
    c = cfg()
    c["outputs"].update(right_motor_scale=0.75)
    out = Outputs(c, DryRunDAC())
    # full throttle, centred: left 1.0, right 0.75 -> throttle 0.875, steering -0.25 (left faster)
    assert out.motor_trim(Command(1.0, 0.0, "roll")) == pytest.approx((0.875, -0.25))
    # steering keeps working on top: +0.4 = right faster than left
    thr, du = out.motor_trim(Command(0.8, 0.4, "roll"))
    left, right = thr - du / 2, thr + du / 2
    assert left == pytest.approx(0.6) and right == pytest.approx(1.0 * 0.75)
    assert out.volts(Command(0.0, 0.0, "safe")) == pytest.approx(Outputs(cfg(), DryRunDAC()).volts(Command(0.0, 0.0, "safe")))
    plain = cfg()                                                    # 1.0 / 1.0: unchanged
    assert Outputs(plain, DryRunDAC()).motor_trim(Command(0.7, -0.3, "x")) == (0.7, -0.3)


def test_runway_roll_stops_when_the_plane_rolls_out_of_the_picture():
    plan = runway_plan(roll_max_s=5.0)
    tgt = (CX, CY)
    plan.step(state(y=CY + 300, width=40.0), 0.0, tgt)
    assert plan.step(state(x=200.0, y=CY + 250, width=30.0), 1.5, tgt).phase == "roll"
    assert plan.step(TrackState(SEARCHING), 1.6, tgt).phase == "roll"        # a brief loss: keeps rolling
    gone = state(x=-60.0, y=CY + 250, width=30.0, status=COASTING)
    cmd = plan.step(gone, 1.7, tgt)
    assert (cmd.phase, cmd.throttle, cmd.steering) == ("done", 0.0, 0.0) and "out of the picture" in cmd.note
    assert plan.step(state(), 1.8, tgt).phase == "done"                      # stays off


def test_runway_takes_the_floor_from_the_roll_if_not_seen_while_arming():
    # fly_204020: too close to be seen while arming -> no floor reference ->
    # lift-off never detected, motors cut in mid-air at roll_max_s.
    plan = runway_plan(roll_max_s=4.0)
    tgt = (CX, CY)
    plan.step(TrackState(SEARCHING), 0.0, tgt)                              # arming: not seen
    y0, w0 = CY + 300, 40.0
    assert plan.step(state(y=y0, width=w0), 1.3, tgt).phase == "roll"       # first sighting: on the floor
    w = 28.0
    floor_y = CY + (y0 - CY) * w / w0
    assert plan.step(state(y=floor_y - 0.6 * w, width=w), 2.0, tgt).phase == "guide"


def test_runway_lift_off_uses_horizon_y():
    # camera tilted up: the far floor line is below the picture centre
    horizon = CY + 50
    y0, w0, w = horizon + 300, 40.0, 20.0
    floor_y = horizon + (y0 - horizon) * w / w0                             # true floor at this range
    for h, lifted in ((None, False), (horizon, True)):
        c = cfg()
        c["sequence"].update(launch="runway")
        c["camera"]["horizon_y"] = h
        plan = FlightPlan(c)
        plan.step(state(y=y0, width=w0), 0.0, (CX, CY))
        cmd = plan.step(state(y=floor_y - 0.6 * w, width=w), 1.5, (CX, CY))   # 0.6 widths up: airborne
        assert (cmd.phase == "guide") == lifted


def test_rate_smoothing_damps_a_one_frame_jump_in_velocity():
    tgt = (CX, CY)
    steady, jump = state(x=CX + 20, vx=0.0), state(x=CX + 20, vx=100.0)
    raw = Guidance(cfg())
    raw.g["rate_smooth_s"] = 0.0
    smooth = Guidance(cfg())
    assert smooth.g["rate_smooth_s"] == DEFAULTS["guidance"]["rate_smooth_s"] > 0
    for g in (raw, smooth):
        g.command(steady, tgt, 1.0)
    du_raw = raw.command(jump, tgt, 1.0 + 1 / 30)[1] - raw.command(steady, tgt, 1.0)[1]
    s_before = smooth.command(steady, tgt, 1.0 + 1 / 30)[1]
    s_after = smooth.command(jump, tgt, 1.0 + 2 / 30)[1]
    assert 0 < s_after - s_before < 0.3 * du_raw            # a one-frame spike moves it far less
    for i in range(3, 40):                                  # a lasting change still gets through
        s_late = smooth.command(jump, tgt, 1.0 + i / 30)[1]
    assert s_late == pytest.approx(raw.command(jump, tgt, 9.0)[1], abs=0.02)


def test_fly_log_has_the_plane_width(tmp_path):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(10):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    log = tmp_path / "fly.csv"
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip),
                        "--target-px", "160,120", "--seconds", "0.2", "--log", str(log)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "width" in next(csv.DictReader(open(log)))


def test_range_on_motion_carries_on_from_the_last_measured_width():
    g = Guidance(cfg())
    span, f = DEFAULTS["plane"]["span_m"], DEFAULTS["camera"]["focal_px"]
    seen = TrackState(TRACKING, x=CX, y=CY, width=50.0, cue="colour")
    r0 = g.range_m(seen, 2.0)
    assert r0 == pytest.approx(f * span / 50.0)
    shrunk = TrackState(TRACKING, x=CX, y=CY, width=4.0, cue="motion")    # stale, shrinking filter width
    assert g.range_m(shrunk, 2.5) == pytest.approx(r0 + DEFAULTS["plane"]["cruise_speed_mps"] * 0.5)


def test_motor_trim_only_on_the_floor_roll_and_bench():
    # fly_210210: in the air the trim cancelled guidance's left turn
    c = cfg()
    c["outputs"].update(right_motor_scale=0.62)
    out = Outputs(c, DryRunDAC())
    assert out.motor_trim(Command(1.0, 0.4, "guide")) == (1.0, 0.4)          # air: as commanded
    assert out.motor_trim(Command(0.3, 0.0, "bench"))[1] < 0                  # dac_check: trimmed
    thr, du = out.motor_trim(Command(1.0, 0.0, "roll"))
    assert (thr - du / 2, thr + du / 2) == pytest.approx((1.0, 0.62))


def test_fly_min_throttle_flag_is_used(tmp_path):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(10):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
                        "--seconds", "0.2", "--min-throttle", "0.85", "--max-steering", "0.3",
                        "--log", str(tmp_path / "fly.csv")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "min throttle 0.85" in r.stdout and "max steering 0.3" in r.stdout


def throw_in_plan(**seq):
    c = cfg()
    c["sequence"].update(launch="throw_in", throw_in_settle_s=0.0)    # handover tests: no settle phase
    c["sequence"].update(**seq)
    return FlightPlan(c)


def test_throw_in_spins_at_80_until_the_plane_is_held_then_guides():
    plan = throw_in_plan()
    calls = []
    plan.on_release = lambda: calls.append(1)
    tgt, gone = (CX, CY), TrackState(SEARCHING)
    assert plan.step(gone, 0.0, tgt).phase == "arm"
    cmd = plan.step(gone, 1.0, tgt)                                   # motors on, nothing in view
    assert (cmd.phase, cmd.throttle, cmd.steering) == ("wait", 0.8, 0.0) and calls == [1]
    assert plan.step(gone, 2.0, tgt).phase == "wait"
    seen = state(x=CX + 300)
    assert plan.step(seen, 2.03, tgt).phase == "wait"                 # 1st frame held
    assert plan.step(gone, 2.07, tgt).phase == "wait"                 # a blip: count starts again
    assert plan.step(seen, 2.10, tgt).phase == "wait"
    assert plan.step(seen, 2.13, tgt).phase == "wait"
    cmd = plan.step(seen, 2.17, tgt)                                  # 3 frames in a row: guide
    assert cmd.phase == "guide" and cmd.steering != 0.0
    assert plan.step(seen, 2.17 + 4.5, tgt).phase == "done"           # flight_s after it entered


def test_throw_in_guided_flight_time_is_a_setting():
    # fly.py --flight-s: 20 Nov 2026 (fly_154628, fly_160112) the 4.5 s default ended
    # flights while the plane was still closing on the target
    plan = throw_in_plan(flight_s=6.5, max_run_s=20.0)
    tgt, gone, seen = (CX, CY), TrackState(SEARCHING), state(x=CX + 300)
    plan.step(gone, 0.0, tgt)
    plan.step(gone, 1.0, tgt)
    for t in (2.03, 2.07, 2.10):
        plan.step(seen, t, tgt)
    start = 2.13
    assert plan.step(seen, start, tgt).phase == "guide"
    assert plan.step(seen, start + 5.0, tgt).phase == "guide"         # past the old 4.5 s
    assert plan.step(seen, start + 6.5, tgt).phase == "done"


def test_throw_in_waits_for_a_plane_in_view_at_the_start_to_leave_first():
    plan = throw_in_plan()
    tgt, seen = (CX, CY), state()
    plan.step(seen, 0.0, tgt)
    for i in range(6):                                                # held in view: no guidance
        cmd = plan.step(seen, 1.0 + i / 30, tgt)
        assert cmd.phase == "wait" and "in view at start" in cmd.note
    plan.step(TrackState(SEARCHING), 1.3, tgt)                        # taken out of view
    for i in range(3):
        cmd = plan.step(seen, 1.4 + i / 30, tgt)
    assert cmd.phase == "guide"


def test_throw_in_cuts_the_motors_if_the_plane_never_comes():
    plan = throw_in_plan(throw_in_max_s=2.0)
    tgt, gone = (CX, CY), TrackState(SEARCHING)
    plan.step(gone, 0.0, tgt)
    assert plan.step(gone, 2.9, tgt).phase == "wait"
    cmd = plan.step(gone, 3.0, tgt)
    assert (cmd.phase, cmd.throttle) == ("done", 0.0) and "never entered" in cmd.note
    assert plan.step(state(), 3.1, tgt).phase == "done"


def test_runway_keep_straight_steering_is_off_by_default_and_capped():
    tgt = (CX, CY)
    right_of_line = state(x=CX + 400, y=CY + 250, vx=300.0, width=60.0)
    plan = runway_plan()
    plan.step(state(y=CY + 300, width=80.0), 0.0, tgt)
    cmd = plan.step(right_of_line, 1.5, tgt)
    assert (cmd.phase, cmd.steering) == ("roll", 0.0)                       # default: centred
    plan = runway_plan(roll_steering=0.15)
    plan.step(state(y=CY + 300, width=80.0), 0.0, tgt)
    cmd = plan.step(right_of_line, 1.5, tgt)
    assert cmd.phase == "roll" and cmd.throttle == 1.0
    assert cmd.steering == pytest.approx(0.15)                              # right of the line: turn left, capped
    assert plan.step(TrackState(SEARCHING), 1.6, tgt).steering == 0.0      # lost: centred
    plan = runway_plan(roll_steering=0.15)
    plan.step(state(y=CY + 300, width=80.0), 0.0, tgt)
    left_of_line = state(x=CX - 400, y=CY + 250, vx=-300.0, width=60.0)
    assert plan.step(left_of_line, 1.5, tgt).steering == pytest.approx(-0.15)   # left of it: turn right


def test_throw_in_can_wait_as_long_as_the_run_limit_allows():
    plan = throw_in_plan(throw_in_throttle=0.4, throw_in_max_s=600.0, max_run_s=600.0)
    tgt, gone = (CX, CY), TrackState(SEARCHING)
    plan.step(gone, 0.0, tgt)
    cmd = plan.step(gone, 120.0, tgt)                                 # two minutes, still waiting
    assert (cmd.phase, cmd.throttle) == ("wait", 0.4)
    for i in range(3):
        cmd = plan.step(state(), 121.0 + i / 30, tgt)
    assert cmd.phase == "guide"


def test_fly_max_run_flag_is_used(tmp_path):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(10):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
                        "--seconds", "0.2", "--max-run", "300", "--log", str(tmp_path / "fly.csv")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "run limit 300 s" in r.stdout


def test_throw_in_settles_straight_at_the_throw_throttle_before_guidance_steers():
    assert DEFAULTS["sequence"]["throw_in_settle_s"] == 0.5
    plan = throw_in_plan(throw_in_settle_s=0.5)
    tgt, gone, seen = (CX, CY), TrackState(SEARCHING), state(x=CX + 300, y=CY - 200)
    plan.step(gone, 0.0, tgt)
    plan.step(gone, 1.0, tgt)
    for i in range(3):                                                # handover at 2.0 + 2/30
        cmd = plan.step(seen, 2.0 + i / 30, tgt)
    assert (cmd.phase, cmd.throttle, cmd.steering) == ("settle", DEFAULTS["sequence"]["throw_in_throttle"], 0.0)
    assert plan.step(seen, 2.4, tgt).phase == "settle"
    cmd = plan.step(seen, 2.6, tgt)                                   # 0.5 s later: guidance steers
    assert cmd.phase == "guide" and cmd.steering != 0.0
    cmd = plan.step(gone, 2.7, tgt)                                   # lost: motors off as usual
    assert cmd.throttle == 0.0


def test_throw_in_settle_keeps_the_throw_throttle():
    """No power drop at the release: settle runs at throw_in_throttle (23 Nov 2026)."""
    plan = throw_in_plan(throw_in_settle_s=0.5, throw_in_throttle=0.8)
    tgt, gone, seen = (CX, CY), TrackState(SEARCHING), state(x=CX + 300)
    plan.step(gone, 0.0, tgt)
    plan.step(gone, 1.0, tgt)
    for i in range(3):
        cmd = plan.step(seen, 2.0 + i / 30, tgt)
    assert (cmd.phase, cmd.throttle, cmd.steering) == ("settle", 0.8, 0.0)


def test_motor_trim_applies_while_waiting_for_the_throw():
    c = cfg()
    c["outputs"].update(left_motor_scale=0.9)
    out = Outputs(c, DryRunDAC())
    thr, du = out.motor_trim(Command(0.67, 0.0, "wait"))
    assert (thr - du / 2, thr + du / 2) == pytest.approx((0.67 * 0.9, 0.67))     # left 90% of right
    assert out.motor_trim(Command(1.0, 0.0, "settle")) == (1.0, 0.0)              # not after the throw
    assert out.motor_trim(Command(1.0, 0.3, "guide")) == (1.0, 0.3)


# Tracker output after the handover in the 13 Nov 2026 throws (t, status, cue, x, y, width): the
# plane came down onto the floor; video: on the floor about 0.25 s after the end of each list.
FLY_163211 = [(3.50, "tracking", "colour", 1375.6, 528.4, 88.9), (3.60, "tracking", "colour", 1393.9, 596.3, 84.3),
              (3.67, "tracking", "colour", 1402.5, 636.7, 81.6), (3.73, "tracking", "colour", 1412.6, 672.1, 74.6),
              (3.77, "tracking", "motion", 1417.5, 689.1, 72.5), (3.80, "tracking", "colour", 1420.4, 702.5, 73.3),
              (3.83, "coasting", "none", 1424.5, 718.7, 71.6), (3.87, "coasting", "none", 1428.5, 734.8, 69.9)]
FLY_163357 = [(3.96, "tracking", "colour", 1446.8, 416.8, 90.0), (4.10, "tracking", "colour", 1492.4, 520.4, 89.7),
              (4.23, "tracking", "colour", 1530.4, 608.8, 85.9), (4.33, "tracking", "motion", 1536.7, 658.1, 71.0),
              (4.40, "tracking", "motion", 1552.5, 675.0, 66.1), (4.43, "tracking", "colour", 1564.0, 681.6, 59.1),
              (4.46, "coasting", "none", 1572.4, 691.2, 56.0), (4.50, "coasting", "none", 1580.8, 700.8, 53.0),
              (4.57, "tracking", "colour", 1578.3, 697.5, 74.1), (4.63, "tracking", "motion", 1579.3, 696.5, 74.2)]


def throw_in_after_handover(rows, horizon_y=695.0):
    plan = throw_in_plan(throw_in_settle_s=0.5)
    plan.cfg["camera"]["horizon_y"] = horizon_y
    tgt, gone = (1156.0, 562.0), TrackState(SEARCHING)
    plan.step(gone, 0.0, tgt)
    plan.step(gone, 1.0, tgt)
    first = rows[0]
    for i in range(3):                                                # held 3 frames: handover
        plan.step(TrackState(TRACKING, x=first[3], y=first[4] - 60 + 20 * i, vx=0.0, vy=0.0, width=first[5],
                             cue="colour"), first[0] - 0.1 + i / 30, tgt)
    return plan, tgt, [plan.step(TrackState(st, x=x, y=y, vx=0.0, vy=0.0, width=w, cue=cue), t, tgt)
                       for t, st, cue, x, y, w in rows]


# 20 Nov 2026 fly_152956: the tracker lost the far, banked plane and its prediction
# (coasting) drifted down to the floor line while the plane flew on beside the
# target; it was seen again at 5.93 s, 35 px from the target at 6.03-6.13 s.
FLY_152956 = [(5.67, "coasting", "none", 1230.7, 635.4, 15.3), (5.70, "coasting", "none", 1233.7, 645.7, 15.3),
              (5.73, "coasting", "none", 1236.8, 656.0, 15.3), (5.76, "coasting", "none", 1239.8, 666.4, 15.3),
              (5.80, "coasting", "none", 1242.8, 676.7, 15.3), (5.83, "coasting", "none", 1245.9, 687.0, 15.3),
              (5.87, "coasting", "none", 1248.9, 697.4, 15.3), (5.90, "coasting", "none", 1252.0, 707.7, 15.3),
              (5.93, "tracking", "colour", 1195.5, 591.5, 30.0), (5.96, "tracking", "motion", 1192.2, 588.5, 30.0),
              (6.00, "tracking", "colour", 1185.4, 583.5, 29.0), (6.03, "tracking", "colour", 1179.2, 578.5, 29.7),
              (6.07, "tracking", "colour", 1173.6, 572.9, 30.2), (6.10, "tracking", "colour", 1166.8, 568.2, 30.8),
              (6.13, "tracking", "colour", 1158.5, 564.5, 29.3)]


# FLY_163357: seen at the floor line at 4.43 s, then predicted at 4.46 / 4.50 s
# (those no longer count), seen there again at 4.57 s -> landed then.
@pytest.mark.parametrize("rows, landed_at", [(FLY_163211, 3.80), (FLY_163357, 4.57)])
def test_throw_in_cuts_the_motors_once_the_plane_is_on_the_floor(rows, landed_at):
    _, _, cmds = throw_in_after_handover(rows)
    done = [r[0] for r, c in zip(rows, cmds) if c.phase == "done"]
    assert done and done[0] == landed_at, [(r[0], c.phase, c.note) for r, c in zip(rows, cmds)]
    assert all(c.throttle == 0.0 for r, c in zip(rows, cmds) if r[0] >= landed_at)
    assert "landed" in cmds[-1].note


def test_throw_in_landed_check_is_off_without_a_horizon():
    _, _, cmds = throw_in_after_handover(FLY_163357, horizon_y=None)
    assert all(c.phase != "done" for c in cmds)                       # as before: guided on the floor


def test_a_prediction_at_the_floor_line_is_not_landed():
    _, _, cmds = throw_in_after_handover(FLY_152956, horizon_y=700.0)
    assert all(c.phase in ("settle", "guide") for c in cmds), [(r[0], c.phase, c.note) for r, c in
                                                               zip(FLY_152956, cmds)]
    assert all(c.throttle > 0 for c in cmds)


def test_predicted_frames_neither_count_nor_reset_the_landed_count():
    on, coast = 702.0, ("coasting", "none")
    rows = [(4.00, "tracking", "colour", 1400.0, 600.0, 60.0), (4.03, "tracking", "colour", 1400.0, on, 60.0),
            (4.07, *coast, 1400.0, on, 60.0), (4.10, *coast, 1400.0, on, 60.0),
            (4.13, "tracking", "colour", 1400.0, on, 60.0)]
    _, _, cmds = throw_in_after_handover(rows, horizon_y=700.0)
    assert [c.phase for c in cmds][-1] == "done" and "landed" in cmds[-1].note
    assert all(c.phase != "done" for c in cmds[:-1])


def test_a_plane_flying_low_is_not_landed():
    # 10 cm above the floor at 9 m: centre 1770 * 0.1 / 9 = 20 px above the floor line, width 43 px
    low = [(3.5 + i / 30, "tracking", "colour", 1400.0, 695.0 - 20.0, 43.0) for i in range(10)]
    _, _, cmds = throw_in_after_handover(low)
    assert all(c.phase in ("settle", "guide") for c in cmds)


# ---- range when banked (fly_182024 / fly_182709, 16 Nov 2026) ----


def banked(width, roll, cue="colour"):
    return TrackState(TRACKING, x=CX, y=CY, vx=0.0, vy=0.0, width=width, roll=roll, cue=cue)


def test_range_ignores_roll_and_rate_by_default():
    g = Guidance(cfg())
    span, f = DEFAULTS["plane"]["span_m"], DEFAULTS["camera"]["focal_px"]
    assert DEFAULTS["plane"]["roll_range_max_deg"] == 0 and DEFAULTS["plane"]["max_range_rate_mps"] == 0
    assert g.range_m(banked(100.0, 0.0), 1.0) == pytest.approx(f * span / 100.0)
    assert g.range_m(banked(50.0, 60.0), 1.0 + 1 / 30) == pytest.approx(f * span / 50.0)    # jumps, as before


def test_roll_correction_undoes_the_banked_width():
    c = cfg()
    c["plane"]["roll_range_max_deg"] = 60.0
    g = Guidance(c)
    level = g.range_m(banked(100.0, 0.0))
    # wings tilted by roll: horizontal extent x cos(roll); either bank direction
    for roll in (30.0, -45.0, 60.0):
        w = 100.0 * np.cos(np.radians(roll))
        assert g.range_m(banked(w, roll)) == pytest.approx(level)
    assert g.range_m(banked(100.0, None)) == pytest.approx(level)              # no roll reading: as before
    # beyond the cap the correction stops growing (cos(60) = at most 2x): no blow-up near 90 deg
    assert g.range_m(banked(10.0, 89.0)) == pytest.approx(g.range_m(banked(5.0, 0.0)))


def test_range_rate_limit_holds_a_two_frame_width_drop():
    # fly_182709: 9.5 -> 14.5 -> 15 m in two frames as the plane banked a little
    c = cfg()
    c["plane"].update(span_m=0.30, max_range_rate_mps=8.0)
    g = Guidance(c)
    f = DEFAULTS["camera"]["focal_px"]
    widths = [f * 0.30 / 9.5, f * 0.30 / 14.5, f * 0.30 / 15.0]
    out = [g.range_m(banked(w, None), 2.0 + i / 30) for i, w in enumerate(widths)]
    assert out[0] == pytest.approx(9.5)
    assert out[1] == pytest.approx(9.5 + 8.0 / 30) and out[2] == pytest.approx(9.5 + 2 * 8.0 / 30)
    # either way, and a lasting change still gets through at the rate
    for i in range(3, 60):
        r = g.range_m(banked(f * 0.30 / 3.0, None), 2.0 + i / 30)
        assert abs(r - out[-1]) <= 8.0 / 30 + 1e-9
        out.append(r)
    assert out[-1] == pytest.approx(3.0)
    # after a gap (motion only) the allowed change grows with the time since the last measurement
    g.range_m(banked(f * 0.30 / 3.0, None, cue="motion"), 4.5)
    assert g.range_m(banked(f * 0.30 / 15.0, None), 4.5) == pytest.approx(3.0 + 8.0 * (4.5 - (2.0 + 59 / 30)))


def test_banked_plane_range_does_not_jump_with_both_on():
    # a plane ~4.5 m away rolling into a 60 deg bank over 6 frames, flying away at 4 m/s
    c = cfg()
    c["plane"].update(span_m=0.30, roll_range_max_deg=60.0, max_range_rate_mps=8.0)
    off, on = Guidance(cfg()), Guidance(c)
    for g in (off, on):
        g.plane["span_m"] = 0.30
    f = DEFAULTS["camera"]["focal_px"]
    r_off, r_on = [], []
    for i in range(12):
        t = 2.0 + i / 30
        true = 4.5 + 4.0 * (t - 2.0)
        roll = min(i, 6) * 60.0 / 6
        w = f * 0.30 / true * np.cos(np.radians(roll))
        r_off.append(off.range_m(banked(w, roll), t))
        r_on.append(on.range_m(banked(w, roll), t))
    assert max(r_off) > 2 * max(r_on) - 0.1                         # the old estimate doubles
    assert max(r_on) == pytest.approx(4.5 + 4.0 * 11 / 30)          # the new one stays on the truth
    # rolled further than the cap: the rest of the shrink only gets through at max_range_rate_mps
    r = on.range_m(banked(f * 0.30 / 6.0 * np.cos(np.radians(80.0)), 80.0), 2.0 + 12 / 30)
    assert r == pytest.approx(r_on[-1] + 8.0 / 30)


def test_fly_range_flags_are_used(tmp_path):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(10):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
                        "--seconds", "0.2", "--roll-range", "60", "--max-range-rate", "8",
                        "--log", str(tmp_path / "fly.csv")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "roll up to 60 deg" in r.stdout and "range rate up to 8 m/s" in r.stdout


# ---- bank-angle limit and steering-hold limit (fly_182024, 16 Nov 2026) ----

def banked_roll(roll, x=CX + 1000, vx=2000.0):
    """Far right of the line (guidance wants a hard left turn, +steering), banked roll deg."""
    s = state(x=x, vx=vx)
    s.roll = roll
    return s


def guided_plan(**g):
    c = cfg()
    c["guidance"].update(max_steering=0.4, **g)
    plan = FlightPlan(c)
    plan.step(state(), 0.0, (CX, CY))
    return plan


def test_bank_limit_is_off_by_default():
    assert DEFAULTS["guidance"]["bank_limit_deg"] == 0.0 and DEFAULTS["guidance"]["hold_frames"] == 0
    plan = guided_plan()
    for i, roll in enumerate((None, -30.0, -60.0, -89.0, 60.0)):
        cmd = plan.step(banked_roll(roll), 4.0 + i / 30, (CX, CY))
        assert cmd.steering == pytest.approx(0.4) and cmd.note == "colour"


def test_bank_limit_eases_a_turn_into_the_bank_then_reverses_it():
    # + steering = right motor faster = turns (and banks) left = roll < 0 (left wing lower)
    plan = guided_plan(bank_limit_deg=30.0, bank_level_per_deg=0.02)
    steer = [plan.step(banked_roll(r), 4.0 + i / 30, (CX, CY)).steering
             for i, r in enumerate((-20.0, -30.0, -40.0, -50.0, -60.0, -90.0))]
    assert steer == pytest.approx([0.4, 0.4, 0.2, 0.0, -0.2, -0.4])    # capped at max_steering
    cmd = plan.step(banked_roll(-40.0), 5.0, (CX, CY))
    assert "bank -40: +0.40->+0.20" in cmd.note


def test_bank_limit_does_not_ease_a_turn_out_of_the_bank():
    # banked right (roll > 0) while guidance turns left: that is towards level, keep it
    plan = guided_plan(bank_limit_deg=30.0)
    assert plan.step(banked_roll(50.0), 4.0, (CX, CY)).steering == pytest.approx(0.4)
    # mirror image: left of the line (-steering, turns right), banked left: kept; banked right: eased
    left = dict(x=CX - 1000, vx=-2000.0)
    plan = guided_plan(bank_limit_deg=30.0)
    assert plan.step(banked_roll(-50.0, **left), 4.0, (CX, CY)).steering == pytest.approx(-0.4)
    plan = guided_plan(bank_limit_deg=30.0)
    assert plan.step(banked_roll(40.0, **left), 4.0, (CX, CY)).steering == pytest.approx(-0.2)


def test_bank_limit_leaves_steering_alone_when_roll_is_unknown():
    on, off = guided_plan(bank_limit_deg=30.0), guided_plan()
    for i, x in enumerate((CX + 1000, CX + 50, CX - 80, CX - 1000)):
        a = on.step(banked_roll(None, x=x, vx=0.0), 4.0 + i / 30, (CX, CY))
        b = off.step(banked_roll(None, x=x, vx=0.0), 4.0 + i / 30, (CX, CY))
        assert (a.throttle, a.steering, a.note) == (b.throttle, b.steering, b.note)


def test_bank_limit_inside_the_limit_changes_nothing():
    g = Guidance(cfg())
    g.g.update(bank_limit_deg=30.0, max_steering=0.4)
    assert [g.limit_bank(0.3, r) for r in (-30.0, -10.0, 0.0, 29.9)] == [0.3] * 4
    assert g.limit_bank(0.0, -45.0) == pytest.approx(-0.3)                  # past it: towards level


def test_hold_limit_centres_the_steering_after_n_frames_at_the_cap():
    plan = guided_plan(hold_frames=3, rest_frames=2)
    steer = [plan.step(banked_roll(None), 4.0 + i / 30, (CX, CY)).steering for i in range(9)]
    assert steer == pytest.approx([0.4, 0.4, 0.4, 0.0, 0.0, 0.4, 0.4, 0.4, 0.0])


def test_hold_limit_counts_only_frames_at_the_cap_in_one_direction():
    g = Guidance(cfg())
    g.g.update(max_steering=0.4, hold_frames=3, rest_frames=2)
    seq = [0.4, 0.4, 0.3, 0.4, 0.4, -0.4, -0.4, 0.4, 0.4, 0.4]
    assert [g.limit_hold(v) for v in seq] == seq                         # never 4 in a row the same way
    assert [g.limit_hold(v) for v in (0.4, 0.0, 0.4, 0.4, 0.4)] == [0.0, 0.0, 0.4, 0.4, 0.4]
    plan = guided_plan(hold_frames=3)                                    # a lost frame breaks the run too
    seq = [banked_roll(None)] * 3 + [TrackState(SEARCHING)] + [banked_roll(None)] * 3
    steer = [plan.step(s, 4.0 + i / 30, (CX, CY)).steering for i, s in enumerate(seq)]
    assert steer == pytest.approx([0.4, 0.4, 0.4, 0.0, 0.4, 0.4, 0.4])


def test_fly_bank_flags_are_used_and_roll_is_logged_last(tmp_path):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(10):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    log = tmp_path / "fly.csv"
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
                        "--seconds", "0.2", "--bank-limit", "30", "--bank-level", "0.03", "--hold-frames", "8",
                        "--rest-frames", "5", "--log", str(log)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "bank limit 30 deg (0.03/deg towards level)" in r.stdout
    assert "steering centred for 5 frames after 8 at the cap" in r.stdout
    header = next(csv.reader(open(log)))
    assert header[-3:] == ["roll", "i_steer", "i_throttle"] and header[-4] == "width"


# ---- grace period after the plane is lost (fly_123541, 17 Nov 2026) ----

def test_lost_grace_keeps_the_motors_on_then_cuts_them():
    c = cfg()
    c["guidance"]["lost_grace_s"] = 2.0
    plan = FlightPlan(c)
    tgt = (CX, CY)
    plan.step(state(), 0.0, tgt)
    assert plan.step(state(), 4.0, tgt).phase == "guide"           # last seen at 4.0 s
    cmd = plan.step(TrackState(SEARCHING), 4.5, tgt)
    assert (cmd.phase, cmd.throttle, cmd.steering) == ("guide", 1.0, 0.0) and "grace" in cmd.note
    cmd = plan.step(TrackState(SEARCHING), 5.9, tgt)
    assert cmd.throttle == 1.0 and "plane lost" in cmd.note
    cmd = plan.step(TrackState(SEARCHING), 6.1, tgt)                # 2.1 s after last seen
    assert (cmd.throttle, cmd.steering) == (DEFAULTS["guidance"]["lost_throttle"], 0.0) and "lost_throttle" in cmd.note


def test_lost_grace_restarts_when_the_plane_is_found_again_and_covers_leaving_the_picture():
    c = cfg()
    c["guidance"].update(lost_grace_s=2.0, lost_grace_throttle=0.8)
    plan = FlightPlan(c)
    tgt = (CX, CY)
    plan.step(state(), 0.0, tgt)
    plan.step(state(), 4.0, tgt)
    assert plan.step(TrackState(SEARCHING), 5.5, tgt).throttle == 0.8
    found = plan.step(state(x=CX + 300), 5.6, tgt)                  # found again: guided as usual
    assert "grace" not in found.note and found.steering != 0.0
    gone = state(x=-150.0, y=CY, vx=-900.0, status=COASTING)
    cmd = plan.step(gone, 7.0, tgt)                                 # 1.4 s after it was last seen
    assert cmd.throttle == 0.8 and "left the picture" in cmd.note and "grace" in cmd.note
    assert plan.step(gone, 7.7, tgt).throttle == 0.0


def test_lost_grace_off_by_default():
    assert DEFAULTS["guidance"]["lost_grace_s"] == 0.0
    plan = FlightPlan(cfg())
    plan.step(state(), 0.0, (CX, CY))
    plan.step(state(), 4.0, (CX, CY))
    cmd = plan.step(TrackState(SEARCHING), 4.1, (CX, CY))
    assert cmd.throttle == 0.0 and "grace" not in cmd.note


def test_lost_grace_counts_from_the_start_of_guidance():
    """Lost on the first guided frame (throw-in): grace still applies, from when guidance started."""
    c = cfg()
    c["guidance"]["lost_grace_s"] = 2.0
    plan = FlightPlan(c)
    tgt = (CX, CY)
    plan.step(state(), 0.0, tgt)
    plan.guide_t = 4.0                                              # guidance began on a sighting at 4.0 s
    cmd = plan.step(TrackState(SEARCHING), 4.1, tgt)
    assert cmd.throttle == 1.0 and "grace" in cmd.note


def test_lost_grace_clock_does_not_run_on_while_coasting():
    """Coasting is a prediction, not a sighting: grace counts from the last tracked frame."""
    c = cfg()
    c["guidance"]["lost_grace_s"] = 2.0
    plan = FlightPlan(c)
    tgt = (CX, CY)
    plan.step(state(), 0.0, tgt)
    plan.step(state(), 4.0, tgt)                                    # last seen
    plan.step(state(status=COASTING), 4.5, tgt)                     # coasting, still in view
    assert plan.step(TrackState(SEARCHING), 5.9, tgt).throttle == 1.0
    assert plan.step(TrackState(SEARCHING), 6.1, tgt).throttle == DEFAULTS["guidance"]["lost_throttle"]


def test_max_throttle_caps_guidance_only():
    """19 Nov 2026: a guidance throttle cap (fly.py --max-throttle)."""
    g = Guidance(cfg())
    g.g.update(min_throttle=0.3, max_throttle=0.7)
    below = state(y=CY + 300, vy=200.0)                 # well below the target line and dropping: wants full power
    assert g.command(below, (CX, CY), 1.0)[0] == pytest.approx(0.7)
    above = state(y=CY - 300, vy=-200.0)                # well above and climbing: wants the minimum
    assert g.command(above, (CX, CY), 1.0)[0] == pytest.approx(0.3)
    g.g.update(max_throttle=0.2)                        # a cap below the floor never wins over min_throttle
    assert g.command(below, (CX, CY), 1.0)[0] == pytest.approx(0.3)
    assert DEFAULTS["guidance"]["max_throttle"] == 1.0


def test_fly_max_throttle_flag(tmp_path):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for _ in range(5):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    base = [sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
            "--seconds", "0.1", "--log", str(tmp_path / "f.csv")]
    r = subprocess.run(base + ["--min-throttle", "0.5", "--max-throttle", "0.75"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "min throttle 0.5; max throttle 0.75;" in r.stdout
    r = subprocess.run(base + ["--min-throttle", "0.5", "--max-throttle", "0.4"], capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "below --min-throttle" in r.stderr


def test_fly_gain_flags(tmp_path):
    clip = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for _ in range(5):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
                        "--seconds", "0.1", "--kp-y", "0.15", "--kd-y", "0.3", "--kp-z", "0.4", "--kd-z", "0.5",
                        "--trim-throttle", "0.55", "--log", str(tmp_path / "f.csv")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "gains kp_y 0.15 kd_y 0.3 kp_z 0.4 kd_z 0.5 trim 0.55;" in r.stdout


# ---- integral terms (24 Nov 2026) ----

def i_cfg(**g):
    c = cfg()
    c["guidance"].update(dict(kp_y=0.0, kd_y=0.0, kp_z=0.0, kd_z=0.0, max_steering=1.0,
                              min_throttle=0.0, max_throttle=1.0, trim_throttle=0.5, rate_smooth_s=0.0), **g)
    return c


def test_integral_off_by_default_is_plain_pd():
    assert DEFAULTS["guidance"]["ki_y"] == 0 and DEFAULTS["guidance"]["ki_z"] == 0
    g = Guidance(cfg())
    for k in range(30):
        _, steer, e = g.command(state(x=CX + 100), (CX, CY), k / 30)
    assert e["i_steer"] == 0 and e["i_throttle"] == 0
    g2 = Guidance(cfg())
    _, steer2, _ = g2.command(state(x=CX + 100), (CX, CY), 29 / 30)
    assert steer == pytest.approx(steer2)                       # nothing built up over the 30 frames


def test_integral_builds_up_on_a_steady_offset():
    g = Guidance(i_cfg(ki_y=0.05, ki_z=0.1, i_limit_y=1.0, i_limit_z=1.0))
    steers, thrs = [], []
    for k in range(31):                                         # 1 s, right of and above the line
        thr, steer, e = g.command(state(x=CX + 60, y=CY - 40), (CX, CY), k / 30)
        steers.append(steer)
        thrs.append(thr)
    assert steers[0] == 0 and steers[-1] > 0 and all(b >= a for a, b in zip(steers, steers[1:]))
    assert thrs[-1] < 0.5                                       # above: the I term takes throttle off
    assert e["i_steer"] == pytest.approx(0.05 * g.iy) and g.iy > 0 and g.iz > 0
    # about ki * error * time
    assert e["i_steer"] == pytest.approx(0.05 * e["ye"] * 1.0, rel=0.15)


def test_integral_is_clamped_and_stops_at_the_limit():
    g = Guidance(i_cfg(ki_y=1.0, i_limit_y=0.1, ki_z=1.0, i_limit_z=0.15))
    for k in range(300):
        _, _, e = g.command(state(x=CX + 200, y=CY + 100), (CX, CY), k / 30)
    assert e["i_steer"] == pytest.approx(0.1) and e["i_throttle"] == pytest.approx(0.15)   # below: adds
    g = Guidance(i_cfg(ki_y=0.05, i_limit_y=1.0, max_steering=0.2, kp_y=1.0))
    for k in range(300):                                        # P alone is past the 0.2 cap: no wind-up
        _, _, e = g.command(state(x=CX + 400), (CX, CY), k / 30)
    assert g.iy == 0


def test_integral_only_on_real_fixes_and_gaps_count_little():
    g = Guidance(i_cfg(ki_y=0.1, i_limit_y=1.0))
    g.command(state(x=CX + 100), (CX, CY), 0.0)
    for k in range(1, 30):                                      # coasting: not added
        g.command(state(x=CX + 100, status=COASTING), (CX, CY), k / 30)
    assert g.iy == 0
    g.command(state(x=CX + 100), (CX, CY), 5.0)                 # a 4 s gap counts 0.1 s at most
    _, _, e = g.command(state(x=CX + 100), (CX, CY), 5.0)
    assert 0 < g.iy <= e["ye"] * 0.1 + 1e-9


def test_fly_logs_the_integral_terms(tmp_path):
    clip = tmp_path / "c.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for _ in range(30):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    log = tmp_path / "f.csv"
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
                        "--launch", "throw", "--release-at", "0.5", "--no-connect", "--ki-y", "0.05", "--ki-z", "0.2",
                        "--i-limit-z", "0.1", "--seconds", "0.8", "--log", str(log)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "integral ki_y 0.05 (limit 0.1) ki_z 0.2 (limit 0.1)" in r.stdout
    head = next(csv.reader(open(log)))
    assert head[-2:] == ["i_steer", "i_throttle"]


# ---- --out-of-view: the scenery mask and scene check on a rail launch (24 Nov 2026) ----

def _fly(tmp_path, *extra):
    clip = tmp_path / "c.avi"
    if not clip.exists():
        vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
        for _ in range(45):
            vw.write(np.full((240, 320, 3), 90, np.uint8))
        vw.release()
    log = tmp_path / "f.csv"
    r = subprocess.run([sys.executable, str(REPO / "pi" / "fly.py"), "--video", str(clip), "--target-px", "160,120",
                        "--launch", "throw", "--release-at", "1.0", "--no-connect", "--seconds", "1.3",
                        "--recordings", str(tmp_path), "--log", str(log), *extra],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_static_mask_is_turned_off_on_a_rail_launch_without_out_of_view(tmp_path):
    out = _fly(tmp_path, "--static-mask", "1")
    assert "--static-mask needs the plane out of view" in out and "turned off" in out
    assert "Scene check" not in out


def test_out_of_view_keeps_the_mask_and_scene_check_on_a_rail_launch(tmp_path):
    out = _fly(tmp_path, "--static-mask", "1", "--out-of-view")
    assert "turned off" not in out
    assert "with the plane out of view (--out-of-view): scenery mask 1 s and the scene check stay on" in out
    assert "SCENE CHECK" in out or "Scenery guard" in out          # the scene check ran on the replay
    note = json.loads((tmp_path / "f.json").read_text()) if (tmp_path / "f.json").exists() else None
    if note:
        assert note["flight"]["out_of_view"] is True
