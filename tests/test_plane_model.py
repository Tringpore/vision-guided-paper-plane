"""The fitted plane model (tools/plane_model.py) and its use in tools/sim_flight.py / sim_validate.py."""
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from control.controller import Command, Outputs, load_control_config  # noqa: E402
from control.dac import DryRunDAC  # noqa: E402
from plane_model import DEFAULT_PARAMS, FittedPlane, load_plane_params, project, unproject  # noqa: E402

import sim_flight  # noqa: E402
import sim_validate  # noqa: E402

DT = 1 / 30.0


def fly(plane, steering, throttle=1.0, frames=30):
    for _ in range(frames):
        plane.step(throttle, steering, DT)
    return plane


def high_plane(**kw):
    return FittedPlane(load_plane_params(), p0=(3.0, 0.0, 50.0), speed=4.0, **kw)


def test_sim_plane2_json_matches_the_defaults():
    k = load_plane_params(REPO / "config" / "sim_plane2.json")
    assert set(k) == set(DEFAULT_PARAMS)
    assert k == DEFAULT_PARAMS


def test_load_plane_params_ignores_notes(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"_about": "note", "roll_per_steer": 123.0}))
    k = load_plane_params(f)
    assert k["roll_per_steer"] == 123.0 and "_about" not in k
    assert k["speed_full"] == DEFAULT_PARAMS["speed_full"]


def test_centred_steering_flies_straight_and_descends_at_full_throttle():
    p = fly(high_plane(), 0.0, frames=60)
    assert p.phi == 0.0 and abs(p.p[1]) < 1e-9
    assert p.vz < 0 and p.vz == pytest.approx(DEFAULT_PARAMS["climb_full"], abs=0.05)
    assert p.v == pytest.approx(DEFAULT_PARAMS["speed_full"], rel=0.2)


def test_less_throttle_sinks_faster():
    full, part = fly(high_plane(), 0.0, 1.0, 45), fly(high_plane(), 0.0, 0.8, 45)
    assert part.vz < full.vz and part.v < full.v


def test_positive_steering_banks_left_after_the_delay_and_turns_left():
    k = load_plane_params()
    p = high_plane()
    delay = int(round(k["roll_delay_s"] / DT))
    fly(p, 0.4, frames=delay)
    assert p.phi == 0.0                         # nothing yet: the command is still on its way
    fly(p, 0.4, frames=15)
    assert p.phi < -30                          # right motor faster -> left wing down (tracker roll < 0)
    fly(p, 0.4, frames=5)
    assert p.p[1] < 0                           # turning left (-y)
    # ~roll_per_steer x 0.4 deg/s once it has caught up
    rate = (fly(copy.deepcopy(p), 0.4, frames=3).phi - p.phi) / (3 * DT)
    assert rate == pytest.approx(-k["roll_per_steer"] * 0.4, rel=0.1)


def test_negative_steering_banks_right():
    assert fly(high_plane(), -0.3, frames=20).phi > 10


def test_bank_holds_when_the_steering_is_centred():
    p = fly(high_plane(), 0.3, frames=15)
    fly(p, 0.0, frames=15)                      # let the delayed command run out
    held = p.phi
    fly(p, 0.0, frames=15)
    assert held < -20 and p.phi == pytest.approx(held, abs=0.5)


def test_held_steering_rolls_past_vertical_and_sinks():
    """fly_182024: +0.4 held for a second rolled the plane past vertical into the floor."""
    level, banked = high_plane(), high_plane()
    fly(level, 0.0, frames=40)
    fly(banked, 0.4, frames=40)
    assert banked.max_bank > 90
    assert banked.p[2] < level.p[2] - 0.5


def test_throw_roll_rate_dies_away():
    p = fly(high_plane(roll_rate=80.0), 0.0, frames=60)
    tau = DEFAULT_PARAMS["throw_roll_decay_s"]
    assert p.phi == pytest.approx(80.0 * tau, rel=0.15)        # ~80 x tau (Euler steps: a bit less)
    assert p.p_throw < 1.0


def test_motors_off_means_no_steering_and_more_sink():
    off, on = fly(high_plane(), 0.4, 0.0, 30), fly(high_plane(), 0.4, 1.0, 30)
    assert off.phi == 0.0 and on.phi < -20
    assert off.vz < on.vz or off.p[2] < on.p[2]


def test_floor_stops_the_descent():
    p = FittedPlane(load_plane_params(), p0=(3.0, 0.0, 0.0), speed=4.0)
    fly(p, 0.0, 0.5, 60)
    assert p.touched_down and p.p[2] == DEFAULT_PARAMS["floor_z"]
    x = p.p[0]
    fly(p, 0.0, 0.5, 60)
    assert p.p[2] == DEFAULT_PARAMS["floor_z"] and p.p[0] - x < 1.0     # slides to a stop


def test_not_released_does_not_move():
    p = FittedPlane(load_plane_params(), p0=(3.0, 0.0, 1.0), released=False)
    fly(p, 0.4)
    assert p.p == [3.0, 0.0, 1.0] and p.phi == 0.0


def test_imposed_bank():
    p = high_plane()
    p.step(1.0, 0.0, DT, bank_deg=-60.0)
    assert p.phi == -60.0


def test_project_unproject_round_trip():
    q = unproject(1400.0, 300.0, 6.0, 1770.0, 1152.0, 750.0)
    assert math.dist(q, (0, 0, 0)) == pytest.approx(6.0)
    assert project(q, 1770.0, 1152.0, 750.0) == pytest.approx((1400.0, 300.0))
    assert q[2] > 0 and q[1] > 0                # above the level line, right of centre


@pytest.mark.parametrize("sign", [1, -1])
def test_transmitter_undoes_outputs_with_the_config_sign(sign):
    cfg = load_control_config(REPO / "config" / "control.json")
    cfg["outputs"]["steering_sign"] = sign
    dac = DryRunDAC()
    Outputs(cfg, dac).send(Command(0.8, 0.3, "guide"))
    thr, steer = sim_flight.Transmitter(steer_sign=sign).sticks(dac.volts[0], dac.volts[1])
    assert thr == pytest.approx(0.8, abs=1e-3) and steer == pytest.approx(0.3, abs=1e-3)   # DAC codes round
    _, wrong = sim_flight.Transmitter(steer_sign=-sign).sticks(dac.volts[0], dac.volts[1])
    assert wrong == pytest.approx(-0.3, abs=1e-3)


def test_point_mass_sim_steers_the_right_way_with_the_venue_sign():
    """The config's steering_sign (-1 at the venue) now sets the simulated transmitter."""
    cfg = load_control_config(REPO / "config" / "control_plane2.json")
    assert cfg["outputs"]["steering_sign"] == -1
    good = sim_flight.run(cfg, heading_deg=10)
    bad = sim_flight.run(cfg, heading_deg=10, tx=sim_flight.Transmitter(steer_sign=1))
    assert good["miss"] < 0.3 < bad["miss"]


def plane2_cfg(**guidance):
    cfg = load_control_config(REPO / "config" / "control_plane2.json")
    cfg["guidance"].update(guidance)
    return cfg


def test_throw_in_runs_the_real_sequence():
    k = load_plane_params(REPO / "config" / "sim_plane2.json")
    r = sim_flight.run_throw_in(plane2_cfg(max_steering=0.25, min_throttle=1.0), k)
    assert set(r) >= {"miss", "passed", "floor", "max_bank", "spiral", "max_steer"}
    assert 0 < r["max_steer"] <= 0.25 + 1e-9
    assert r["passed"] != r["floor"]


def test_throw_in_held_at_the_cap_spirals_and_the_hold_limit_prevents_it():
    """As on 16 Nov: max_steering 0.4 held -> past vertical; the hold limit keeps it below."""
    k = load_plane_params(REPO / "config" / "sim_plane2.json")
    old = sim_flight.run_throw_in(plane2_cfg(max_steering=0.4, min_throttle=1.0), k, roll_visible_deg=10)
    held = sim_flight.run_throw_in(plane2_cfg(max_steering=0.4, min_throttle=1.0, hold_frames=8, rest_frames=6), k,
                                   roll_visible_deg=10)
    assert old["spiral"] and not held["spiral"]
    assert held["max_bank"] < old["max_bank"]


def test_unguided_throw_in_keeps_the_steering_centred():
    k = load_plane_params(REPO / "config" / "sim_plane2.json")
    r = sim_flight.run_throw_in(plane2_cfg(), k, guided=False, entry={"bank_deg": 0.0, "roll_rate": 0.0})
    assert r["max_bank"] < 0.1                  # only the DAC's rounding of "centred"


def test_throw_summary_counts():
    k = load_plane_params(REPO / "config" / "sim_plane2.json")
    s = sim_flight.throw_summary(plane2_cfg(max_steering=0.25), k, sim_flight.random_throws(5))
    assert s["n"] == 5 and 0 <= s["spirals"] <= 5 and s["median_miss"] <= s["p90_miss"] + 1e-9


def test_validate_replay_follows_an_imposed_bank():
    """sim_validate.replay: with the bank imposed until model_from, then the model's own."""
    k = load_plane_params()
    rows = [{"frame": n, "phase": "guide", "thr": 1.0, "steer": 0.4, "x": 1300.0, "y": 300.0, "span": 120.0,
             "roll": 0.0, "kind": "pair"} for n in range(40)]
    bank = np.full(40, -10.0)
    imposed = sim_validate.replay(rows, k, 0, 30, (3.0, 0.0, 0.0, 1.0), bank)
    assert all(v[1] == -10.0 for n, v in imposed.items() if n > 0)
    modelled = sim_validate.replay(rows, k, 0, 30, (3.0, 0.0, 0.0, 1.0), bank, model_from=5)
    assert modelled[30][1] < -60


def test_bank_series_interpolates_between_pairs():
    rows = [{"kind": "pair", "roll": 0.0}, {"kind": "pink"}, {"kind": "pair", "roll": -20.0}]
    assert list(sim_validate.bank_series(rows, 0, 2)) == [0.0, -10.0, -20.0]


def test_nelder_mead_finds_a_minimum():
    x = sim_validate.nelder_mead(lambda v: (v[0] - 2) ** 2 + (v[1] + 1) ** 2, [0.0, 0.0], [1.0, 1.0])
    assert x == pytest.approx([2.0, -1.0], abs=1e-3)
