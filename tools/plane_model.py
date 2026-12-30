"""Plane 2's flight, fitted to the 16 Nov 2026 venue throw-ins (tools/sim_flight.py --plane).

tools/sim_flight.py's own Plane is a point mass whose heading turns directly
with the motor difference and which climbs above 75% throttle. The real plane
does neither (16 Nov 2026, evening, camera on the floor):

- It banks: + steering (right motor faster) rolls it LEFT, after a delay, and
  it keeps rolling while the steering is held (fly_182024: +0.4 for 1 s rolled
  it past vertical into the floor). With the steering centred the bank stays
  where it is (fly_183214: ~-60 deg for 0.4 s); it does not level itself.
- The bank turns it (lift tilted sideways) and sinks it (less lift upwards;
  past 90 deg the lift pulls it down).
- It descends at every throttle: the throws reached the floor ~1.4 s after
  release even at full throttle.

All in the camera's frame, as sim_flight: origin at the lens, x forward (along
the camera's level line), y right, z up; metres, seconds. Bank (phi, degrees)
> 0 = right wing down, the tracker's roll sign. The numbers live in
config/sim_plane2.json (see its _about for how they were measured);
DEFAULT_PARAMS is the same fit, used when no file is given.
"""

import json
import math
from collections import deque
from pathlib import Path

G = 9.81

DEFAULT_PARAMS = {
    # Bank: roll rate (deg/s) = -roll_per_steer x steering, the steering taken
    # roll_delay_s late and through a first-order lag roll_lag_s.
    "roll_per_steer": 400.0,
    "roll_delay_s": 0.20,
    "roll_lag_s": 0.05,
    # Spiral term: + lam x bank is added to the roll rate (1/s; > 0 = a bank
    # grows by itself, < 0 = it levels itself). 0: the bank holds.
    "spiral_per_s": 0.0,
    # The roll rate the throw gave it dies away with this time constant.
    "throw_roll_decay_s": 0.3,
    # Speed along the ground track (m/s) = speed_full x throttle, lag speed_lag_s.
    "speed_full": 4.35,
    "speed_lag_s": 0.5,
    # Vertical speed (m/s, + = up) it settles to, lag climb_lag_s:
    #   climb_full + climb_per_throttle x (throttle - 1) - bank_sink x (1 - cos(bank)).
    "climb_full": -0.79,
    "climb_per_throttle": 2.0,
    "bank_sink": 3.5,
    "climb_lag_s": 0.3,
    # Heading rate = turn_gain x g sin(bank) / speed (1 = a coordinated turn
    # with lift = weight).
    "turn_gain": 0.97,
    # Plus a direct yaw from the motor difference (rad/s per unit steering, +
    # steering = right motor faster = yaw left). Not separable from the bank in
    # the 16 Nov data; 0.
    "yaw_per_steer": 0.0,
    # Camera: the image row of the level line (the camera on the floor tilts
    # up a little), and the floor's height relative to the lens.
    "horizon_y": 750.0,
    "floor_z": -0.15,
    # Motors run from this throttle up (bench, 6 Nov 2026: start 15%, stop 10%).
    "motor_on": 0.12,
}


def load_plane_params(path=None):
    """DEFAULT_PARAMS overridden by a JSON file's values (keys starting with _ are notes)."""
    p = dict(DEFAULT_PARAMS)
    if path is not None:
        data = json.loads(Path(path).read_text())
        p.update({k: v for k, v in data.items() if not k.startswith("_")})
    return p


class FittedPlane:
    """Bank, heading, speed and descent fitted to plane 2's throw-ins.

    Driven by the stick commands the transmitter receives (throttle 0..1,
    steering + = right motor faster), not by motor speeds: how the transmitter
    mixes the steering stick into the two motors isn't measured, and the fit
    is per unit of steering command.
    """

    def __init__(self, params=None, p0=(1.0, 0.0, 0.0), speed=5.0, heading_deg=0.0, climb_mps=0.0,
                 bank_deg=0.0, roll_rate=0.0, released=True, dt=1 / 30.0):
        self.k = dict(DEFAULT_PARAMS if params is None else params)
        self.p = list(p0)
        self.v = speed
        self.psi = math.radians(heading_deg)
        self.vz = climb_mps
        self.phi = bank_deg
        self.p_cmd = 0.0                # commanded part of the roll rate (deg/s)
        self.p_throw = roll_rate        # the throw's own roll rate (deg/s), dies away
        self.released = released
        self.t = 0.0
        self.max_bank = abs(bank_deg)
        self.on_floor = False
        self.touched_down = False
        self._dt = dt
        self._queue = deque([0.0] * max(int(round(self.k["roll_delay_s"] / dt)), 0))

    def delayed(self, steering):
        """Steering as the plane feels it: roll_delay_s late (whole steps of dt)."""
        if not self._queue:
            return steering
        self._queue.append(steering)
        return self._queue.popleft()

    def step(self, throttle, steering, dt=None, bank_deg=None):
        """Advance by dt with these stick commands. bank_deg: impose the bank (fitting)."""
        if not self.released:
            return
        k = self.k
        dt = dt or self._dt
        self.t += dt
        u = throttle if throttle >= k["motor_on"] else 0.0
        if u == 0.0:
            steering = 0.0                  # motors off: no differential thrust
        du = self.delayed(steering)
        if self.on_floor:
            self.v = max(self.v - 3.0 * dt, 0.0)     # sliding to a stop
            self.p[0] += self.v * math.cos(self.psi) * dt
            self.p[1] += self.v * math.sin(self.psi) * dt
            return
        if bank_deg is None:
            lag = max(k["roll_lag_s"], 1e-3)
            self.p_cmd += (-k["roll_per_steer"] * du - self.p_cmd) * dt / lag
            self.p_throw -= self.p_throw * dt / max(k["throw_roll_decay_s"], 1e-3)
            self.phi += (self.p_cmd + self.p_throw + k["spiral_per_s"] * self.phi) * dt
            self.phi = (self.phi + 180.0) % 360.0 - 180.0
        else:
            self.phi = bank_deg
        self.max_bank = max(self.max_bank, abs(self.phi))
        b = math.radians(self.phi)
        self.v += (k["speed_full"] * u - self.v) * dt / k["speed_lag_s"]
        vz_t = k["climb_full"] + k["climb_per_throttle"] * (u - 1.0) - k["bank_sink"] * (1.0 - math.cos(b))
        self.vz += (vz_t - self.vz) * dt / k["climb_lag_s"]
        self.psi += (k["turn_gain"] * G * math.sin(b) / max(self.v, 1.0) - k["yaw_per_steer"] * du) * dt
        self.p[0] += self.v * math.cos(self.psi) * dt
        self.p[1] += self.v * math.sin(self.psi) * dt
        self.p[2] += self.vz * dt
        if self.p[2] <= k["floor_z"]:
            self.p[2], self.vz = k["floor_z"], 0.0
            self.on_floor = self.touched_down = True


def project(p, f, cx, horizon_y):
    """Camera frame -> pixel (x, y); horizon_y = image row of the level line."""
    x = max(p[0], 1e-3)
    return cx + f * p[1] / x, horizon_y - f * p[2] / x


def unproject(px, py, rng, f, cx, horizon_y):
    """Pixel + range (m, along the ray) -> camera-frame point."""
    a, b = (px - cx) / f, (horizon_y - py) / f
    x = rng / math.sqrt(1 + a * a + b * b)
    return [x, a * x, b * x]
