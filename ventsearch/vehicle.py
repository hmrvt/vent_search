"""
vehicle.py: the simulated vehicle and its sensors, and a heading controller.

VehicleSim is the "world": true position and heading, the bottom current, the
plumes, and every sensor reading with its errors. It is advanced in small
time steps by whoever drives the simulation (the ROS sim node, or the offline
closed-loop test), given a speed and yaw-rate command:

  out = sim.step(dt, speed_cmd, yaw_rate_cmd)

`out` holds the readings produced in that step: gyro, compass, DVL (None when
bottom lock is lost in vent bubbles), tracer, measured current direction, and
a GPS fix when a surfacing has just finished. sim.request_surface() starts a
surfacing (SURFACE_TIME_S at the surface, not moving, then a fix).

Sensor errors match nav.py (the offline study).

HeadingController turns an estimated pose and a waypoint into speed and
yaw-rate commands.
"""
import numpy as np

from .ekf import wrap
from .mission import Current, dvl_dropout, CURRENT_MS
from .plume import true_signal

SPEED = 1.0
MAX_YAW_RATE = np.radians(20.0)
SURFACE_TIME_S = 40.0


class VehicleSim:
    def __init__(self, field, seed, start=None, gps_sd=3.0, gyro_bias_dph=10.0,
                 gyro_noise_deg=0.05, compass_sd_deg=2.0, compass_dev_deg=2.0,
                 dvl_sd=0.01, speed_err=0.03, current_ms=CURRENT_MS):
        self.f = field
        self.rng = rng = np.random.default_rng(seed)
        self.pos = np.array(start if start is not None else (field.x0 + 20, field.y0 + 20), float)
        self.psi = rng.uniform(-np.pi, np.pi)
        self.cur = Current(rng)
        self.current_ms = current_ms
        self.drop = dvl_dropout(field)
        self.b_g = np.radians(rng.normal(0, gyro_bias_dph)) / 3600.0
        self.s_g = np.radians(gyro_noise_deg)
        self.b_c = np.radians(rng.normal(0, compass_dev_deg))
        self.s_c = np.radians(compass_sd_deg)
        self.s_v, self.gps_sd = dvl_sd, gps_sd
        self.k_speed = 1 + rng.normal(0, speed_err)
        self.t = 0.0
        self.distance = 0.0
        self.surface_left = 0.0

    def initial_fix(self):
        """GPS fix and compass heading at launch, to initialise the navigation filter."""
        z = self.pos + self.rng.normal(0, self.gps_sd, 2)
        return float(z[0]), float(z[1]), float(wrap(self.psi + self.b_c + self.rng.normal(0, self.s_c)))

    def request_surface(self):
        if self.surface_left <= 0:
            self.surface_left = SURFACE_TIME_S

    @property
    def surfaced(self):
        return self.surface_left > 0

    def step(self, dt, speed_cmd, yaw_rate_cmd):
        rng = self.rng
        self.t += dt
        out = dict(t=self.t, gps=None, dvl=None, tracer=None)
        if self.surface_left > 0:                         # at the surface: not moving
            self.surface_left -= dt
            rate, U = 0.0, 0.0
            if self.surface_left <= 0:
                z = self.pos + rng.normal(0, self.gps_sd, 2)
                out["gps"] = (float(z[0]), float(z[1]))
        else:
            rate = float(np.clip(yaw_rate_cmd, -MAX_YAW_RATE, MAX_YAW_RATE))
            U = float(np.clip(speed_cmd, 0.0, SPEED))
            self.psi = wrap(self.psi + rate * dt)
            c = self.current_ms * np.array([np.cos(self.cur.theta), np.sin(self.cur.theta)])
            vg = self.k_speed * U * np.array([np.cos(self.psi), np.sin(self.psi)]) + c
            self.pos = self.pos + vg * dt
            d = float(np.hypot(*vg) * dt)
            self.distance += d
            self.cur.step(d)
            # DVL: bottom lock lost in bubbles (dropout probability is per second)
            p_lost = 1 - (1 - self.drop(*self.pos)) ** dt
            if rng.random() >= p_lost:
                cp, sp = np.cos(self.psi), np.sin(self.psi)
                out["dvl"] = (float(cp * vg[0] + sp * vg[1] + rng.normal(0, self.s_v)),
                              float(-sp * vg[0] + cp * vg[1] + rng.normal(0, self.s_v)))
            out["tracer"] = float(true_signal(self.f, *self.pos, self.cur.theta, rng))
        out["speed"] = U                                   # commanded speed through the water
        out["gyro"] = float(rate + self.b_g + rng.normal(0, self.s_g))
        out["compass"] = float(wrap(self.psi + self.b_c + rng.normal(0, self.s_c)))
        out["current_heading"] = float(self.cur.measured())
        out["truth"] = (float(self.pos[0]), float(self.pos[1]), float(self.psi))
        return out


class HeadingController:
    """Point at the waypoint; yaw rate proportional to the heading error."""

    def __init__(self, gain=0.5, speed=SPEED, slow_radius=5.0):
        self.gain, self.speed, self.slow_radius = gain, speed, slow_radius

    def command(self, pose, waypoint):
        if waypoint is None:
            return 0.0, 0.0
        x, y, psi = pose
        dx, dy = waypoint[0] - x, waypoint[1] - y
        err = wrap(np.arctan2(dy, dx) - psi)
        rate = float(np.clip(self.gain * err, -MAX_YAW_RATE, MAX_YAW_RATE))
        # slow down for sharp turns and close to the waypoint, so it does not orbit
        speed = self.speed * max(0.2, np.cos(err)) * min(1.0, max(0.3, np.hypot(dx, dy) / self.slow_radius))
        return float(speed), rate
