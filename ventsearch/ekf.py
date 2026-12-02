"""
ekf.py: the navigation filter as a standalone, event-driven class.

Same model as nav.py (seven states: x, y, heading, gyro bias, compass
deviation, current east, current north), but each sensor is handled by its own
method with its own time step, which is how messages arrive in ROS:

  predict(gyro_rate, speed_through_water, dt)   every IMU message
  dvl(v_body, speed_through_water)              when the DVL has bottom lock
  compass(heading)                              every compass message
  gps(x, y)                                     at the surface

NavCore adds the surfacing rule: ask for a GPS fix every gps_every_m metres.
"""
import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class EKF7:
    def __init__(self, x, y, heading, gps_sd=3.0, gyro_bias_dph=10.0, gyro_noise_deg=0.05,
                 compass_sd_deg=2.0, compass_dev_deg=2.0, dvl_sd=0.01, speed_err=0.03):
        self.s_g = np.radians(gyro_noise_deg)
        self.s_c = np.radians(compass_sd_deg)
        self.s_v, self.speed_err, self.gps_sd = dvl_sd, speed_err, gps_sd
        self.prior_bg = np.radians(gyro_bias_dph) / 3600.0
        self.prior_bc = np.radians(compass_dev_deg)
        self.s = np.array([x, y, heading, 0.0, 0.0, 0.0, 0.0])
        self.P = np.diag([gps_sd ** 2, gps_sd ** 2, (2 * self.s_c) ** 2,
                          self.prior_bg ** 2, self.prior_bc ** 2, 0.1 ** 2, 0.1 ** 2])

    # ------------------------------------------------------------------
    def predict(self, gyro, U, dt):
        x, y, psi, bg, bc, cx, cy = self.s
        c, s = np.cos(psi), np.sin(psi)
        self.s = np.array([x + (U * c + cx) * dt, y + (U * s + cy) * dt,
                           wrap(psi + (gyro - bg) * dt), bg, bc, cx, cy])
        F = np.eye(7)
        F[0, 2], F[1, 2] = -U * s * dt, U * c * dt
        F[0, 5] = F[1, 6] = dt
        F[2, 3] = -dt
        su = self.speed_err * max(U, 0.1)
        # per-second noise densities scaled by dt, so the result does not depend on the IMU rate
        Q = np.diag([su ** 2 * dt, su ** 2 * dt, self.s_g ** 2 * dt,
                     (self.prior_bg * 1e-3) ** 2 * dt, np.radians(0.01) ** 2 * dt,
                     0.002 ** 2 * dt, 0.002 ** 2 * dt])
        self.P = F @ self.P @ F.T + Q

    def dvl(self, z, U):
        _, _, psi, _, _, cx, cy = self.s
        c, s = np.cos(psi), np.sin(psi)
        h = np.array([U + cx * c + cy * s, -cx * s + cy * c])
        H = np.zeros((2, 7))
        H[0, 2], H[1, 2] = -cx * s + cy * c, -cx * c - cy * s
        H[0, 5], H[0, 6] = c, s
        H[1, 5], H[1, 6] = -s, c
        R = np.eye(2) * (self.s_v ** 2 + (self.speed_err * U) ** 2)
        self._update(np.asarray(z) - h, H, R)

    def compass(self, z):
        H = np.array([[0, 0, 1.0, 0, 1.0, 0, 0]])
        self._update(np.array([wrap(z - self.s[2] - self.s[4])]), H, np.array([[self.s_c ** 2]]))

    def gps(self, x, y):
        H = np.zeros((2, 7))
        H[0, 0] = H[1, 1] = 1.0
        self._update(np.array([x, y]) - self.s[:2], H, np.eye(2) * self.gps_sd ** 2)

    def _update(self, innov, H, R):
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ innov
        self.s[2] = wrap(self.s[2])
        I_KH = np.eye(7) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

    # ------------------------------------------------------------------
    @property
    def pose(self):
        return float(self.s[0]), float(self.s[1]), float(self.s[2])

    @property
    def sigma_xy(self):
        return float(np.sqrt(self.P[0, 0] + self.P[1, 1]))


class NavCore:
    """EKF plus the surfacing rule and an odometer."""

    def __init__(self, x, y, heading, gps_every_m=1000.0, **ekf_kw):
        self.ekf = EKF7(x, y, heading, **ekf_kw)
        self.gps_every_m = gps_every_m
        self.since_fix = 0.0
        self.odometer = 0.0
        self.surface_requested = False

    def on_imu(self, gyro, U, dt):
        x0, y0, _ = self.ekf.pose
        self.ekf.predict(gyro, U, dt)
        x1, y1, _ = self.ekf.pose
        d = float(np.hypot(x1 - x0, y1 - y0))
        self.since_fix += d
        self.odometer += d

    def on_dvl(self, v_body, U):
        self.ekf.dvl(v_body, U)

    def on_compass(self, heading):
        self.ekf.compass(heading)

    def on_gps(self, x, y):
        self.ekf.gps(x, y)
        self.since_fix = 0.0
        self.surface_requested = False

    def wants_surface(self):
        """True once per interval: the caller should ask the vehicle to surface."""
        if self.gps_every_m and self.since_fix >= self.gps_every_m and not self.surface_requested:
            self.surface_requested = True
            return True
        return False
