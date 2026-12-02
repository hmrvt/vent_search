"""
nav.py: where the AUV *thinks* it is.

The vehicle is simulated at 1 s ticks, moving at 1 m/s through a bottom
current. Its navigation sensors, with typical errors for a small AUV:

  gyro      yaw rate, constant bias (~10 deg/h, MEMS-grade) + white noise
  compass   heading, 2 deg noise + a constant deviation of ~2 deg (vehicle
            hard/soft iron, local magnetic anomalies; Milos is volcanic)
  DVL       velocity over the seabed in the vehicle frame, ~1 cm/s noise.
            It loses bottom lock in gas bubbles, so near vents it drops out:
            exactly where the close-up stage needs good navigation.
  depth     (the search is 2D at a fixed altitude, so depth is not modelled)
  GPS       3 m fix, only at the surface. Surfacing costs SURFACE_COST_M of
            travel (ascent, wait for a fix, descent).

Three ways to turn those readings into a position:

  perfect   the estimate is the truth (an upper bound)
  dr        dead reckoning: compass heading + DVL velocity, integrated; GPS
            resets the position. During DVL dropouts it uses its speed through
            the water and has no idea of the current. Compass deviation goes
            straight into a cross-track error that grows with distance.
  ekf       extended Kalman filter on [x, y, heading, gyro bias, compass
            deviation, current east, current north]. Prediction: gyro for
            heading, and speed through the water (from propeller thrust, known
            to ~3%) plus the estimated current for position. Corrections: DVL
            velocity (which reveals the current: ground velocity minus water
            velocity), compass, and GPS fixes. Because the filter has learned
            the current, it keeps navigating sensibly through DVL dropouts,
            and because GPS fixes show where the vehicle really went, it can
            learn the compass deviation and gyro bias. Dead reckoning can do
            neither.

Interface used by mission.py: move(dx, dy) asks the vehicle to move its
ESTIMATED position by (dx, dy) and returns the distance that cost;
.true, .estimate, .error, .fixes.
"""
import numpy as np

TICK_S = 1.0
SPEED = 1.0                    # m/s through the water
SURFACE_COST_M = 40.0


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Navigator:
    def __init__(self, x, y, rng, mode="ekf", gps_every_m=1000.0, gps_sd=3.0,
                 gyro_bias_dph=10.0, gyro_noise_deg=0.05, compass_sd_deg=2.0,
                 compass_dev_deg=2.0, dvl_sd=0.01, speed_err=0.03, dropout=None, current=None,
                 surface_cost_m=SURFACE_COST_M,
                 # kept for backward compatibility with old calls; ignored
                 heading_bias_deg=None, speed_noise=None):
        self.rng, self.mode = rng, mode
        self.gps_every_m, self.gps_sd, self.surface_cost = gps_every_m, gps_sd, surface_cost_m
        self.dropout = dropout or (lambda x, y: 0.0)
        self.current = current or (lambda: (0.0, 0.0))
        # truth
        self.true = np.array([x, y], float)
        self.psi = rng.uniform(-np.pi, np.pi)
        # sensor errors for this dive
        self.b_g = np.radians(rng.normal(0, gyro_bias_dph)) / 3600.0       # rad/s
        self.s_g = np.radians(gyro_noise_deg)
        self.b_c = np.radians(rng.normal(0, compass_dev_deg))
        self.s_c = np.radians(compass_sd_deg)
        self.s_v = dvl_sd
        self.k_speed = 1 + rng.normal(0, speed_err)        # true speed / commanded speed
        self.speed_err = speed_err
        self.prior_bg = np.radians(gyro_bias_dph) / 3600.0
        self.prior_bc = np.radians(compass_dev_deg)
        # estimator, starting from a GPS fix at the surface
        self.est = self.true + rng.normal(0, gps_sd, 2)
        self.psi_est = self.psi + self.b_c + rng.normal(0, self.s_c)
        self.since_fix, self.fixes, self.dropped, self.ticks = 0.0, 1, 0, 0
        if mode == "ekf":
            self.s = np.array([*self.est, self.psi_est, 0.0, 0.0, 0.0, 0.0])
            self.P = np.diag([gps_sd ** 2, gps_sd ** 2, (2 * self.s_c) ** 2,
                              self.prior_bg ** 2, self.prior_bc ** 2, 0.1 ** 2, 0.1 ** 2])
        if mode == "perfect":
            self.est, self.psi_est = self.true.copy(), self.psi

    # --------------------------------------------------------------- driving
    def move(self, dx, dy):
        """Drive until the ESTIMATED position has moved by (dx, dy). Returns the cost in metres."""
        target = self.estimate + (dx, dy)
        cost = 0.0
        for _ in range(int(3 * np.hypot(dx, dy) / SPEED) + 5):
            r = target - self.estimate
            dist = np.hypot(*r)
            if dist < 0.5 * SPEED * TICK_S:
                break
            step = min(1.0, dist / (SPEED * TICK_S))
            cost += self._tick(np.arctan2(r[1], r[0]), step)
        if self.gps_every_m and self.since_fix >= self.gps_every_m:
            cost += self._surface()
        return cost

    def _tick(self, psi_cmd, frac):
        # the vehicle steers until its *estimated* heading equals the command
        psi_prev = self.psi
        self.psi = wrap(psi_cmd - wrap(self.psi_est - self.psi))
        c = np.asarray(self.current())
        vg = self.k_speed * frac * SPEED * np.array([np.cos(self.psi), np.sin(self.psi)]) + c
        self.true += vg * TICK_S
        d = float(np.hypot(*vg) * TICK_S)
        self.since_fix += d
        self.ticks += 1
        # sensors
        omega = wrap(self.psi - psi_prev) / TICK_S
        gyro = omega + self.b_g + self.rng.normal(0, self.s_g)
        compass = wrap(self.psi + self.b_c + self.rng.normal(0, self.s_c))
        lost = self.rng.random() < self.dropout(*self.true)
        self.dropped += lost
        cp, sp = np.cos(self.psi), np.sin(self.psi)
        v_body = None if lost else np.array([cp * vg[0] + sp * vg[1], -sp * vg[0] + cp * vg[1]]) \
            + self.rng.normal(0, self.s_v, 2)
        nominal = np.array([frac * SPEED, 0.0])
        # estimators
        if self.mode == "perfect":
            self.est, self.psi_est = self.true.copy(), self.psi
        elif self.mode == "dr":
            self.psi_est = compass
            v = nominal if v_body is None else v_body
            ce, se = np.cos(compass), np.sin(compass)
            self.est = self.est + TICK_S * np.array([ce * v[0] - se * v[1], se * v[0] + ce * v[1]])
        else:
            self._ekf_predict(gyro, frac * SPEED)
            if v_body is not None:
                self._ekf_dvl(v_body, frac * SPEED)
            self._ekf_compass(compass)
        return d

    def _surface(self):
        self.since_fix = 0.0
        self.fixes += 1
        z = self.true + self.rng.normal(0, self.gps_sd, 2)
        if self.mode == "dr":
            self.est = z
        elif self.mode == "ekf":
            H = np.zeros((2, 7))
            H[0, 0] = H[1, 1] = 1.0
            self._ekf_update(z - self.s[:2], H, np.eye(2) * self.gps_sd ** 2)
        return self.surface_cost

    # ------------------------------------------------------------------- EKF
    def _ekf_predict(self, gyro, U):
        x, y, psi, bg, bc, cx, cy = self.s
        dt = TICK_S
        c, s = np.cos(psi), np.sin(psi)
        self.s = np.array([x + (U * c + cx) * dt, y + (U * s + cy) * dt,
                           wrap(psi + (gyro - bg) * dt), bg, bc, cx, cy])
        F = np.eye(7)
        F[0, 2], F[1, 2] = -U * s * dt, U * c * dt
        F[0, 5] = F[1, 6] = dt
        F[2, 3] = -dt
        su = self.speed_err * max(U, 0.1)                  # speed-through-water uncertainty
        Q = np.diag([(su * dt) ** 2, (su * dt) ** 2, (self.s_g * dt) ** 2,
                     (self.prior_bg * 1e-3) ** 2, np.radians(0.01) ** 2,
                     (0.002 * dt) ** 2, (0.002 * dt) ** 2])   # current drifts slowly
        self.P = F @ self.P @ F.T + Q
        self.est, self.psi_est = self.s[:2].copy(), self.s[2]

    def _ekf_dvl(self, z, U):
        """DVL: ground velocity in the vehicle frame = (U, 0) + current rotated into the vehicle frame."""
        _, _, psi, _, _, cx, cy = self.s
        c, s = np.cos(psi), np.sin(psi)
        h = np.array([U + cx * c + cy * s, -cx * s + cy * c])
        H = np.zeros((2, 7))
        H[0, 2], H[1, 2] = -cx * s + cy * c, -cx * c - cy * s
        H[0, 5], H[0, 6] = c, s
        H[1, 5], H[1, 6] = -s, c
        R = np.eye(2) * (self.s_v ** 2 + (self.speed_err * U) ** 2)   # thrust-speed error enters here too
        self._ekf_update(z - h, H, R)

    def _ekf_compass(self, z):
        H = np.array([[0, 0, 1.0, 0, 1.0, 0, 0]])
        self._ekf_update(np.array([wrap(z - self.s[2] - self.s[4])]), H, np.array([[self.s_c ** 2]]))

    def _ekf_update(self, innov, H, R):
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ innov
        self.s[2] = wrap(self.s[2])
        I_KH = np.eye(7) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T      # Joseph form, keeps P symmetric
        self.est, self.psi_est = self.s[:2].copy(), self.s[2]

    # ------------------------------------------------------------ properties
    @property
    def estimate(self):
        return np.asarray(self.est, float)

    @property
    def error(self):
        return float(np.hypot(*(self.estimate - self.true)))

    @property
    def sigma(self):
        """1-sigma horizontal position uncertainty the filter believes (EKF only)."""
        return float(np.sqrt(self.P[0, 0] + self.P[1, 1])) if self.mode == "ekf" else np.nan


# old name, so older scripts still run
def DeadReckoning(x, y, rng, **kw):
    return Navigator(x, y, rng, mode=kw.pop("mode", "dr"), **kw)
