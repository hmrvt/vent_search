"""
search.py: the search "brain" as an event-driven class, for the ROS 2 search node.

It does what mission.py does inside its loop (map update, planning, close-up
boxes, plume fits, reports), but driven by incoming data instead of a loop:

  core.on_current(theta)          measured current direction (rad, toward)
  core.on_tracer(value)           latest tracer reading
  wp = core.on_pose(x, y)         estimated position; returns the waypoint to steer to

A reading is taken every STEP_M of estimated travel (CLOSE_STEP_M inside a
close-up box), like the offline study, so the map sees the same reading
spacing regardless of the sensor rate. Reports are in core.reports as
(x, y, distance travelled).
"""
import numpy as np

from .belief import OccupancyGrid
from .planners import InfoGain, STEP_M
from .plume import THRESH, kernel
from .pinpoint import locate, circular_mean
from .mission import REPORT_P, FIT_RADIUS, RECENTRE_M

ARRIVE_M = 2.5


class SearchCore:
    def __init__(self, field, prior=None, closeup=True, budget_m=15000.0, p_inspect=0.8):
        self.f = field
        self.grid = OccupancyGrid(field)
        if prior is not None:
            self.grid.set_prior(prior)
        self.planner = InfoGain(field, closeup=closeup, p_inspect=p_inspect)
        self.closeup = closeup
        self.budget_m = budget_m
        self.theta = 0.0
        self.value = None
        self.pos = None
        self.last_read = None
        self.dist = 0.0
        self.since_read = 0.0
        self.waypoint = None
        self.reads, self.reports, self.known_q, self.unreported = [], [], [], []
        self.done = False

    # ------------------------------------------------------------ inputs
    def on_current(self, theta):
        self.theta = float(theta)

    def on_tracer(self, value):
        self.value = float(value)

    def on_pose(self, x, y):
        p = np.array([x, y], float)
        if self.pos is not None:
            d = float(np.hypot(*(p - self.pos)))
            self.dist += d
            self.since_read += d
        self.pos = p
        if self.done:
            return None
        if self.value is not None and (self.last_read is None or
                                       self.since_read >= getattr(self.planner, "step", STEP_M)):
            self._read(x, y)
        if self.dist >= self.budget_m:
            self.done = True
            self.waypoint = None
            return None
        if self.waypoint is None or np.hypot(*(np.asarray(self.waypoint) - p)) < ARRIVE_M:
            self._leg_finished()
            wp = self.planner.next_leg(p, self.grid, self.theta)
            if wp is None:
                self.done = True
            self.waypoint = None if wp is None else (float(wp[0]), float(wp[1]))
        return self.waypoint

    # ------------------------------------------------------------ internals
    def _read(self, x, y):
        self.grid.update(x, y, self.theta, self.value > THRESH)
        self.reads.append((x, y, self.value, self.theta))
        self.last_read = (x, y)
        self.since_read = 0.0
        if not self.closeup:
            for rx, ry, _ in self.grid.declare(REPORT_P):
                self.reports.append((rx, ry, self.dist))

    def _report(self, x, y, q=None):
        self.reports.append((float(x), float(y), self.dist))
        if q is not None:
            self.known_q.append((x, y, q))
        self.grid.mask[np.hypot(self.f.gx - x, self.f.gy - y) <= 20.0] = False
        self.grid.known.append((x, y))

    def _fit(self, c):
        if not self.reads:
            return c, None
        R = np.array(self.reads)
        near = np.hypot(R[:, 0] - c[0], R[:, 1] - c[1]) <= FIT_RADIUS
        if near.sum() < 10:
            return c, None
        x, y, v, th = R[near].T
        for kx, ky, kq in self.known_q:
            if np.hypot(kx - c[0], ky - c[1]) < 80:
                v = v - kq * kernel(x - kx, y - ky, th)
        (fx, fy), q, _ = locate(x, y, v, circular_mean(th), c)
        return (fx, fy), q

    def _local_p(self, c, r=15.0):
        g = self.grid
        near = (np.hypot(self.f.gx - c[0], self.f.gy - c[1]) <= r) & g.mask
        return g.p[near].max() if near.any() else 0.0

    def _leg_finished(self):
        if not self.closeup:
            return
        pl = self.planner
        if pl.pending is not None and not pl.queue:            # close-up box finished
            c = pl.pending
            (fx, fy), _ = self._fit(c)
            if not pl.recentred and np.hypot(fx - c[0], fy - c[1]) > RECENTRE_M:
                pl.recentre((fx, fy), self.theta)
            else:
                self.unreported.append((fx, fy))
                pl.pending = None
        for c in list(self.unreported):
            if self._local_p(c) >= REPORT_P:
                (x, y), q = self._fit(c)
                self._report(x, y, q)
                self.unreported.remove(c)

    # ------------------------------------------------------------ outputs
    @property
    def mode(self):
        return "close-up" if getattr(self.planner, "pending", None) is not None else "search"
