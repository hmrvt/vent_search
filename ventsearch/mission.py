"""
mission.py: one simulated dive.

Loop: ask the planner for the next waypoint, drive there in small steps, take
a reading at every step, update the belief map with the reading tagged at the
ESTIMATED position (the vehicle never knows its true position), and report
vents. Stops at the distance budget or when the planner has nothing left.

Reporting a vent
  * without close-up: when a map cell reaches P >= REPORT_P (0.9), report the
    cell centre.
  * with close-up: the planner inspects any spot that reaches P_INSPECT; after
    the box, the spot is reported if the map there has reached REPORT_P, at
    the position fitted by pinpoint.locate(). Spots that reach REPORT_P later
    are fitted and reported then.
  After the dive the final map is also read at P >= FINAL_P, as an analyst would.

Scoring (truth only, after the dive): each report, in time order, is matched
to the nearest true vent. Within R metres of a vent not yet found: a find;
within R of one already found: a duplicate; otherwise: a false report.
Scored at R = 5, 10, 15 and 25 m. The headline is R = 10 m: with vents 29-48 m
apart and the true positions themselves uncertain by several metres (diver
GPS, hot points merged within 20 m), much tighter is not a fair test and much
looser credits reports halfway between vents.
"""
import numpy as np
from .belief import OccupancyGrid
from .nav import Navigator
from .planners import STEP_M
from .plume import true_signal, THRESH, kernel
from .pinpoint import locate, circular_mean

REPORT_P = 0.9
FINAL_P = 0.5
RADII = (5, 10, 15, 25)
HEADLINE_R = 10
FIT_RADIUS = 25.0
RECENTRE_M = 8.0
CURRENT_MS = 0.08          # bottom current speed (m/s); it pushes the vehicle as well as the plumes
BUBBLE_DROP_P = 0.7        # chance per second that the DVL loses bottom lock right over a vent
BUBBLE_R_M = 8.0           # ... falling off over this distance


def dvl_dropout(field):
    """DVL bottom lock is lost in the bubble streams over vents."""
    vx, vy = field.vents.x.values, field.vents.y.values

    def p(x, y):
        r2 = ((vx - x) ** 2 + (vy - y) ** 2).min()
        return BUBBLE_DROP_P * np.exp(-0.5 * r2 / BUBBLE_R_M ** 2)
    return p


class Current:
    """Bottom current direction: a slow random walk around a mean heading.
    The vehicle measures it (e.g. with its DVL/ADCP) with some error."""

    def __init__(self, rng, mean_deg=None, walk_deg_per_km=25.0, meas_sd_deg=10.0):
        self.rng = rng
        self.theta = np.radians(rng.uniform(0, 360) if mean_deg is None else mean_deg)
        self.walk = np.radians(walk_deg_per_km)
        self.meas = np.radians(meas_sd_deg)

    def step(self, d):
        self.theta += self.rng.normal(0, self.walk * np.sqrt(d / 1000))

    def measured(self):
        return self.theta + self.rng.normal(0, self.meas)


def score(reports, vents, R):
    """reports: list of (x, y, distance_travelled). Returns finds, duplicates, false, first-find distance."""
    found, dup, false, first = set(), 0, 0, np.nan
    for x, y, dist in reports:
        d = np.hypot(vents[:, 0] - x, vents[:, 1] - y)
        j = int(np.argmin(d))
        if d[j] <= R and j not in found:
            found.add(j)
            if np.isnan(first):
                first = dist
        elif d[j] <= R:
            dup += 1
        else:
            false += 1
    return len(found), dup, false, first


def run_mission(field, planner, seed, budget_m=15000.0, start=None, prior=None,
                current_deg=None, nav_kw=None, keep_track=False, grid_kw=None):
    rng = np.random.default_rng(seed)
    start = np.array(start if start is not None else (field.x0 + 20, field.y0 + 20), float)
    cur = Current(rng, current_deg)
    nav = Navigator(*start, rng, dropout=dvl_dropout(field),
                    current=lambda: CURRENT_MS * np.array([np.cos(cur.theta), np.sin(cur.theta)]),
                    **(nav_kw or {}))
    nav_errs = []
    grid = OccupancyGrid(field, **(grid_kw or {}))
    if prior is not None:
        grid.set_prior(prior)
    closeup = getattr(planner, "closeup", False)
    vents = field.vents[["x", "y"]].to_numpy()
    reports, track, reads = [], [], []          # reads: est x, est y, value, measured current
    unreported = []                             # inspected spots not yet reported
    dist = 0.0

    known_q = []                                 # (x, y, fitted strength) of reported vents

    def report(x, y, q=None):
        reports.append((x, y, dist))
        if q is not None:
            known_q.append((x, y, q))
        grid.mask[np.hypot(field.gx - x, field.gy - y) <= 20.0] = False
        grid.known.append((x, y))

    def fit(c):
        """Fit a source near c to the readings around it, after subtracting the
        expected plumes of vents already reported (with their fitted strengths)."""
        R = np.array(reads)
        near = np.hypot(R[:, 0] - c[0], R[:, 1] - c[1]) <= FIT_RADIUS
        if near.sum() < 10:
            return c, None
        x, y, v, th = R[near].T
        for kx, ky, kq in known_q:
            if np.hypot(kx - c[0], ky - c[1]) < 80:
                v = v - kq * kernel(x - kx, y - ky, th)
        (fx, fy), q, _ = locate(x, y, v, circular_mean(th), c)
        return (fx, fy), q

    def fit_and_report(c):
        (x, y), q = fit(c)
        report(x, y, q)

    def local_p(c, r=15.0):
        near = (np.hypot(field.gx - c[0], field.gy - c[1]) <= r) & grid.mask
        return grid.p[near].max() if near.any() else 0.0

    while dist < budget_m:
        wp = planner.next_leg(nav.estimate, grid, cur.measured())
        if wp is None:
            break
        step = getattr(planner, "step", STEP_M)
        vec = np.asarray(wp) - nav.estimate
        n = max(1, int(np.hypot(*vec) // step))
        for _ in range(n):
            d = nav.move(*(vec / n))               # includes the cost of surfacing for GPS
            dist += d
            cur.step(d)
            nav_errs.append(nav.error)
            val = true_signal(field, *nav.true, cur.theta, rng)
            th = cur.measured()
            grid.update(*nav.estimate, th, val > THRESH)
            reads.append((*nav.estimate, val, th))
            if keep_track:
                track.append((*nav.true, *nav.estimate, val > THRESH))
            if not closeup:
                for x, y, p in grid.declare(REPORT_P):
                    reports.append((x, y, dist))
            if dist >= budget_m:
                break
        if closeup:
            if planner.pending is not None and not planner.queue:      # box finished
                c = planner.pending
                (fx, fy), _ = fit(c)
                if not planner.recentred and np.hypot(fx - c[0], fy - c[1]) > RECENTRE_M:
                    planner.recentre((fx, fy), cur.measured())             # vent near the box edge: look again
                else:
                    unreported.append((fx, fy))
                    planner.pending = None
            for c in list(unreported):
                if local_p(c) >= REPORT_P:
                    fit_and_report(c)
                    unreported.remove(c)

    # End-of-mission map, read at a looser threshold (same rule for every planner).
    final = list(reports) + [(x, y, dist) for x, y, _ in grid.declare(FINAL_P)]

    out = dict(planner=planner.name, seed=seed, distance_m=dist, n_vents=len(vents),
               reports=len(reports), nav_error_end_m=nav.error, gps_fixes=nav.fixes,
               nav_error_mean_m=float(np.mean(nav_errs)), nav_error_p90_m=float(np.percentile(nav_errs, 90)),
               dvl_dropout_share=nav.dropped / max(nav.ticks, 1))
    for R in RADII:
        f, dup, fa, first = score(reports, vents, R)
        out.update({f"found_{R}": f, f"dup_{R}": dup, f"false_{R}": fa, f"first_{R}": first})
    f, _, fa, _ = score(final, vents, HEADLINE_R)
    out.update({f"found_final_{HEADLINE_R}": f, f"false_final_{HEADLINE_R}": fa})
    errs = [np.hypot(vents[:, 0] - x, vents[:, 1] - y).min() for x, y, _ in reports]
    out["median_error_m"] = float(np.median(errs)) if errs else np.nan
    out["errors"] = errs
    if keep_track:
        out.update(track=np.array(track), reports_xy=reports, grid=grid.p)
    return out
