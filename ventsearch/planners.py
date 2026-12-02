"""
planners.py: where to go next.

Lawnmower: the standard survey. Parallel lines across the box, fixed spacing.
It ignores what it measures.

InfoGain: adaptive. From the current (estimated) position, consider legs in
N_HEADINGS directions at a few lengths. Score each leg by the expected
information (bits) its readings would give about the vent map, per metre
travelled, and take the best. Legs leaving the box or into water shallower
than MIN_DEPTH are not allowed. If nothing nearby is worth anything it jumps
to the most uncertain region of the map.

InfoGain(closeup=True) adds the close-up stage: when a map cell reaches
P_INSPECT and that spot has not been inspected, the planner flies a
30 x 30 m box of cross-current lines over it (readings every CLOSE_STEP_M)
and hands the spot to the mission to pinpoint (see pinpoint.py).
"""
import numpy as np

STEP_M = 5.0            # distance between sensor readings
CLOSE_STEP_M = 2.5      # ... during a close-up box
MIN_DEPTH = 1.5


class Lawnmower:
    name = "lawnmower"
    step = STEP_M
    pending = None

    def __init__(self, field, spacing=50.0, start="south"):
        f = field
        ys = np.arange(f.y0 + spacing / 2, f.y1, spacing)
        pts = []
        for i, y in enumerate(ys):
            xa, xb = (f.x0 + 5, f.x1 - 5) if i % 2 == 0 else (f.x1 - 5, f.x0 + 5)
            pts += [(xa, y), (xb, y)]
        self.waypoints = pts
        self.i = 0

    def next_leg(self, pos, grid, theta_est):
        if self.i >= len(self.waypoints):
            return None
        wp = self.waypoints[self.i]
        self.i += 1
        return wp


class InfoGain:
    name = "adaptive"

    def __init__(self, field, n_headings=16, lengths=(30.0, 80.0), samples_per_leg=3,
                 closeup=False, p_inspect=0.8, box_half=15.0, line_spacing=5.0):
        self.f = field
        self.closeup, self.p_inspect = closeup, p_inspect
        self.box_half, self.spacing = box_half, line_spacing
        self.queue, self.pending, self.inspected = [], None, []
        self.recentred = False
        self.step = STEP_M
        self.angles = np.linspace(0, 2 * np.pi, n_headings, endpoint=False)
        self.lengths = lengths
        self.k = samples_per_leg

    def _ok(self, x, y):
        f = self.f
        return f.inside(x, y) and f.sample_grid(f.depth, x, y) >= MIN_DEPTH

    def next_leg(self, pos, grid, theta_est):
        if self.queue:
            return self.queue.pop(0)
        self.step = STEP_M
        if self.closeup:
            c = self._candidate(grid)
            if c is not None:
                self.queue = self._box(c, theta_est)
                self.pending = c
                self.recentred = False
                self.inspected.append(c)
                if self.queue:
                    self.step = CLOSE_STEP_M
                    return self.queue.pop(0)
        best, best_score = None, 0.0
        for L in self.lengths:
            for a in self.angles:
                end = pos + L * np.array([np.cos(a), np.sin(a)])
                if not self._ok(*end):
                    continue
                pts = [pos + (i / self.k) * (end - pos) for i in range(1, self.k + 1)]
                gain = sum(grid.info_gain(px, py, theta_est) for px, py in pts) * (L / STEP_M / self.k)
                score = gain / L
                if score > best_score:
                    best, best_score = tuple(end), score
        if best is None or best_score < 1e-4:
            return self._jump(grid)
        return best

    def _candidate(self, grid):
        """Probability-weighted centre of the most likely uninspected vent spot."""
        f = self.f
        ok = grid.mask & (grid.p >= self.p_inspect)
        for cx, cy in self.inspected:
            ok &= np.hypot(f.gx - cx, f.gy - cy) > 15.0
        if not ok.any():
            return None
        iy, ix = np.unravel_index(np.argmax(np.where(ok, grid.p, 0)), grid.p.shape)
        near = (np.hypot(f.gx - f.gx[iy, ix], f.gy - f.gy[iy, ix]) <= 15.0) & grid.mask
        w = grid.p * near
        return (float((w * f.gx).sum() / w.sum()), float((w * f.gy).sum() / w.sum()))

    def recentre(self, c, theta):
        """Fly one more box, centred on a better estimate c."""
        self.queue = self._box(c, theta)
        self.pending, self.recentred = c, True
        self.inspected.append(c)
        self.step = CLOSE_STEP_M

    def _box(self, c, theta):
        """Cross-current lines over a square centred on c."""
        u = np.array([np.cos(theta), np.sin(theta)])       # downstream
        v = np.array([-u[1], u[0]])                          # cross-stream
        h, pts = self.box_half, []
        for i, a in enumerate(np.arange(-h, h + 0.1, self.spacing)):
            ends = [np.asarray(c) + a * u - h * v, np.asarray(c) + a * u + h * v]
            pts += ends if i % 2 == 0 else ends[::-1]
        return [tuple(p) for p in pts if self._ok(*p)]

    def _jump(self, grid):
        """Head for the centre of the most uncertain 100 m block."""
        from .belief import entropy
        h = entropy(grid.p) * grid.mask
        f = self.f
        b = max(1, int(100 / f.cell))
        H = np.add.reduceat(np.add.reduceat(h, np.arange(0, h.shape[0], b), 0),
                            np.arange(0, h.shape[1], b), 1)
        iy, ix = np.unravel_index(np.argmax(H), H.shape)
        y = f.ys[min(iy * b + b // 2, len(f.ys) - 1)]
        x = f.xs[min(ix * b + b // 2, len(f.xs) - 1)]
        return (x, y)
