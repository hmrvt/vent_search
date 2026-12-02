"""
belief.py: the AUV's probability map of where vents are.

An occupancy grid: each cell j holds p_j = P(a vent in cell j). This is the
approach of Jakuba & Yoerger (2008) for hydrothermal plume mapping with AUVs.

A reading is reduced to detect / no-detect. If cell j holds a vent, the
vehicle expects a detection at x with probability d_j(x) (plume.p_detect_model
on the plume kernel from j to x, using the current the vehicle measured).
With false-alarm rate a:
    P(no detect | map) = (1 - a) * prod_j (1 - d_j)^{m_j}

The exact posterior couples all cells, so we use the standard mean-field
update: each cell is updated with every other cell replaced by its current
probability,
    P(z | m_j = 1) and P(z | m_j = 0), with  prod_{k != j} (1 - p_k d_k).
No-detections push probability out of every cell that should have been seen;
detections push it into the cells upstream that could explain them.
"""
import numpy as np
from .plume import kernel, p_detect_model, P_FA_MODEL

EPS = 1e-9


def entropy(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


class OccupancyGrid:
    def __init__(self, field, expected_vents=10.0, pfa=P_FA_MODEL, explain_away=True):
        self.f = field
        n = field.gx.size
        self.p = np.full(field.shape, expected_vents / n)
        self.pfa = pfa
        self.mask = np.ones(field.shape, bool)   # False = already declared
        # explain_away: once a vent is reported, treat it as a KNOWN source, so
        # detections it can explain no longer pull probability into nearby cells.
        self.explain_away = explain_away
        self.known = []                          # (x, y) of reported vents

    def _known_factor(self, x, y, theta):
        """P(no detection from the known vents) at (x, y)."""
        if not (self.explain_away and self.known):
            return 1.0
        k = np.array(self.known)
        return float(np.prod(1 - p_detect_model(kernel(x - k[:, 0], y - k[:, 1], theta))))

    def set_prior(self, weight, expected_vents=10.0):
        """Prior proportional to a weight map, scaled so the expected number of vents is kept."""
        w = np.asarray(weight, float)
        self.p = np.clip(expected_vents * w / w.sum(), 1e-6, 0.5)

    def detect_probs(self, x, y, theta):
        return p_detect_model(kernel(x - self.f.gx, y - self.f.gy, theta))

    def _active(self, x, y, theta):
        """Flat indices of cells that could affect a reading at (x, y), and their d_j.
        Cells with d_j ~ 0 are unchanged by the reading, so we skip them."""
        d = self.detect_probs(x, y, theta).ravel()
        idx = np.flatnonzero(d > 1e-4)
        return idx, d[idx]

    @staticmethod
    def _posteriors(p, d, pfa, known=1.0):
        """Return P(z=1), posterior if z=0, posterior if z=1 (mean-field).
        known = P(no detection from already-known vents)."""
        q = np.clip(1 - p * d, EPS, 1.0)
        L = np.log(q).sum()
        rest = np.exp(L - np.log(q))                  # prod over k != j
        nd1 = (1 - pfa) * known * (1 - d) * rest      # P(z=0 | m_j=1)
        nd0 = (1 - pfa) * known * rest                # P(z=0 | m_j=0)
        pz0 = (1 - pfa) * known * np.exp(L)
        post0 = p * nd1 / np.maximum(p * nd1 + (1 - p) * nd0, EPS)
        post1 = p * (1 - nd1) / np.maximum(p * (1 - nd1) + (1 - p) * (1 - nd0), EPS)
        return 1 - pz0, post0, post1

    def update(self, x, y, theta, detected):
        idx, d = self._active(x, y, theta)
        if idx.size == 0:
            return
        flat = self.p.ravel()                         # view
        _, post0, post1 = self._posteriors(flat[idx], d, self.pfa, self._known_factor(x, y, theta))
        flat[idx] = np.clip(post1 if detected else post0, 1e-6, 1 - 1e-6)

    def info_gain(self, x, y, theta):
        """Expected entropy reduction (bits) from one reading at (x, y)."""
        idx, d = self._active(x, y, theta)
        if idx.size == 0:
            return 0.0
        p = self.p.ravel()[idx]
        pz1, post0, post1 = self._posteriors(p, d, self.pfa, self._known_factor(x, y, theta))
        w = self.mask.ravel()[idx]
        h_now = entropy(p)[w].sum()
        h_next = (1 - pz1) * entropy(post0)[w].sum() + pz1 * entropy(post1)[w].sum()
        return float(h_now - h_next)

    def declare(self, threshold=0.9, radius=20.0):
        """Cells confident enough to report as a vent. Masks a radius around each."""
        out = []
        cand = np.where(self.mask & (self.p >= threshold))
        for iy, ix in sorted(zip(*cand), key=lambda t: -self.p[t]):
            if not self.mask[iy, ix]:
                continue
            x, y = self.f.gx[iy, ix], self.f.gy[iy, ix]
            out.append((x, y, self.p[iy, ix]))
            self.known.append((x, y))
            near = np.hypot(self.f.gx - x, self.f.gy - y) <= radius
            self.mask[near] = False
        return out
