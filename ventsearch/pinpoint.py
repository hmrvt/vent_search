"""
pinpoint.py: the close-up stage. Where exactly is the vent?

The coarse map (10 m cells, detect / no-detect readings) can say "there is a
vent around here" but not much better than a cell. Real vent searches use a
nested strategy (German et al. 2008): once the plume has been traced to a
small area, the vehicle flies a tight pattern there and pins the source down.

Here the vehicle flies a 30 x 30 m box of cross-current lines, 5 m apart,
reading every 2.5 m, and then fits the plume model to the actual reading
VALUES (not just detect / no-detect):

    reading ~ Q * kernel(position - source, current) * puff + noise

over a 1 m grid of candidate source positions and a range of strengths Q.
Intermittent puffs are log-normal, so the fit is done on log readings.
Readings near or below the noise floor still count: a quiet spot near a
candidate source is evidence against it.
"""
import numpy as np
from .plume import kernel

FLOOR = 0.1                                # ~ noise level, keeps logs finite
Q_GRID = np.geomspace(0.5, 12.0, 14)


def circular_mean(theta):
    return float(np.arctan2(np.mean(np.sin(theta)), np.mean(np.cos(theta))))


def locate(xs, ys, vals, theta, centre, radius=20.0, res=1.0):
    """Best-fit source position (x, y) near centre, its strength, and the fit cost."""
    xs, ys, vals = map(np.asarray, (xs, ys, vals))
    ly = np.log(np.maximum(vals, 0.0) + FLOOR)
    off = np.arange(-radius, radius + res / 2, res)
    sx, sy = np.meshgrid(centre[0] + off, centre[1] + off)
    sx, sy = sx.ravel(), sy.ravel()
    K = kernel(xs[None, :] - sx[:, None], ys[None, :] - sy[:, None], theta)   # (cand, readings)
    best = (np.inf, None, None)
    for q in Q_GRID:
        cost = ((ly[None, :] - np.log(q * K + FLOOR)) ** 2).sum(1)
        i = int(np.argmin(cost))
        if cost[i] < best[0]:
            best = (cost[i], i, q)
    cost, i, q = best
    return (float(sx[i]), float(sy[i])), float(q), float(cost / len(vals))
