"""
plume.py: what the AUV's sensor reads, and what the AUV *thinks* it should read.

Two models on purpose:
  * TRUE plume (used by the simulator): every vent with its own strength, the
    real current (which wanders), turbulent intermittency, sensor noise and a
    weak local signal from diffuse warm sediment (the source of false alarms).
  * The vehicle's MODEL (used by the belief map): a spread of possible vent
    strengths (it does not know how strong each vent is),
    the current as the vehicle measures it (with error), no knowledge of the
    diffuse field. The gap between the two is deliberate: a filter that only
    works when its model is perfect is not worth much.

Plume shape: a near-bottom 2D plume. Downstream of a source it spreads
sideways (sigma grows with distance) and fades (dilution + degassing);
around the source there is a small halo that reaches a little way upstream.
Units are arbitrary "tracer units": read it as an ORP, CO2 or temperature
anomaly. The detection threshold is what matters.
"""
import numpy as np
from math import erf, sqrt

SIGMA0 = 6.0        # m, plume half-width at the source
SPREAD = 0.15       # m of extra half-width per m downstream
DECAY_M = 150.0     # m, e-folding distance of the signal downstream
HALO_M = 8.0        # m, upstream/around-source halo

NOISE_ADD = 0.15    # additive sensor noise (tracer units)
INTERMIT = 0.6      # sd of log-normal intermittency (puffy plumes)
THRESH = 0.5        # detection threshold
BG_GAIN = 0.004     # diffuse-sediment signal per degC above ambient

Q_NOMINAL = 2.0     # the vehicle's assumed vent strength
# Strengths the vehicle allows for, equally likely. (Q_NOMINAL,) = "all vents alike".
# A spread, e.g. (1.5, 3.0, 6.0), says "I don't know how strong vents are".
# Default is the spread: tuning.py shows that assuming "all vents alike" puts
# strong vents' plumes in the wrong place and roughly doubles false reports.
Q_SET = (1.5, 3.0, 6.0)


def kernel(dx, dy, theta):
    """Relative concentration at offset (dx, dy) from a source, current toward angle theta (rad)."""
    ux, uy = np.cos(theta), np.sin(theta)
    s = dx * ux + dy * uy            # downstream distance
    c = -dx * uy + dy * ux           # cross-stream distance
    sd = np.where(s > 0, s, 0.0)
    sig = SIGMA0 + SPREAD * sd
    plume = np.where(s > 0, (SIGMA0 / sig) * np.exp(-0.5 * (c / sig) ** 2 - sd / DECAY_M), 0.0)
    halo = np.exp(-0.5 * (dx ** 2 + dy ** 2) / HALO_M ** 2)
    return np.maximum(plume, halo)


def true_signal(field, x, y, theta, rng):
    v = field.vents
    mean = float((v.strength.values * kernel(x - v.x.values, y - v.y.values, theta)).sum())
    puff = np.exp(rng.normal(0, INTERMIT) - INTERMIT ** 2 / 2)
    bg = BG_GAIN * max(field.sample_grid(field.t_sed, x, y) - 22.0, 0.0)
    return mean * puff + bg + rng.normal(0, NOISE_ADD)


def _phi(z):
    return 0.5 * (1 + np.vectorize(erf)(z / sqrt(2)))


P_FALSE_ALARM = float(1 - _phi(np.array(THRESH / NOISE_ADD)))
P_FA_MODEL = max(P_FALSE_ALARM, 0.02)   # the vehicle allows for some unmodelled clutter


def p_detect_model(k):
    """Vehicle's belief: P(reading > threshold | a vent at relative strength k),
    averaged over the vent strengths in Q_SET."""
    k = np.asarray(k)
    out = 0.0
    for q in Q_SET:
        with np.errstate(divide="ignore"):
            z = (np.log(np.maximum(q * k, 1e-9)) - np.log(THRESH)) / INTERMIT
        out = out + 0.5 * (1 + np.tanh(z * 0.8))
    return np.clip(0.95 * out / len(Q_SET), 0.0, 0.95)
