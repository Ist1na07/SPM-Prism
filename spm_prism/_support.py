"""Smooth observed-grade support for the correction, not the anchor."""
from math import isfinite

import numpy as np


def valid_window(window):
    lo, hi, h, c = (window[k] for k in ("lo", "hi", "h", "c"))
    return all(isfinite(v) for v in (lo, hi, h, c)) and 0. < h <= .5 * (hi - lo) and c > 0.


def project_to_window(x, lo, hi, h):
    # Algebraically lo + huber_pos(x-lo) - huber_pos(x-hi), with exact
    # constant tails and no subtraction of large, nearly equal values.
    x = np.asarray(x, dtype=float)
    low = lo + (np.clip(x - lo, -h, h) + h)**2 / (4. * h)
    high = hi - (h - np.clip(x - hi, -h, h))**2 / (4. * h)
    return np.where(x <= lo + h, low, np.where(x >= hi - h, high, x))


def support_readout(anchor, neural, window):
    lo, hi, h, c = (window[k] for k in ("lo", "hi", "h", "c"))
    a = np.asarray(anchor, dtype=float)
    d = project_to_window(neural, lo, hi, h) - project_to_window(a, lo, hi, h)
    return a + .5 * c * np.tanh(d / c)
