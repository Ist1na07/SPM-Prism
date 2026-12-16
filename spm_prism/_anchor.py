"""R127 chart preparation and the frozen kernel correction."""
import numpy as np

from . import _anchor_kernels as k
from . import _clock


def prepare(chart, axes):
    t, l, held, end, od = chart
    # Keep the established numerical order of simultaneous notes.
    t, l, held, end, _ = k.canonical_fast(t, l, held, end)
    j = np.flatnonzero(held)
    j = j[np.lexsort((l[j], end[j]))]
    ends, lanes = end[j], l[j]
    g, hi, ti, dt = k.fused_clock(t, ends)
    sg = k.envelope(g, t, l, np.ones(len(t)), 13.)
    dur = ends - t[j]
    formed = k.formation(dur)
    od_s = (12. + 3. * np.logaddexp(0., (52. - 3. * od) / 3.)) / 1000.
    counts = k.shared_site_counts(g, t, l, end, j, hi, ti)
    rg = k.envelope(g, ends, lanes, formed, 30.)
    head, tail, _ = k.micro_primitives_live(g, t, l, end, ends, lanes, j, hi, ti, od, sg, rg, counts)
    tail_ix = axes["tail_ix"]
    response = (k.smooth_decay_response(k.tail_ode2d(tail, ti, dt, tail_ix), dt)
                if len(ti) else np.zeros((len(dt), len(tail_ix) + 1)))
    jxp = k.calculus(g, l, hi, hi[j], ti, lanes, sg, formed, dur, float(od_s))
    motion = k.kinetic_v11(g, t, l, od)
    fingers = k.delayed_fingers(t, l)
    a, mass, rows, hold, heads, body = k.fields_v20(g, t, l, end, j, hi, ti, head, motion, sg, counts)
    a = k.smooth_decay_response(a, dt)
    x = np.zeros((len(dt), 13))
    x[:, 2], x[:, 6], x[:, 9], x[:, 10], x[:, 11] = motion[:, 2], a[:, 3], hold, a[:, 5], motion[:, 6]
    x[:, 12] = -np.expm1(-a[:, 0] / 6.)
    x, _, _, h, reading, *_ = k.summary(head, tail, hi, ti, dt, rows, sg, heads, x, fingers,
                                      axes["local_site"], axes["macro_site"])
    reading[:, 4] /= 1. + reading[:, 4]
    return x, h, body, jxp, reading, response, np.full(len(dt), .040 / od_s), dt, mass


def clock_features(chart):
    t, l, held, end, od = chart

    def order(col):
        i = np.lexsort((end, held, col, t))
        return t[i], col[i], held[i], end[i]

    # The learned residual uses its own historically bytewise ordering.
    canonical = min(order(l), order(6 - l), key=lambda arrays: tuple(v.tobytes() for v in arrays[1:]))
    return _clock.extract(*canonical, od)


def member_raw(geometry, clock, weights):
    p_out, sustained, long_note, beta, floor, n0 = weights["root"]
    a, _, _ = k.evaluate(*geometry, weights["capacity"], p_out)
    mass = geometry[-1]
    n = mass.sum()
    field = k.field(a[11], a[12], a[2], sustained, long_note)
    base = np.expm1(k.clog_root(field, mass, beta, floor)) * n / (n + n0)
    z = np.log1p(base)
    j = _clock.pair_features(np.array([[z, clock[-1]]]), weights["center"], weights["spread"], weights["rho"])
    replay = float(j[0] @ weights["tilt"])
    residual = float(_clock.adjust(clock[:-1], weights)[0])
    raw = float(np.expm1(z + residual + replay))
    if not np.isfinite(raw) or raw <= 0:
        raise ValueError("Chart is outside the positive R127 model domain")
    return raw


def calibrated_grade(curve, x):
    knots, slopes, offset = curve[0], curve[1, 1:], curve[1, 0]
    value = offset + np.clip(x - knots[:-1], 0., np.diff(knots)) @ slopes
    value += slopes[0] * min(0., x - knots[0]) + slopes[-1] * max(0., x - knots[-1])
    return float(value), bool(x < knots[0] or x > knots[-1])
