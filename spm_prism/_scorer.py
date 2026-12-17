"""CPU implementation of the four-member public-grade ensemble."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from . import _anchor
from ._chart import Chart, parse
from ._gesture_features import extract_events, extract_gesture_events, extract_stamina_events
from ._gesture_net import GestSev
from ._support import support_readout, valid_window

FOLDS = (1, 2, 3, 4)
WEIGHTS = Path(__file__).with_name("weights")


def neural_features(chart):
    a = chart.events
    events = extract_events(*a)
    st = extract_stamina_events(*a, mode="symmetric")
    gest = extract_gesture_events(*a)
    return np.c_[events["raw"], events["prim"], st, gest], events["is_rel"]


def apply_curve(curve, x):
    knots = np.asarray(curve["knots"], dtype=float)
    slopes = np.asarray(curve["slopes"], dtype=float)
    if x < knots[0]:
        return float(curve["value_at_first"] + slopes[0] * (x - knots[0])), True
    value = curve["value_at_first"] + np.clip(x - knots[:-1], 0., np.diff(knots)) @ slopes
    value += slopes[-1] * max(0., x - knots[-1])
    return float(value), bool(x > knots[-1])


class Scorer:
    """Load the packaged model, or a compatible bundle supplied by directory."""

    def __init__(self, model_dir=WEIGHTS):
        path = Path(model_dir)
        self.spec = json.loads((path / "curves.json").read_text(encoding="utf-8"))
        version = self.spec["format_version"]
        if version not in (1, 2):
            raise ValueError("Unsupported Prism bundle format")
        self.readout = "tanh" if version == 1 else "tanh_c1_support"
        if version == 2:
            if self.spec.get("readout") != self.readout:
                raise ValueError("Format 2 requires the C1 support readout")
            try:
                valid = all(valid_window(self.spec["folds"][str(f)][d]["support"])
                            for f in FOLDS for d in ("4k", "7k"))
            except (KeyError, TypeError, ValueError):
                valid = False
            if not valid:
                raise ValueError("Format 2 requires a valid support window for each fold and domain")
        with np.load(path / "anchor.npz", allow_pickle=False) as z:
            self.anchor_axes = {k: z[k] for k in ("tail_ix", "local_site", "macro_site")}
            self.anchor = {f: {k[2:]: z[k] for k in z.files if k.startswith(f"{f}_")} for f in FOLDS}
        with np.load(path / "normalization.npz", allow_pickle=False) as z:
            self.mu, self.sd = z["mu"], z["sd"]
        if self.mu.shape != (4, 77) or self.sd.shape != (4, 77) or not np.all(self.sd > 0):
            raise ValueError("The normalization weights do not match the 77-feature model")
        states = torch.load(path / "gesture.pt", weights_only=True, map_location="cpu")
        self.network = {}
        for f in FOLDS:
            enc = GestSev()
            enc.load_state_dict(states[str(f)], strict=True)
            self.network[f] = enc.eval()

    @torch.inference_mode()
    def gesture_member(self, features, is_release, f):
        x = ((features - self.mu[f-1]) / self.sd[f-1]).astype(np.float32)
        is_release = torch.from_numpy(is_release[None])
        mask = torch.ones_like(is_release)
        v = self.network[f](torch.from_numpy(x[None]), mask, is_release)
        return float(v["s_diff"][0]), float(v["raw_pub"][0])

    def evaluate(self, chart: Chart, *, fold=None):
        """Score a parsed chart. Set fold=1..4 only for model diagnostics."""
        if chart.keys not in (4, 7):
            raise ValueError("SPM Prism supports 4K and 7K charts")
        if fold is not None and fold not in FOLDS:
            raise ValueError("Fold must be an integer from 1 to 4")
        domain = f"{chart.keys}k"
        ids = FOLDS if fold is None else (fold,)
        geom = _anchor.prepare(chart.events, self.anchor_axes)
        clock = _anchor.clock_features(chart.events)
        x, release = neural_features(chart)
        members = []
        for f in ids:
            weights = self.anchor[f]
            raw_a = _anchor.member_raw(geom, clock, weights)
            a, outside_a = _anchor.calibrated_grade(weights[domain], raw_a)
            s, raw_b = self.gesture_member(x, release, f)
            grade = self.spec["folds"][str(f)][domain]
            b, outside_b = apply_curve(grade["curve_signed"], s)
            if self.readout == "tanh_c1_support":
                rating = float(support_readout(a, b, grade["support"]))
            else:
                c = grade["training_grade_iqr"] * self.spec["iqr_share"]
                rating = float(a + .5 * c * np.tanh((b - a) / c))
            members.append(dict(fold=f, rating=rating, r127=a, neural=b, r127_raw=raw_a,
                                neural_raw=raw_b, neural_signed=s, extrapolated=outside_a or outside_b))
        return dict(keys=chart.keys, notes=len(chart.time), holds=int(chart.is_hold.sum()),
                    unit=grade["unit"], **{k: float(np.mean([m[k] for m in members]))
                                          for k in ("rating", "r127", "neural")},
                    extrapolated=any(m["extrapolated"] for m in members),
                    models=dict(r127=self.spec["anchor"], neural=self.spec["neural"], readout=self.readout),
                    members=members)

    def score_text(self, text, rate=1.0):
        """Score .osu contents; return ratings, units, and model-member details."""
        return {**self.evaluate(parse(text, rate)), "rate": float(rate)}

    def score(self, path, rate=1.0):
        """Score a UTF-8 .osu file."""
        return self.score_text(Path(path).read_text(encoding="utf-8-sig"), rate)


@lru_cache(maxsize=1)
def default_scorer():
    return Scorer()
