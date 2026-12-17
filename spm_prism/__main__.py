"""Score a 4K or 7K osu!mania chart with SPM Prism."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

from . import __version__


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("chart", type=Path, nargs="?", help="Path to an .osu chart")
    which.add_argument("--demo", action="store_true", help="Score a built-in synthetic 4K chart")
    p.add_argument("--rate", type=float, default=1.0, help="Playback rate (default: 1.0)")
    p.add_argument("--json", action="store_true", help="Emit a single JSON record")
    p.add_argument("--version", action="version", version=f"SPM Prism {__version__}")
    a = p.parse_args(argv)
    if not math.isfinite(a.rate) or a.rate <= 0:
        p.error("--rate must be finite and greater than zero")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    from ._chart import demo_text
    from . import score, score_text

    name = "synthetic demo" if a.demo else str(a.chart)
    try:
        result = score_text(demo_text(), a.rate) if a.demo else score(a.chart, a.rate)
    except (OSError, ValueError, OverflowError) as exc:
        if a.json:
            print(json.dumps(dict(chart=name, error=str(exc))))
        else:
            print(f"SPM Prism: {name}: {exc}", file=sys.stderr)
        return 1
    if a.json:
        print(json.dumps(dict(chart=name, prism_version=__version__, **result), allow_nan=False))
    else:
        print(f"{name} · {result['keys']}K · {a.rate:g}×")
        print(f"Prism {__version__}   {result['rating']:.3f} {result['unit']}")
        print(f"R127    {result['r127']:.3f}   GestSev   {result['neural']:.3f}")
        if result["extrapolated"]:
            print("Outside at least one member’s calibration range.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
