"""Parse the 4K or 7K osu!mania note clock."""
from dataclasses import dataclass
import math

import numpy as np

LANES = {4: (1, 2, 4, 5), 7: tuple(range(7))}


@dataclass(frozen=True)
class Chart:
    time: np.ndarray
    lane: np.ndarray
    is_hold: np.ndarray
    end: np.ndarray
    od: float
    keys: int

    @property
    def events(self):
        return self.time, self.lane, self.is_hold, self.end, self.od


def parse(text, rate=1.0):
    """Parse mania notes onto a seven-slot physical lane chart."""
    rate = float(rate)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Rate must be finite and greater than zero")
    meta, notes, section = {}, [], ""
    for line in text.lstrip("\ufeff").splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("["):
            section = line
            continue
        if section in ("[General]", "[Difficulty]"):
            k, delim, v = line.partition(":")
            if delim:
                meta[k.strip()] = v.strip()
        elif section == "[HitObjects]":
            row = line.split(",")
            if len(row) < 5:
                raise ValueError("Incomplete hit object")
            x, t, kind = float(row[0]), float(row[2]), int(row[3])
            if not kind & 129:
                raise ValueError("Expected a mania tap or hold")
            if kind & 128 and len(row) < 6:
                raise ValueError("Missing hold endpoint")
            end = float(row[5].split(":", 1)[0]) if kind & 128 else t
            if not all(math.isfinite(v) for v in (x, t, end)) or not 0 <= x <= 512 or end < t:
                raise ValueError("Invalid time, lane, or hold endpoint")
            notes.append((t, int(x), end))
    if float(meta.get("Mode", -1)) != 3:
        raise ValueError("Expected an osu!mania chart (Mode: 3)")
    keys = float(meta.get("CircleSize", 0))
    if keys not in LANES:
        raise ValueError("SPM Prism supports 4K and 7K charts")
    keys = int(keys)
    od = float(meta.get("OverallDifficulty", 5.))
    if not 0 <= od <= 10.:
        raise ValueError("OverallDifficulty must be between 0 and 10")
    if len(notes) < 2:
        raise ValueError("Chart needs at least two notes")
    t, x, end = np.asarray(sorted(notes, key=lambda n: n[:2])).T
    lane = np.array(LANES[keys], dtype=np.int64)[np.minimum((x*keys/512).astype(int), keys-1)]
    if t[0] == t[-1] and not (np.any(end > t) and np.any(lane != lane[0])):
        raise ValueError("Chart needs multiple onsets or a multi-lane chord with a positive-duration hold")
    if rate != 1.:
        od = (64. - (64. - 3.*od)/rate)/3.
    time, ends = t/rate, end/rate
    if not math.isfinite(od) or not np.all(np.isfinite(time)) or not np.all(np.isfinite(ends)):
        raise ValueError("Rate puts the chart clock outside the numerical range")
    return Chart(time, lane, end > t, ends, od, keys)


def demo_text():
    """A built-in chart with rolls, chords and holds; no external charts."""
    lines = ["osu file format v14", "[General]", "Mode:3", "[Difficulty]",
             "CircleSize:4", "OverallDifficulty:8", "[HitObjects]"]
    for i in range(160):
        t = 1000 + 102*i
        x = 64 + 128*(0, 1, 3, 2, 1, 3, 0, 2)[i % 8]
        lines.append(f"{x},192,{t},1,0")
        if i % 16 == 0:
            lines.append(f"320,192,{t},128,0,{t+150}:0:0:0:0:")
        if i % 8 == 4:
            lines.append(f"64,192,{t},1,0")
    return "\n".join(lines)
