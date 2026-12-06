"""融合波形和接触式用同一种峰间隔。缺读出是 None，不是 0。"""

import sys
from pathlib import Path

import numpy as np

EXP3 = Path(__file__).resolve().parent.parent / "exp003_region_arrival"
if str(EXP3) not in sys.path:
    sys.path.insert(0, str(EXP3))

from signals import bandpass, peak_times  # noqa: E402


def interval_bpm(series, fs=30.0):
    banded = bandpass(np.asarray(series, dtype=np.float64), fs, 0.7, 3.0)
    if banded.size < 8 or not np.any(np.isfinite(banded)):
        return None
    if float(np.nanmax(banded)) < -float(np.nanmin(banded)):
        banded = -banded
    times = peak_times(banded, fs, 0.33)
    if len(times) < 2:
        return None
    intervals = np.diff(np.asarray(times, dtype=np.float64))
    intervals = intervals[np.isfinite(intervals) & (intervals > 1e-6)]
    if intervals.size == 0:
        return None
    return float(60.0 / np.median(intervals))
