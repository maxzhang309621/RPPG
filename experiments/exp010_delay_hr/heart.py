"""从各位置原始 RGB 的差分里读心率。

不接收时延，不用时延换算 bpm，也不做亮度、绿通道、POS、CHROM 的四权重混合。
每个片段自己求带内协方差相对全段协方差的主方向，再取 0.7–2.6 Hz 里最突出的谱峰。
谱是平的、或者没有有效位置时返回 None，不把缺读出写成 0。
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent / "exp003_region_arrival"
if str(EXP3) not in sys.path:
    sys.path.insert(0, str(EXP3))

from signals import bandpass, peak_times  # noqa: E402

FS = 30.0
SEARCH = (0.7, 2.6)


def interval_bpm(series, fs=FS):
    """和上一节相同的峰间隔。接触式对照用这个，不用谱峰顶替。"""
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


def _spectrum(series):
    values = np.asarray(series, dtype=np.float64)
    values = values - np.mean(values)
    if values.size < 8 or float(np.nanmax(np.abs(values))) <= 1e-12:
        return None, None
    window = np.hanning(values.size)
    nfft = 16384
    spectrum = np.abs(np.fft.rfft(values * window, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / FS)
    if float(np.nanmax(spectrum) - np.nanmin(spectrum)) <= 1e-12:
        return None, None
    return freqs, spectrum


def spectral_bpm(series, lo=SEARCH[0], hi=SEARCH[1]):
    """抛物线谱峰。没有局部峰、或谱是平的，返回 None，不返回 0。"""
    freqs, spectrum = _spectrum(series)
    if freqs is None:
        return None
    band = np.where((freqs >= lo) & (freqs <= hi))[0]
    if band.size < 3:
        return None
    segment = spectrum[band]
    best = None
    for index in range(1, segment.size - 1):
        if segment[index] < segment[index - 1] or segment[index] < segment[index + 1]:
            continue
        peak = int(band[index])
        left, center, right = float(spectrum[peak - 1]), float(spectrum[peak]), float(spectrum[peak + 1])
        denom = left - 2.0 * center + right
        delta = 0.0 if abs(denom) < 1e-12 else float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
        hz = float(freqs[peak] + delta * (freqs[1] - freqs[0]))
        prominence = center / (float(np.median(segment)) + 1e-12)
        if best is None or prominence > best[0]:
            best = (prominence, 60.0 * hz)
    if best is None:
        return None
    return float(best[1]), float(best[0])


def _position_matrix(fore, cheek, valid_fore, valid_cheek):
    columns = []
    for rgb, valid in ((fore, valid_fore), (cheek, valid_cheek)):
        values = np.asarray(rgb, dtype=np.float64)
        mask = np.asarray(valid, dtype=np.float64) > 0.5
        for index in range(values.shape[0]):
            if index >= mask.shape[0] or not mask[index]:
                continue
            block = values[index] - values[index].mean(axis=0, keepdims=True)
            differenced = np.diff(block, axis=0, prepend=block[:1])
            columns.append(differenced)
    if not columns:
        return None
    return np.concatenate(columns, axis=1)


def _component_waves(matrix):
    banded = np.stack([bandpass(matrix[:, column], FS, 0.7, 3.0) for column in range(matrix.shape[1])], axis=1)
    banded = banded - banded.mean(axis=0, keepdims=True)
    count = max(int(banded.shape[0]), 1)
    band_cov = (banded.T @ banded) / count
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    total = (centered.T @ centered) / count + 1e-3 * np.eye(matrix.shape[1])
    try:
        values, vectors = np.linalg.eig(np.linalg.solve(total, band_cov))
    except np.linalg.LinAlgError:
        return [banded.mean(axis=1)]
    values = np.real(values)
    vectors = np.real(vectors)
    order = np.argsort(values)[::-1]
    waves = []
    for index in order[:4]:
        waves.append(banded @ vectors[:, index])
    return waves or [banded.mean(axis=1)]


def heart_rate_bpm(fore, cheek, valid_fore, valid_cheek):
    """返回 bpm。输入里没有时延。读不出来时是 None。"""
    matrix = _position_matrix(fore, cheek, valid_fore, valid_cheek)
    if matrix is None:
        return None
    chosen = None
    chosen_score = -1.0
    for wave in _component_waves(matrix):
        found = spectral_bpm(wave)
        if found is None:
            continue
        bpm, prominence = found
        score = prominence * (0.25 if bpm < 48.0 or bpm > 180.0 else 1.0)
        if score > chosen_score:
            chosen_score = score
            chosen = float(bpm)
    return chosen


def contact_gap(cache_root):
    """训练集上，接触式自己的谱峰和它自己的峰间隔差多少。只读接触式，不读画面。"""
    errors = []
    root = Path(cache_root)
    for dataset in ("PURE", "UBFC"):
        folder = root / dataset
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.npz")):
            contact = np.asarray(np.load(path)["contact"], dtype=np.float64)
            interval = interval_bpm(contact)
            spectral = spectral_bpm(bandpass(contact, FS, 0.7, 3.0))
            if interval is None or spectral is None:
                continue
            errors.append(abs(float(spectral[0]) - float(interval)))
    if not errors:
        return {"n": 0}
    values = np.asarray(errors, dtype=np.float64)
    return {
        "n": int(values.size),
        "mae_bpm": float(np.mean(values)),
        "median_bpm": float(np.median(values)),
        "under_1": int(np.sum(values < 1.0)),
    }


def write_train_gap():
    summary = contact_gap(HERE / "outputs" / "train_cache")
    destination = HERE / "outputs" / "contact_gap.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"train contact spectrum vs interval mae={summary.get('mae_bpm')} "
        f"median={summary.get('median_bpm')} under_1={summary.get('under_1')} n={summary.get('n')}",
        flush=True,
    )
    return summary
