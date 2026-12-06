"""窗内时延标签：接触式峰门里的前额峰时刻减脸颊峰时刻。

标签用各位置原始 RGB 的不加权平均，只为了有一个对照。
网络本身不走这条平均，也不用这四个名字的混合权重。
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent / "exp003_region_arrival"
if str(EXP3) not in sys.path:
    sys.path.insert(0, str(EXP3))

from signals import bandpass, beat_delays, estimate_lag_sec, peak_times, pearson  # noqa: E402

from network import BAND, LAGS_MS, delay_ok, parabolic_delay_ms  # noqa: E402


def _region_mean(rgb, valid):
    mask = np.asarray(valid, dtype=np.float64) > 0.5
    if not np.any(mask):
        raise RuntimeError("这个区域没有有效位置")
    chosen = np.asarray(rgb, dtype=np.float64)[mask]
    return chosen.mean(axis=0).mean(axis=-1)


def _pair_score(fore, cheek):
    fore = np.asarray(fore, dtype=np.float64)
    cheek = np.asarray(cheek, dtype=np.float64)
    fore = fore - np.mean(fore)
    cheek = cheek - np.mean(cheek)
    spec_f = np.fft.rfft(fore)
    spec_c = np.fft.rfft(cheek)
    freqs = np.fft.rfftfreq(fore.size, d=1.0 / 30.0)
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    cross = np.where(band, spec_c * np.conj(spec_f), 0.0)
    lags = LAGS_MS / 1000.0
    phase = -2.0 * np.pi * freqs[:, None] * lags[None, :]
    return np.real(cross[:, None] * np.exp(1j * phase)).sum(axis=0)


def _orient(series, contact):
    if pearson(series, contact) < 0.0:
        return -np.asarray(series, dtype=np.float64)
    return np.asarray(series, dtype=np.float64)


def reference_delay_ms(fore, cheek, valid_fore, valid_cheek, contact):
    """返回窗内时延。绝对值小于 2 ms 或贴着 ±40 ms 的，返回 None，不把中心放到 0。"""
    fore_w = bandpass(_region_mean(fore, valid_fore), 30.0, *BAND)
    cheek_w = bandpass(_region_mean(cheek, valid_cheek), 30.0, *BAND)
    contact_w = bandpass(np.asarray(contact, dtype=np.float64), 30.0, *BAND)
    fore_w = _orient(fore_w, contact_w)
    cheek_w = _orient(cheek_w, contact_w)
    corr = parabolic_delay_ms(_pair_score(fore_w, cheek_w))
    corr_ok = delay_ok(corr)
    lag = estimate_lag_sec(cheek_w, contact_w, 30.0)
    times = peak_times(contact_w, 30.0, 0.33)
    delays, _match, _fore_off, _cheek_off = beat_delays(fore_w, cheek_w, times, 30.0, lag)
    beat = None
    beat_ok = False
    if len(delays) >= 4:
        values = np.asarray(delays, dtype=np.float64) * 1000.0
        spread = float(np.std(values, ddof=1)) if values.size >= 2 else None
        median = float(np.median(values))
        beat_ok = delay_ok(median) and (spread is None or spread <= 20.0)
        if beat_ok:
            beat = median
    if beat_ok and corr_ok and np.sign(beat) == np.sign(float(corr)) and abs(beat - float(corr)) <= 12.0:
        return float(beat)
    if corr_ok:
        return float(corr)
    if beat_ok:
        return float(beat)
    return None
