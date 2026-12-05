"""两条皮肤波形、背景谱否决、峰到达时间差。

时间差是输出，不是心率，也不进损失。两个皮肤区的功率谱距离不计算。
绿通道组合和原始亮度各走一遍同一套规则。
"""

import numpy as np

LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def bandpass(series, fs, lo, hi):
    """零相位矩形带通。同一滤波器加在各区上，不改变区与区之间的延迟。"""
    values = np.asarray(series, dtype=np.float64)
    if values.size < 8:
        return values - np.mean(values)
    spectrum = np.fft.rfft(values - np.mean(values))
    freqs = np.fft.rfftfreq(values.size, d=1.0 / fs)
    spectrum[(freqs < lo) | (freqs > hi)] = 0.0
    return np.fft.irfft(spectrum, n=values.size)


def pearson(left, right):
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    a = a - np.mean(a)
    b = b - np.mean(b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def pos_combine(rgb, fs, win_sec=1.6):
    """Wang 2017 POS，作用在已经按区域平均好的 RGB 上。"""
    rgb = np.asarray(rgb, dtype=np.float64)
    count = rgb.shape[0]
    combined = np.zeros(count, dtype=np.float64)
    window = max(3, int(round(win_sec * fs)))
    if count <= window:
        return combined
    projection = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]], dtype=np.float64)
    for end in range(window, count + 1):
        segment = rgb[end - window : end]
        mean = segment.mean(axis=0)
        mean = np.where(np.abs(mean) < 1e-6, 1e-6, mean)
        projected = projection @ (segment / mean).T
        alpha = np.std(projected[0]) / (np.std(projected[1]) + 1e-8)
        pulse = projected[0] + alpha * projected[1]
        pulse = pulse - np.mean(pulse)
        combined[end - window : end] += pulse
    return combined


def project_rgb(rgb, mode, fs):
    """mode 为 'pos'、'luma'，或长度为 3 的绿通道主导权重。"""
    rgb = np.asarray(rgb, dtype=np.float64)
    if isinstance(mode, str):
        if mode == "pos":
            return pos_combine(rgb, fs)
        if mode == "luma":
            return rgb @ LUMA_WEIGHTS
        raise ValueError(f"无法识别的投影 {mode!r}")
    weights = np.asarray(mode, dtype=np.float64)
    if weights.shape != (3,):
        raise ValueError(f"无法识别的投影 {mode!r}")
    return rgb @ weights


def power_spectrum(series, fs):
    values = np.asarray(series, dtype=np.float64)
    values = values - np.mean(values)
    window = np.hanning(values.size)
    spectrum = np.fft.rfft(values * window)
    freqs = np.fft.rfftfreq(values.size, d=1.0 / fs)
    power = (np.abs(spectrum) ** 2) / max(float(np.sum(window**2)), 1e-8)
    return freqs, power


def spectral_peaks(freqs, power, band, min_ratio=0.35):
    """带内局部极大。不和另一条谱做距离。"""
    lo, hi = band
    found = []
    for index in range(1, power.size - 1):
        if not (lo <= freqs[index] <= hi):
            continue
        if power[index] >= power[index - 1] and power[index] > power[index + 1]:
            found.append(index)
    if not found:
        return []
    inside = np.where((freqs >= lo) & (freqs <= hi))[0]
    baseline = float(np.median(power[inside])) if inside.size else 0.0
    peak_max = max(float(power[index]) for index in found)
    # 平坦残差上的数值尖峰不算周期峰，避免把接近 0 的背景谱误判成否决。
    if peak_max <= max(2.0 * baseline, 1e-8):
        return []
    threshold = max(baseline + min_ratio * (peak_max - baseline), 2.0 * baseline)
    return [index for index in found if float(power[index]) >= threshold]


def select_shared_skin_peak(freqs, forehead_peaks, cheek_peaks, background_peaks, powers, tol_hz):
    """前额和脸颊都有、背景没有的峰。多个时留皮肤上更强的那个，不留更像周期的那条波形。"""
    fore_power, cheek_power = powers
    kept = []
    vetoed = []
    for fore_index in forehead_peaks:
        fore_hz = float(freqs[fore_index])
        cheek_hits = [index for index in cheek_peaks if abs(fore_hz - float(freqs[index])) <= tol_hz]
        if not cheek_hits:
            continue
        cheek_index = min(cheek_hits, key=lambda index: abs(fore_hz - float(freqs[index])))
        background_hit = any(abs(fore_hz - float(freqs[index])) <= tol_hz for index in background_peaks)
        record = {
            "hz": fore_hz,
            "cheek_hz": float(freqs[cheek_index]),
            "strength": float(min(fore_power[fore_index], cheek_power[cheek_index])),
        }
        if background_hit:
            vetoed.append(record)
            continue
        kept.append(record)
    kept.sort(key=lambda item: item["strength"], reverse=True)
    return (kept[0] if kept else None), vetoed


def _parabolic_index(values, index):
    if index <= 0 or index >= values.size - 1:
        return float(index)
    left, center, right = float(values[index - 1]), float(values[index]), float(values[index + 1])
    denom = left - 2.0 * center + right
    if abs(denom) < 1e-12:
        return float(index)
    delta = 0.5 * (left - right) / denom
    return float(index) + float(np.clip(delta, -1.0, 1.0))


def peak_times(series, fs, min_distance_sec):
    values = np.asarray(series, dtype=np.float64)
    min_distance = max(1, int(round(min_distance_sec * fs)))
    indexes = []
    for index in range(1, values.size - 1):
        if values[index] < values[index - 1] or values[index] <= values[index + 1] or values[index] <= 0:
            continue
        if indexes and index - indexes[-1] < min_distance:
            if values[index] > values[indexes[-1]]:
                indexes[-1] = index
            continue
        indexes.append(index)
    return [_parabolic_index(values, index) / fs for index in indexes]


def _nearest(times, moment, half_period):
    if not times:
        return None
    best = min(times, key=lambda item: abs(item - moment))
    if abs(best - moment) > half_period:
        return None
    return best


def beat_delays(forehead_times, cheek_times, contact_times, period_sec):
    """前额减脸颊，单位秒。正值表示前额峰更晚。对照是同一次心跳的接触式峰。"""
    half = 0.5 * period_sec
    delays = []
    forehead_to_contact = []
    cheek_to_contact = []
    if contact_times:
        for moment in contact_times:
            forehead_at = _nearest(forehead_times, moment, half)
            cheek_at = _nearest(cheek_times, moment, half)
            if forehead_at is None or cheek_at is None:
                continue
            delays.append(forehead_at - cheek_at)
            forehead_to_contact.append(forehead_at - moment)
            cheek_to_contact.append(cheek_at - moment)
        match_rate = len(delays) / max(len(contact_times), 1)
    else:
        for moment in cheek_times:
            forehead_at = _nearest(forehead_times, moment, half)
            if forehead_at is None:
                continue
            delays.append(forehead_at - moment)
        match_rate = None
    return delays, match_rate, forehead_to_contact, cheek_to_contact


def _std_ms(delays):
    if len(delays) < 2:
        return None
    return float(np.std(np.asarray(delays, dtype=np.float64), ddof=1) * 1000.0)


def _jitter_ms(offsets):
    if len(offsets) < 2:
        return None
    centered = np.asarray(offsets, dtype=np.float64)
    centered = centered - np.median(centered)
    return float(np.std(centered, ddof=1) * 1000.0)


def measure_projection(rgb_f, rgb_c, rgb_b, contact, fs, mode, cfg, background_fraction):
    """对一种投影做谱否决和峰时刻差。接触式缺失时仍报时间差，但不写成已对照。"""
    band = (float(cfg["band_lo"]), float(cfg["band_hi"]))
    raw_f = project_rgb(rgb_f, mode, fs)
    raw_c = project_rgb(rgb_c, mode, fs)
    raw_b = project_rgb(rgb_b, mode, fs)
    wide_f = bandpass(raw_f, fs, *band)
    wide_c = bandpass(raw_c, fs, *band)
    wide_b = bandpass(raw_b, fs, *band)
    startup = 1.6 if isinstance(mode, str) and mode == "pos" else 0.4

    start = int(round(startup * fs))
    end = max(start + 1, wide_f.size - int(round(0.3 * fs)))
    if end - start < int(4 * fs):
        start, end = 0, wide_f.size
    wide_f, wide_c, wide_b = wide_f[start:end], wide_c[start:end], wide_b[start:end]
    contact_s = None if contact is None else np.asarray(contact, dtype=np.float64)[start:end]

    result = {
        "projection": mode if isinstance(mode, str) else "green_fit",
        "frequency_hz": None,
        "delay_ms": None,
        "delay_std_ms": None,
        "n_beats": 0,
        "vetoed_hz": [],
        "contact_match_rate": None,
        "forehead_contact_jitter_ms": None,
        "cheek_contact_jitter_ms": None,
        "accepted": False,
        "reason": "",
    }
    if not np.isfinite(wide_f).all() or not np.isfinite(wide_c).all() or not np.isfinite(wide_b).all():
        result["reason"] = "region_empty"
        return result
    if background_fraction < float(cfg["background_min_fraction"]):
        result["reason"] = "background_insufficient"
        return result

    freqs, power_f = power_spectrum(wide_f, fs)
    _, power_c = power_spectrum(wide_c, fs)
    _, power_b = power_spectrum(wide_b, fs)
    peaks_f = spectral_peaks(freqs, power_f, band)
    peaks_c = spectral_peaks(freqs, power_c, band)
    peaks_b = spectral_peaks(freqs, power_b, band)
    chosen, vetoed = select_shared_skin_peak(
        freqs, peaks_f, peaks_c, peaks_b, (power_f, power_c), float(cfg["peak_match_hz"])
    )
    result["vetoed_hz"] = [round(item["hz"], 4) for item in vetoed]
    if chosen is None:
        result["reason"] = "no_shared_peak" if not vetoed else "background_veto_all"
        return result

    frequency = float(chosen["hz"])
    result["frequency_hz"] = frequency
    half_width = min(0.2, max(0.08, 0.5 * float(cfg["peak_match_hz"])))
    narrow_f = bandpass(wide_f, fs, frequency - half_width, frequency + half_width)
    narrow_c = bandpass(wide_c, fs, frequency - half_width, frequency + half_width)
    if contact_s is not None:
        contact_n = bandpass(contact_s, fs, *band)
        if pearson(narrow_f, contact_n) < 0:
            narrow_f = -narrow_f
            narrow_c = -narrow_c
        contact_times = peak_times(contact_n, fs, 0.45 / frequency)
    else:
        contact_times = None
    period = 1.0 / frequency
    forehead_times = peak_times(narrow_f, fs, 0.45 * period)
    cheek_times = peak_times(narrow_c, fs, 0.45 * period)
    delays, match_rate, forehead_to_contact, cheek_to_contact = beat_delays(
        forehead_times, cheek_times, contact_times or [], period
    )
    result["n_beats"] = len(delays)
    result["contact_match_rate"] = None if match_rate is None else float(match_rate)
    result["forehead_contact_jitter_ms"] = _jitter_ms(forehead_to_contact)
    result["cheek_contact_jitter_ms"] = _jitter_ms(cheek_to_contact)
    if len(delays) < int(cfg["min_beats"]):
        result["reason"] = "too_few_beats"
        return result
    delay_ms = float(np.median(delays) * 1000.0)
    delay_std = _std_ms(delays)
    result["delay_ms"] = delay_ms
    result["delay_std_ms"] = delay_std
    if delay_std is None or delay_std > float(cfg["stable_std_ms"]):
        result["reason"] = "unstable_delay"
        return result
    if contact_s is None:
        result["reason"] = "no_contact"
        return result
    if match_rate is None or match_rate < float(cfg["match_rate_min"]):
        result["reason"] = "contact_unmatched"
        return result
    result["accepted"] = True
    result["reason"] = "ok"
    return result


def rotation_decision(delay_upright_ms, delay_rotated_ms, enabled):
    """转 90 度之后仍同号的部分留下，随方向翻转的部分丢掉。

    这里不旋转图像。卷帘快门差不会被 np.rot90 复现，没有成对采集就返回 not_collected。
    """
    if not enabled:
        return {"status": "switch_off", "accepted_ms": None, "stable_ms": None, "flipped_ms": None}
    if delay_upright_ms is None or delay_rotated_ms is None:
        return {"status": "not_collected", "accepted_ms": None, "stable_ms": None, "flipped_ms": None}
    upright = float(delay_upright_ms)
    rotated = float(delay_rotated_ms)
    flipped = 0.5 * (upright - rotated)
    stable = 0.5 * (upright + rotated)
    if upright * rotated <= 0:
        return {
            "status": "flipped_discarded",
            "accepted_ms": None,
            "stable_ms": stable,
            "flipped_ms": flipped,
        }
    return {"status": "kept", "accepted_ms": stable, "stable_ms": stable, "flipped_ms": flipped}


def delays_agree(green_ms, luma_ms, agree_ms):
    if green_ms is None or luma_ms is None:
        return False
    return abs(float(green_ms) - float(luma_ms)) <= float(agree_ms)
