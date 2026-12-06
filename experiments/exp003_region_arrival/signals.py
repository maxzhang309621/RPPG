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


_POS_PROJECTION = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]], dtype=np.float64)


def pos_alpha(rgb, fs, win_sec=1.6):
    """这一窗只算一次 alpha。调用方把前额的 alpha 原样用到脸颊上。"""
    rgb = np.asarray(rgb, dtype=np.float64)
    count = rgb.shape[0]
    window = max(3, int(round(win_sec * fs)))
    if count < 3:
        return 1.0

    def _ratio(segment):
        mean = segment.mean(axis=0)
        mean = np.where(np.abs(mean) < 1e-6, 1e-6, mean)
        projected = _POS_PROJECTION @ (segment / mean).T
        return float(np.std(projected[0]) / (np.std(projected[1]) + 1e-8))

    if count <= window:
        return _ratio(rgb)
    ratios = [_ratio(rgb[end - window : end]) for end in range(window, count + 1)]
    return float(np.median(np.asarray(ratios, dtype=np.float64)))


def pos_combine(rgb, fs, win_sec=1.6, alpha=None):
    """Wang 2017 POS，作用在已经按区域平均好的 RGB 上。

    alpha 为 None 时仍按本段各小窗自己的标准差计算。传入前额算好的 alpha 后，
    本段每一小窗都用这同一个数，避免两区各算各的、组合本身造出时延。
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    count = rgb.shape[0]
    combined = np.zeros(count, dtype=np.float64)
    window = max(3, int(round(win_sec * fs)))
    if count <= window:
        return combined
    fixed = None if alpha is None else float(alpha)
    for end in range(window, count + 1):
        segment = rgb[end - window : end]
        mean = segment.mean(axis=0)
        mean = np.where(np.abs(mean) < 1e-6, 1e-6, mean)
        projected = _POS_PROJECTION @ (segment / mean).T
        local = fixed if fixed is not None else float(np.std(projected[0]) / (np.std(projected[1]) + 1e-8))
        pulse = projected[0] + local * projected[1]
        pulse = pulse - np.mean(pulse)
        combined[end - window : end] += pulse
    return combined


def project_rgb(rgb, mode, fs, alpha=None):
    """mode 为 'pos'、'luma'，或长度为 3 的绿通道主导权重。"""
    rgb = np.asarray(rgb, dtype=np.float64)
    if isinstance(mode, str):
        if mode == "pos":
            return pos_combine(rgb, fs, alpha=alpha)
        if mode == "luma":
            return rgb @ LUMA_WEIGHTS
        raise ValueError(f"无法识别的投影 {mode!r}")
    weights = np.asarray(mode, dtype=np.float64)
    if weights.shape != (3,):
        raise ValueError(f"无法识别的投影 {mode!r}")
    return rgb @ weights


def project_regions(rgb_f, rgb_c, rgb_b, mode, fs):
    """POS 的 alpha 只从前额算一次，脸颊和背景用同一组投影。亮度权重保持固定。"""
    if isinstance(mode, str) and mode == "pos":
        alpha = pos_alpha(rgb_f, fs)
        return (
            project_rgb(rgb_f, mode, fs, alpha=alpha),
            project_rgb(rgb_c, mode, fs, alpha=alpha),
            project_rgb(rgb_b, mode, fs, alpha=alpha),
        )
    return (
        project_rgb(rgb_f, mode, fs),
        project_rgb(rgb_c, mode, fs),
        project_rgb(rgb_b, mode, fs),
    )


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
    """全段寻峰。最小间隔用来避免把一拍拆成两个接触式峰。"""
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


def peak_in_interval(series, fs, start_sec, end_sec):
    """区间里最高的正向局部峰，抛物线插值到亚采样时刻。没有局部峰就返回 None。"""
    values = np.asarray(series, dtype=np.float64)
    if values.size < 3 or end_sec <= start_sec:
        return None
    first = max(1, int(np.ceil(float(start_sec) * fs - 1e-9)))
    last = min(values.size - 2, int(np.floor(float(end_sec) * fs + 1e-9)))
    if last < first:
        return None
    best_index = None
    best_value = -np.inf
    for index in range(first, last + 1):
        if values[index] < values[index - 1] or values[index] <= values[index + 1] or values[index] <= 0.0:
            continue
        if values[index] > best_value:
            best_value = float(values[index])
            best_index = index
    if best_index is None:
        return None
    return _parabolic_index(values, best_index) / fs


def estimate_lag_sec(skin, contact, fs, max_lag_sec=0.4):
    """皮肤相对接触式的滞后，单位秒。正值表示皮肤峰更晚。

    在 ±max_lag_sec 里取相关最高的一格，只用来把 ±80 ms 的门摆到同一次心跳上。
    上限 400 ms，避免跨到相邻心跳。相关几乎打平时，取绝对值更小的滞后。
    """
    skin = np.asarray(skin, dtype=np.float64)
    contact = np.asarray(contact, dtype=np.float64)
    count = min(skin.size, contact.size)
    if count < 8:
        return 0.0
    skin = skin[:count] - np.mean(skin[:count])
    contact = contact[:count] - np.mean(contact[:count])
    max_lag = int(round(float(max_lag_sec) * fs))
    best_lag = 0
    best_corr = -np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            left, right = skin[lag:], contact[:-lag]
        elif lag < 0:
            left, right = skin[:count + lag], contact[-lag:]
        else:
            left, right = skin, contact
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        corr = 0.0 if denom < 1e-8 else float(np.dot(left, right) / denom)
        if corr > best_corr + 1e-9 or (abs(corr - best_corr) <= 1e-9 and abs(lag) < abs(best_lag)):
            best_corr = corr
            best_lag = lag
    return best_lag / float(fs)


def beat_delays(forehead, cheek, contact_times, fs, lag_sec, gate_sec=0.08, max_region_sec=0.04):
    """前额减脸颊，单位秒。正值表示前额峰更晚。

    每个接触式峰时刻 t，只在 [t+L-gate, t+L+gate] 里找前额峰和脸颊峰。
    不再用半周期最近邻。两区之差的绝对值大于 max_region_sec 的拍不进入返回的 delays，
    但仍计入匹配率和接触式偏移，方便看抖动。
    """
    forehead = np.asarray(forehead, dtype=np.float64)
    cheek = np.asarray(cheek, dtype=np.float64)
    delays = []
    forehead_to_contact = []
    cheek_to_contact = []
    if not contact_times:
        return delays, None, forehead_to_contact, cheek_to_contact
    n_gated = 0
    for moment in contact_times:
        center = float(moment) + float(lag_sec)
        forehead_at = peak_in_interval(forehead, fs, center - gate_sec, center + gate_sec)
        cheek_at = peak_in_interval(cheek, fs, center - gate_sec, center + gate_sec)
        if forehead_at is None or cheek_at is None:
            continue
        n_gated += 1
        forehead_to_contact.append(forehead_at - float(moment))
        cheek_to_contact.append(cheek_at - float(moment))
        delay = forehead_at - cheek_at
        if abs(delay) > float(max_region_sec):
            continue
        delays.append(delay)
    match_rate = n_gated / max(len(contact_times), 1)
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
    """对一种投影做谱否决和峰时刻差。寻峰用 0.7–3 Hz 宽带，不再套选定频率两侧的窄带。"""
    band = (float(cfg["band_lo"]), float(cfg["band_hi"]))
    raw_f, raw_c, raw_b = project_regions(rgb_f, rgb_c, rgb_b, mode, fs)
    wide_f = bandpass(raw_f, fs, *band)
    wide_c = bandpass(raw_c, fs, *band)
    wide_b = bandpass(raw_b, fs, *band)
    # 两条通路切同一段：丢掉开头 1.6 秒和结尾 0.3 秒。短到不够 4 秒时保留全段。
    start = int(round(1.6 * fs))
    end = wide_f.size - int(round(0.3 * fs))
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
        "n_gated": 0,
        "lag_ms": None,
        "polarity_flipped": False,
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
    if contact_s is None:
        result["reason"] = "no_contact"
        return result
    contact_n = bandpass(contact_s, fs, *band)
    # 极性只判一次：前额和接触式相关为负，就把前额和脸颊一起取反。
    if pearson(wide_f, contact_n) < 0.0:
        wide_f = -wide_f
        wide_c = -wide_c
        result["polarity_flipped"] = True
    if pearson(wide_c, contact_n) < 0.0:
        result["reason"] = "polarity_conflict"
        return result

    lag_sec = estimate_lag_sec(wide_f, contact_n, fs, max_lag_sec=0.4)
    result["lag_ms"] = float(lag_sec * 1000.0)
    contact_times = peak_times(contact_n, fs, 0.45 / frequency)
    delays, match_rate, forehead_to_contact, cheek_to_contact = beat_delays(
        wide_f,
        wide_c,
        contact_times,
        fs,
        lag_sec,
        gate_sec=0.08,
        max_region_sec=float(cfg["agree_ms"]) / 1000.0,
    )
    result["n_beats"] = len(delays)
    result["n_gated"] = len(forehead_to_contact)
    result["contact_match_rate"] = None if match_rate is None else float(match_rate)
    result["forehead_contact_jitter_ms"] = _jitter_ms(forehead_to_contact)
    result["cheek_contact_jitter_ms"] = _jitter_ms(cheek_to_contact)
    if delays:
        result["delay_ms"] = float(np.median(np.asarray(delays, dtype=np.float64)) * 1000.0)
        result["delay_std_ms"] = _std_ms(delays)
    if len(delays) < int(cfg["min_beats"]):
        result["reason"] = "fiducial_mismatch"
        return result
    if result["delay_std_ms"] is None or result["delay_std_ms"] > float(cfg["stable_std_ms"]):
        result["reason"] = "unstable_delay"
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
