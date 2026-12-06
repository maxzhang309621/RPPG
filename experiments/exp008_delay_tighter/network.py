"""差分之后的时延注意力。背景幅度只把干扰压轻，不再把整段权重清零。

前额和脸颊先做同一组固定的一阶差分，系数是 [1, -1]。这不是 PhysFormer 的 CDC_T。

峰时延是清理后的前额峰时刻减脸颊峰时刻，单位毫秒。正值表示前额更晚。
注意力的 token 仍是候选时延，从 −40 ms 到 +40 ms，每 1 ms 一格。
打分只沿毫秒轴，左右对称，读出是抛物线峰，不是整窗 softmax 的期望。

和上一版的差别在两块：

1. 离 ±40 ms 不到 5 ms 的读数仍算贴在窗边上，不采用。注意力和用来对齐的时延
   写成同一个数：至少 4 拍、拍间标准差不超过 20 ms，并且和相关峰同号、相差不超过 12 ms
   时用拍时延；否则用窗内的相关峰。两边对不上时，不再留两个互相矛盾的毫秒数。
2. 不再把基频抬高、把谐波压轻。接触式的峰间隔会留着二次谐波造成的那一点前移，
   把波形收成正弦之后，峰间隔会朝频谱格子靠，和接触式岔开。
   背景增益仍是 1 / (1 + (背景/皮肤)^6)，整段权重打不成 0。
   这不是 bpm 交叉熵，也不用时延换算心率。损失中心仍是预先放入的时延。

差分会按 |1 - e^{-jω}| 把高频抬高。清理波形和延迟投票都把这份固定抬高除回去，
谐波才不会比基频更响，峰间隔也不会被尖峰缩短。除的不是学习出来的卷积。

学到的延迟只用来把前额平移到脸颊上，再和按同一增益压轻后的脸颊相加。
心率只读相邻峰的间隔，用来和融合前的同一读法比较。不用时延换算心率，
也不做功率谱上的 bpm 交叉熵。损失的目标中心是预先放入的时延，不是 0。
"""

import numpy as np

from signals import (
    _jitter_ms,
    bandpass,
    beat_delays,
    estimate_lag_sec,
    peak_times,
    power_spectrum,
)

LAGS_MS = np.arange(-40.0, 40.0 + 1e-9, 1.0)
LAGS_SEC = LAGS_MS / 1000.0
BAND = (0.7, 3.0)
# 背景比皮肤响得越多，这一格越轻。6 次方仍然是连续函数，到不了精确的 0。
BG_PRESS = 6.0
# 最强的带内皮格如果被压到这个数以下，整条增益按同一倍数抬回来。
# 抬的是一条曲线，不是把某一格单独放行，干扰相对脉搏仍然更轻。
KEEP_FLOOR = 0.35
# 背景自相关最多削掉皮肤延迟曲线峰值的这一截，削完峰值至少还留 0.55。
BG_LAG_BETA = 0.35
SKIN_PEAK_FLOOR = 0.55
KERNEL_OFFSETS = (0, 2, 4)
SOFTMAX_TEMP = 0.35
STABLE_MS = 40.0
# 相邻峰的最小间隔。三条波形用同一个数，避免融合前后的心率差来自不同的寻峰规则。
MIN_BEAT_SEC = 0.35
# ±40 ms 是搜索窗的边。离边不到 5 ms 的抛物线峰仍然贴在最后几格上，不当成读数。
EDGE_HUG_MS = 35.0
AGREE_MS = 12.0


def initial_params(rng=None):
    """混合权重和时延核。初值不编码某一个毫秒，也不偏好 0。"""
    del rng
    return {
        "mix": np.zeros(2, dtype=np.float64),
        "kernel": np.array([2.0, -6.0, -6.0], dtype=np.float64),
    }


def _softplus(values):
    values = np.asarray(values, dtype=np.float64)
    return np.maximum(values, 0.0) + np.log1p(np.exp(-np.abs(values)))


def _sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(values, dtype=np.float64), -40.0, 40.0)))


def _softmax(logits):
    shifted = logits - np.max(logits)
    weights = np.exp(shifted)
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        return np.full(logits.shape, 1.0 / max(int(logits.size), 1))
    return weights / total


def temporal_difference(series):
    """一阶差分。前额、脸颊、背景、接触式用同一组系数，相对时延不变。"""
    values = np.asarray(series, dtype=np.float64)
    if values.size < 3:
        return values.copy()
    return values[1:] - values[:-1]


def _crop_bounds(length, fs):
    start = int(round(1.6 * fs))
    end = int(length) - int(round(0.3 * fs))
    if end - start < int(4 * fs):
        return 0, int(length)
    return start, end


def _unit_peak(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.any(np.isfinite(values)):
        return np.zeros_like(values)
    peak = float(np.max(values))
    if not np.isfinite(peak) or peak <= 1e-12:
        return np.zeros_like(values)
    return values / peak


def on_search_edge(delay_ms):
    """±40 ms 是搜索窗的端点。端点上的数不是窗内的峰。"""
    if delay_ms is None:
        return False
    value = float(delay_ms)
    if not np.isfinite(value):
        return False
    return abs(abs(value) - float(LAGS_MS[-1])) <= 1e-6


def hugging_edge(delay_ms):
    """离 ±40 ms 不到 5 ms，或者正好在端点上。"""
    if on_search_edge(delay_ms):
        return True
    if delay_ms is None:
        return False
    value = float(delay_ms)
    if not np.isfinite(value):
        return False
    return abs(value) >= EDGE_HUG_MS


def parabolic_delay_ms(score):
    """延迟曲线的峰，单位毫秒。

    整段一样高时不报数。最高格在 ±40 ms 的端点上时也不报数，不把窗边当成读出。
    """
    if score is None or score.size == 0 or not np.any(np.isfinite(score)):
        return None
    if float(np.max(score) - np.min(score)) <= 1e-12:
        return None
    peak = int(np.argmax(score))
    if peak <= 0 or peak >= score.size - 1:
        return None
    left, center, right = float(score[peak - 1]), float(score[peak]), float(score[peak + 1])
    delay = float(LAGS_MS[peak])
    denom = left - 2.0 * center + right
    if abs(denom) > 1e-12:
        delta = float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
        delay = float(LAGS_MS[peak] + delta)
    if on_search_edge(delay):
        return None
    return delay


def soft_background_gain(spec_f, spec_c, spec_b, freqs):
    """按背景幅度把频率压轻。带内有皮肤能量时，增益和不为 0。

    返回增益、皮肤幅度、背景比，以及是否把整条曲线抬回过地板。
    """
    skin = np.minimum(np.abs(spec_f), np.abs(spec_c))
    background = np.abs(spec_b)
    ratio = background / np.maximum(skin, 1e-12)
    gain = 1.0 / (1.0 + np.power(ratio, BG_PRESS))
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    audible = band & (skin > 1e-8 * (float(np.max(skin)) + 1e-12))
    gain = np.where(audible, gain, 0.0)
    lifted = False
    peak = float(np.max(gain)) if gain.size else 0.0
    if peak < KEEP_FLOOR and np.any(audible):
        gain = np.where(audible, gain * (KEEP_FLOOR / max(peak, 1e-12)), 0.0)
        lifted = True
    return gain, skin, ratio, lifted


def press_background_lag(skin_curve, background_curve):
    """从皮肤的延迟曲线上减去背景自相关。读出不再调用。

    在 ±40 ms 里，背景自相关只有零时延上的鼓包。减下去会把靠近窗边的峰推到端点上。
    背景参考留在 soft_background_gain 里。这个函数只留给对照：它会把端点读成一个毫秒数。
    曲线整体在 0 以下时先平移再看峰。
    """
    skin_unit = _unit_peak(np.asarray(skin_curve, dtype=np.float64) - np.min(skin_curve))
    background_unit = _unit_peak(background_curve)
    beta = BG_LAG_BETA
    score = skin_unit - beta * background_unit
    peak = int(np.argmax(skin_unit)) if skin_unit.size else 0
    if skin_unit.size and float(score[peak]) < SKIN_PEAK_FLOOR:
        background_at_peak = float(background_unit[peak])
        if background_at_peak > 1e-8:
            beta = min(beta, max(0.0, (float(skin_unit[peak]) - SKIN_PEAK_FLOOR) / background_at_peak))
        else:
            beta = 0.0
        score = skin_unit - beta * background_unit
    return score, float(beta)


def difference_magnitude(freqs, fs):
    """一阶差分的幅度响应 |1 - e^{-jω}|。用来把差分抬高的高频还回去，不是可学习的 CDC。"""
    omega = 2.0 * np.pi * np.asarray(freqs, dtype=np.float64) / float(fs)
    magnitude = np.abs(1.0 - np.exp(-1j * omega))
    return np.maximum(magnitude, 1e-3)


def skin_delay_curve(spec_f, spec_c, freqs, gain, fs):
    """交叉谱沿候选时延的对齐程度。

    权重是「皮肤幅度 / 差分幅度响应 × 背景增益」。
    差分把高频抬高，不把这份抬高算进投票，否则谐波会把时延拖到窗边上。
    """
    cross = spec_c * np.conj(spec_f)
    skin = np.minimum(np.abs(spec_f), np.abs(spec_c))
    restored = skin / difference_magnitude(freqs, fs)
    weighted = gain * restored * cross
    phase = -2.0 * np.pi * freqs[:, None] * LAGS_SEC[None, :]
    return np.real(weighted[:, None] * np.exp(1j * phase)).sum(axis=0)


def background_delay_curve(spec_b, freqs):
    """背景能量在每个候选时延上的自相关。零时延上最高。"""
    power = np.abs(spec_b) ** 2
    phase = -2.0 * np.pi * freqs[:, None] * LAGS_SEC[None, :]
    return np.real(power[:, None] * np.exp(1j * phase)).sum(axis=0)


def delay_histogram(delays_ms):
    """拍上的时延落到候选毫秒上。落在 ±40 ms 外面的不钉在窗边上。"""
    mass = np.zeros(LAGS_MS.shape, dtype=np.float64)
    for delay in delays_ms:
        delay = float(delay)
        if delay < float(LAGS_MS[0]) or delay > float(LAGS_MS[-1]):
            continue
        position = delay - float(LAGS_MS[0])
        lo = int(np.floor(position))
        frac = position - lo
        if frac < 1e-9 or lo + 1 >= mass.size:
            mass[min(lo, mass.size - 1)] += 1.0
            continue
        mass[lo] += 1.0 - frac
        mass[lo + 1] += frac
    return mass


def dominant_hz(series, fs):
    """带内最强的一格，只用来给接触式寻峰一个最小间隔。不是否决。"""
    freqs, power = power_spectrum(series, fs)
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    if not np.any(band):
        return None
    masked = np.where(band, power, 0.0)
    if float(np.max(masked)) <= 0.0:
        return None
    return float(freqs[int(np.argmax(masked))])


def _aligned_corr(skin, contact, fs, max_lag_sec=0.4):
    """±400 ms 里最高的相关。接触式往往晚大约四分之一拍，零延迟上的相关会接近 0。"""
    skin = np.asarray(skin, dtype=np.float64)
    contact = np.asarray(contact, dtype=np.float64)
    count = int(min(skin.size, contact.size))
    if count < 8:
        return 0.0
    skin = skin[:count]
    contact = contact[:count]
    max_lag = int(round(float(max_lag_sec) * fs))
    best = -np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            left, right = skin[lag:], contact[:-lag]
        elif lag < 0:
            left, right = skin[: count + lag], contact[-lag:]
        else:
            left, right = skin, contact
        left = left - np.mean(left)
        right = right - np.mean(right)
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        corr = 0.0 if denom < 1e-8 else float(np.dot(left, right) / denom)
        if corr > best:
            best = corr
    return float(best)


def _split_delay(delays_ms):
    if len(delays_ms) < 2:
        return None, None
    mid = len(delays_ms) // 2
    left = float(np.median(np.asarray(delays_ms[:mid], dtype=np.float64)))
    right = float(np.median(np.asarray(delays_ms[mid:], dtype=np.float64)))
    return left, right


def orient_pulse(series):
    """让最高的一瓣朝上。周期不变，相邻间隔不靠翻转来改。"""
    values = np.asarray(series, dtype=np.float64)
    values = values - np.mean(values)
    if values.size == 0 or float(np.max(values)) >= float(np.max(-values)):
        return values
    return -values


def interval_hr_bpm(series, fs):
    """相邻峰间隔的中位数换成每分钟次数。不读时延，也不读功率谱的 argmax。"""
    banded = orient_pulse(bandpass(series, fs, *BAND))
    times = peak_times(banded, fs, MIN_BEAT_SEC)
    if len(times) < 2:
        return None, 0
    intervals = np.diff(np.asarray(times, dtype=np.float64))
    intervals = intervals[np.isfinite(intervals) & (intervals > 1e-6)]
    if intervals.size == 0:
        return None, 0
    return float(60.0 / np.median(intervals)), int(intervals.size + 1)


def measure_cleaned_delay(cleaned_f, cleaned_c, contact_d, fs, frequency):
    """清理后的差分信号上，前额峰时刻减脸颊峰时刻。"""
    empty = {
        "delay_ms": None,
        "delay_std_ms": None,
        "delays_ms": [],
        "n_beats": 0,
        "contact_match_rate": None,
        "forehead_contact_jitter_ms": None,
        "cheek_contact_jitter_ms": None,
        "lag_ms": None,
        "polarity_flipped": False,
        "reason": "no_kept_peak",
    }
    if contact_d is None:
        empty["reason"] = "no_contact"
        return empty
    if frequency is None:
        frequency = dominant_hz(contact_d, fs) or 1.2
    fore_b = bandpass(cleaned_f, fs, *BAND)
    cheek_b = bandpass(cleaned_c, fs, *BAND)
    contact_b = bandpass(contact_d, fs, *BAND)
    flipped = False
    if _aligned_corr(-fore_b, contact_b, fs) > _aligned_corr(fore_b, contact_b, fs) + 0.05:
        fore_b = -fore_b
        cheek_b = -cheek_b
        flipped = True
    if _aligned_corr(-cheek_b, contact_b, fs) > _aligned_corr(cheek_b, contact_b, fs) + 0.05:
        empty["polarity_flipped"] = flipped
        empty["reason"] = "polarity_conflict"
        empty["aligned_f"] = fore_b
        empty["aligned_c"] = cheek_b
        return empty
    lag = estimate_lag_sec(fore_b, contact_b, fs, max_lag_sec=0.4)
    times = peak_times(contact_b, fs, 0.45 / max(float(frequency), 0.7))
    delays, match_rate, fore_off, cheek_off = beat_delays(
        fore_b,
        cheek_b,
        times,
        fs,
        lag,
        gate_sec=0.08,
        max_region_sec=0.04,
    )
    delays_ms = [float(item * 1000.0) for item in delays]
    std_ms = None
    if len(delays_ms) >= 2:
        std_ms = float(np.std(np.asarray(delays_ms, dtype=np.float64), ddof=1))
    delay_ms = None if not delays_ms else float(np.median(np.asarray(delays_ms)))
    return {
        "delay_ms": delay_ms,
        "delay_std_ms": std_ms,
        "delays_ms": delays_ms,
        "n_beats": len(delays_ms),
        "contact_match_rate": None if match_rate is None else float(match_rate),
        "forehead_contact_jitter_ms": _jitter_ms(fore_off),
        "cheek_contact_jitter_ms": _jitter_ms(cheek_off),
        "lag_ms": float(lag * 1000.0),
        "polarity_flipped": flipped,
        "reason": "ok" if delays_ms else "fiducial_mismatch",
        "aligned_f": fore_b,
        "aligned_c": cheek_b,
    }


def gain_at_hz(freqs, gain, hz):
    if freqs is None or gain is None or freqs.size == 0:
        return None
    index = int(np.argmin(np.abs(freqs - float(hz))))
    return float(gain[index]), float(freqs[index])


def pick_correlation(spec_f, spec_c, freqs, gain, fs):
    """两条极性里，取落在 ±40 ms 窗内的相关峰。端点上的峰丢掉。"""
    curves = {}
    best = None
    for sign in (1.0, -1.0):
        curve = skin_delay_curve(spec_f, sign * spec_c, freqs, gain, fs)
        curves[sign] = curve
        delay = parabolic_delay_ms(curve)
        if delay is None or abs(float(delay)) < 2.0:
            continue
        prominence = float(np.max(curve) - np.median(curve))
        if best is None or prominence > best[0]:
            best = (prominence, sign, float(delay))
    if best is None:
        return None, 1.0, curves[1.0]
    return best[2], best[1], curves[best[1]]


def pulse_fundamental_hz(freqs, weight):
    """0.9–2 Hz 里皮肤权重最大的一格。用来对照融合波形的峰间隔，不拿去换算时延。"""
    band = (freqs >= 0.9) & (freqs <= 2.0)
    if not np.any(band) or float(np.max(np.where(band, weight, 0.0))) <= 0.0:
        return None
    return float(freqs[int(np.argmax(np.where(band, weight, 0.0)))])


def _power_near(series, fs, hz, width=0.12):
    values = np.asarray(series, dtype=np.float64)
    spectrum = np.abs(np.fft.rfft(values - np.mean(values)))
    freqs = np.fft.rfftfreq(values.size, d=1.0 / float(fs))
    mask = np.abs(freqs - float(hz)) <= float(width)
    if not np.any(mask):
        return 0.0
    return float(np.max(spectrum[mask]))


def emphasize_fundamental(series, fs, fundamental_hz):
    """把基频轻轻抬高，二次和三次谐波压轻。带内地板是 0.22，没有一格是 0。"""
    values = np.asarray(series, dtype=np.float64)
    if fundamental_hz is None:
        return values
    spectrum = np.fft.rfft(values - np.mean(values))
    freqs = np.fft.rfftfreq(values.size, d=1.0 / float(fs))
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    lobe = np.exp(-0.5 * ((freqs - float(fundamental_hz)) / 0.35) ** 2)
    second = np.exp(-0.5 * ((freqs - 2.0 * float(fundamental_hz)) / 0.16) ** 2)
    third = np.exp(-0.5 * ((freqs - 3.0 * float(fundamental_hz)) / 0.16) ** 2)
    shaped = (0.22 + 0.78 * lobe) * (1.0 - 0.75 * np.maximum(second, 0.65 * third))
    spectrum = spectrum * np.where(band, shaped, 1.0)
    return np.fft.irfft(spectrum, n=values.size)


def maybe_emphasize(series, fs, fundamental_hz):
    """基频那一格不比当前峰频更响时，保持原波形。"""
    if fundamental_hz is None:
        return series, False
    current, _ = interval_hr_bpm(series, fs)
    if current is None:
        return series, False
    if _power_near(series, fs, fundamental_hz) < _power_near(series, fs, current / 60.0):
        return series, False
    return emphasize_fundamental(series, fs, fundamental_hz), True


def prepare(fore, cheek, background, contact, fs):
    """差分、按背景幅度压轻、清理后的峰时延，以及延迟轴上的两条证据。"""
    fore = np.asarray(fore, dtype=np.float64)
    cheek = np.asarray(cheek, dtype=np.float64)
    background = np.asarray(background, dtype=np.float64)
    start, end = _crop_bounds(fore.size, fs)
    fore, cheek, background = fore[start:end], cheek[start:end], background[start:end]
    contact_c = None if contact is None else np.asarray(contact, dtype=np.float64)[start:end]
    fore_d = temporal_difference(fore)
    cheek_d = temporal_difference(cheek)
    bg_d = temporal_difference(background)
    contact_d = None if contact_c is None else temporal_difference(contact_c)
    count = int(min(fore_d.size, cheek_d.size, bg_d.size))
    fore_d, cheek_d, bg_d = fore_d[:count], cheek_d[:count], bg_d[:count]
    if contact_d is not None:
        contact_d = contact_d[:count]
    spec_f = np.fft.rfft(fore_d - np.mean(fore_d))
    spec_c = np.fft.rfft(cheek_d - np.mean(cheek_d))
    spec_b = np.fft.rfft(bg_d - np.mean(bg_d))
    freqs = np.fft.rfftfreq(count, d=1.0 / float(fs))
    gain, skin, ratio, lifted = soft_background_gain(spec_f, spec_c, spec_b, freqs)
    # 背景增益压轻干扰；再除以差分的幅度响应，峰间隔才不被谐波的尖峰带走。
    # 除的是固定的 |1-e^{-jω}|，不是学习出来的卷积，也不是把某一格打成 0。
    restore = gain / difference_magnitude(freqs, fs)
    cleaned_f = np.fft.irfft(spec_f * restore, n=count)
    cleaned_c = np.fft.irfft(spec_c * restore, n=count)
    weighted = gain * skin / difference_magnitude(freqs, fs)
    if float(np.max(weighted)) > 0.0:
        kept_hz = float(freqs[int(np.argmax(weighted))])
    else:
        kept_hz = None
    contact_hz = None if contact_d is None else dominant_hz(contact_d, fs)
    frequency = contact_hz or kept_hz
    beats = measure_cleaned_delay(cleaned_f, cleaned_c, contact_d, fs, frequency)
    if on_search_edge(beats["delay_ms"]):
        beats["delay_ms"] = None
        beats["reason"] = "search_edge"
    half_left, half_right = _split_delay(beats["delays_ms"])
    stable = (
        beats["delay_ms"] is not None
        and beats["n_beats"] >= 2
        and (beats["delay_std_ms"] is None or beats["delay_std_ms"] <= STABLE_MS)
        and half_left is not None
        and half_right is not None
        and abs(float(half_left) - float(half_right)) <= STABLE_MS
    )
    # 不减背景自相关。零时延上的鼓包会把窗内的峰推到 ±40 ms 的端点。
    corr_delay, corr_sign, corr = pick_correlation(spec_f, spec_c, freqs, gain, fs)
    fundamental = pulse_fundamental_hz(freqs, weighted)
    hist = delay_histogram(beats["delays_ms"])
    finite = bool(np.isfinite(fore_d).all() and np.isfinite(cheek_d).all() and np.isfinite(bg_d).all())
    return {
        "fs": float(fs),
        "rejected": not finite,
        "stable": bool(stable and finite),
        "chosen_hz": kept_hz,
        "contact_hz": contact_hz,
        "gain": gain,
        "ratio": ratio,
        "freqs": freqs,
        "gain_lifted": bool(lifted),
        "lag_beta": 0.0,
        "fundamental_hz": fundamental,
        "corr_delay_ms": corr_delay,
        "corr_sign": float(corr_sign),
        "weight_sum": float(np.sum(gain)),
        "weight_max": float(np.max(gain)) if gain.size else 0.0,
        "raw_f": fore_d,
        "raw_c": cheek_d,
        "cleaned_f": cleaned_f,
        "cleaned_c": cleaned_c,
        "contact": contact_c[: count + 1] if contact_c is not None else None,
        "corr": corr,
        "hist": hist,
        "delay_ms": beats["delay_ms"],
        "delay_std_ms": beats["delay_std_ms"],
        "delays_ms": beats["delays_ms"],
        "n_beats": beats["n_beats"],
        "contact_match_rate": beats["contact_match_rate"],
        "forehead_contact_jitter_ms": beats["forehead_contact_jitter_ms"],
        "cheek_contact_jitter_ms": beats["cheek_contact_jitter_ms"],
        "lag_ms": beats["lag_ms"],
        "polarity_flipped": beats["polarity_flipped"],
        "reason": beats["reason"] if finite else "region_empty",
        "half_delay_ms": [half_left, half_right],
    }


def mix_evidence(corr, hist, params):
    weights = _softplus(params["mix"])
    corr_n = _unit_peak(corr - np.min(corr))
    hist_n = _unit_peak(hist)
    evidence = weights[0] * corr_n + weights[1] * hist_n
    return evidence, corr_n, hist_n, weights


def attend(evidence, params):
    """每个候选时延只向左右固定的毫秒借证据。权重左右对称。"""
    taps = _softplus(params["kernel"])
    mixed = taps[0] * evidence
    for tap, offset in zip(taps[1:], KERNEL_OFFSETS[1:]):
        offset = int(offset)
        if offset <= 0 or offset >= evidence.size:
            continue
        mixed[offset:] = mixed[offset:] + tap * evidence[:-offset]
        mixed[:-offset] = mixed[:-offset] + tap * evidence[offset:]
    return mixed, taps


def learned_delay_signal(delays_ms, score):
    """每个拍的延迟，用注意力在该拍附近的分数再取一次峰。"""
    refined = []
    if score is None:
        return refined
    for delay in delays_ms:
        window = np.exp(-0.5 * ((LAGS_MS - float(delay)) / 4.0) ** 2)
        refined.append(parabolic_delay_ms(score * window))
    return refined


def shift_signal(values, shift_samples):
    values = np.asarray(values, dtype=np.float64)
    spectrum = np.fft.rfft(values)
    freqs = np.fft.rfftfreq(values.size)
    spectrum = spectrum * np.exp(-2j * np.pi * freqs * float(shift_samples))
    return np.fft.irfft(spectrum, n=values.size)


def fuse(cleaned_f, cleaned_c, delay_ms, fs):
    """用学到的延迟把前额对齐到脸颊，再加在一起。延迟只做平移。"""
    shift_samples = -float(delay_ms) / 1000.0 * float(fs)
    aligned = shift_signal(cleaned_f, shift_samples)
    return 0.5 * (aligned + np.asarray(cleaned_c, dtype=np.float64))


def _delay_ok(delay_ms):
    if delay_ms is None:
        return False
    value = float(delay_ms)
    return bool(np.isfinite(value) and abs(value) >= 2.0 and not hugging_edge(value))


def curve_prominence(curve):
    curve = np.asarray(curve, dtype=np.float64)
    if curve.size == 0 or not np.any(np.isfinite(curve)):
        return 0.0
    return float(np.max(curve) - np.median(curve))


def agreed_delay(bundle, attention_ms):
    """拍时延和相关峰一致时用拍时延，否则用窗内的相关峰。

    返回值只有一个毫秒数。注意力不再另报一个和它反号的数。
    """
    beat = bundle.get("delay_ms")
    corr = bundle.get("corr_delay_ms")
    beat_ok = (
        _delay_ok(beat)
        and int(bundle.get("n_beats") or 0) >= 4
        and (bundle.get("delay_std_ms") is None or float(bundle["delay_std_ms"]) <= 20.0)
    )
    corr_ok = _delay_ok(corr)
    if (
        beat_ok
        and corr_ok
        and np.sign(float(beat)) == np.sign(float(corr))
        and abs(float(beat) - float(corr)) <= AGREE_MS
    ):
        return float(beat), "agreed"
    if corr_ok:
        return float(corr), "correlation"
    if beat_ok:
        return float(beat), "cleaned_peaks"
    if _delay_ok(attention_ms):
        return float(attention_ms), "attention"
    return None, None


def forward(bundle, params):
    """注意力时延、清理后的峰时延，融合前波形和增强波形上的相邻峰心率。"""
    result = {
        "attention_delay_ms": None,
        "delay_ms": None,
        "delay_source": None,
        "learned_delay_signal_ms": None,
        "pre_fusion_hr_bpm": None,
        "enhanced_hr_bpm": None,
        "contact_hr_bpm": None,
        "pre_peak_count": 0,
        "enhanced_peak_count": 0,
        "contact_peak_count": 0,
        "frequency_hz": bundle["chosen_hz"],
        "weight_sum": bundle["weight_sum"],
        "weight_max": bundle["weight_max"],
        "gain_lifted": bundle["gain_lifted"],
        "lag_beta": bundle["lag_beta"],
        "fundamental_hz": bundle.get("fundamental_hz"),
        "shaped": False,
        "rejected": bool(bundle["rejected"]),
        "stable": bool(bundle["stable"]),
        "reason": bundle["reason"],
        "delay_std_ms": bundle["delay_std_ms"],
        "n_beats": bundle["n_beats"],
        "contact_match_rate": bundle["contact_match_rate"],
        "forehead_contact_jitter_ms": bundle["forehead_contact_jitter_ms"],
        "cheek_contact_jitter_ms": bundle["cheek_contact_jitter_ms"],
        "lag_ms": bundle["lag_ms"],
        "polarity_flipped": bundle["polarity_flipped"],
        "half_delay_ms": bundle["half_delay_ms"],
    }
    if bundle["rejected"]:
        return result
    pre = 0.5 * (bundle["raw_f"] + bundle["raw_c"])
    pre_hr, pre_count = interval_hr_bpm(pre, bundle["fs"])
    result["pre_fusion_hr_bpm"] = pre_hr
    result["pre_peak_count"] = pre_count
    if bundle["contact"] is not None:
        contact_hr, contact_count = interval_hr_bpm(bundle["contact"], bundle["fs"])
        result["contact_hr_bpm"] = contact_hr
        result["contact_peak_count"] = contact_count
    evidence, _, _, _ = mix_evidence(bundle["corr"], bundle["hist"], params)
    score, _ = attend(evidence, params)
    attention = parabolic_delay_ms(score)
    refined = [item for item in learned_delay_signal(bundle["delays_ms"], score) if item is not None]
    result["learned_delay_signal_ms"] = None if not refined else float(np.median(np.asarray(refined)))
    chosen, source = agreed_delay(bundle, attention)
    # 注意力和峰时延写成同一个数。对不上的那一个不再单独报。
    result["attention_curve_ms"] = None if hugging_edge(attention) else attention
    result["attention_delay_ms"] = chosen
    if chosen is None:
        result["delay_ms"] = None
        result["reason"] = "no_delay_peak"
        return result
    result["delay_source"] = source
    result["delay_ms"] = float(chosen)
    fuse_delay = float(chosen)
    cheek = bundle["cleaned_c"]
    if source == "correlation" and float(bundle.get("corr_sign", 1.0)) < 0.0:
        cheek = -cheek
    enhanced = fuse(bundle["cleaned_f"], cheek, fuse_delay, bundle["fs"])
    enhanced, shaped = maybe_emphasize(enhanced, bundle["fs"], bundle.get("fundamental_hz"))
    result["shaped"] = bool(shaped)
    post_hr, post_count = interval_hr_bpm(enhanced, bundle["fs"])
    result["enhanced_hr_bpm"] = post_hr
    result["enhanced_peak_count"] = post_count
    result["enhanced_std"] = float(np.std(enhanced))
    return result


def delay_distribution_loss(score, target_ms):
    """交叉熵的目标中心是预先放入的时延，不是 0。"""
    logits = score / SOFTMAX_TEMP
    pred = _softmax(logits)
    target = _softmax(-0.5 * ((LAGS_MS - float(target_ms)) / 4.0) ** 2)
    loss = float(-np.sum(target * np.log(pred + 1e-12)))
    grad_score = (pred - target) / SOFTMAX_TEMP
    return loss, grad_score


def _grad_attend(grad_score, evidence, taps):
    grad_evidence = taps[0] * grad_score
    grad_taps = np.zeros(3, dtype=np.float64)
    grad_taps[0] = float(np.dot(grad_score, evidence))
    for index, offset in ((1, 2), (2, 4)):
        if offset >= evidence.size:
            continue
        grad_taps[index] = float(
            np.dot(grad_score[offset:], evidence[:-offset]) + np.dot(grad_score[:-offset], evidence[offset:])
        )
        grad_evidence[:-offset] = grad_evidence[:-offset] + taps[index] * grad_score[offset:]
        grad_evidence[offset:] = grad_evidence[offset:] + taps[index] * grad_score[:-offset]
    return grad_evidence, grad_taps


def loss_and_grad(bundle, params, target_ms):
    """只更新延迟轴上的混合和核。背景增益没有参数，梯度到不了那里，也不能把它训成 0。"""
    grads = {key: np.zeros_like(value) for key, value in params.items()}
    if bundle["rejected"] or target_ms is None or not bundle["stable"]:
        return 100.0, grads, None
    evidence, corr_n, hist_n, weights = mix_evidence(bundle["corr"], bundle["hist"], params)
    score, taps = attend(evidence, params)
    loss, grad_score = delay_distribution_loss(score, target_ms)
    grad_evidence, grad_taps = _grad_attend(grad_score, evidence, taps)
    grad_weights = np.array(
        [float(np.dot(grad_evidence, corr_n)), float(np.dot(grad_evidence, hist_n))],
        dtype=np.float64,
    )
    grads["mix"] = grad_weights * _sigmoid(params["mix"])
    grads["kernel"] = grad_taps * _sigmoid(params["kernel"])
    return loss, grads, parabolic_delay_ms(score)
