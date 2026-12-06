"""差分之后，在候选时延上学习延迟信号。

前额和脸颊先做同一组固定的一阶差分，得到两条变化信号，用来削慢的运动。
系数是 [1, -1]，两条一样。这不是 PhysFormer 的 CDC_T，也不学习。

峰时延是这两条变化信号上的前额峰时刻减脸颊峰时刻，单位毫秒。正值表示前额更晚。

注意力的 token 是候选时延，从 −40 ms 到 +40 ms，每 1 ms 一格。
打分只看毫秒轴上相邻的时延：每个时延只向左右几毫秒借证据。
不是特征的 Q、K 内积，也不除以 gra_sharp。没有时空 4×4 token。
读出是这条延迟信号的抛物线峰，不用整窗 softmax 的期望，避免对称窗把读数拉向 0。

学到的延迟只用来把前额平移到和脸颊对齐，两条加起来成为增强波形。
心率只读增强波形上相邻峰的间隔，不用时延换算，也不做功率谱上的心率交叉熵。

背景幅度达到较弱皮肤路的 0.5 倍时，该频率权重为 0。0.5 不进参数。
"""

import numpy as np

from signals import (
    _jitter_ms,
    bandpass,
    beat_delays,
    estimate_lag_sec,
    peak_times,
    power_spectrum,
    select_shared_skin_peak,
    spectral_peaks,
)

LAGS_MS = np.arange(-40.0, 40.0 + 1e-9, 1.0)
LAGS_SEC = LAGS_MS / 1000.0
HARD_BG_RATIO = 0.5
BAND = (0.7, 3.0)
# 核只依赖时延差，并且左右对称。对称核挪不动一个单峰，也就不会把峰滑向 0。
KERNEL_OFFSETS = (0, 2, 4)
SOFTMAX_TEMP = 0.35
STABLE_MS = 40.0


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


def parabolic_delay_ms(score):
    """延迟曲线的峰，单位毫秒。曲线没有正的峰时不报数。"""
    if score is None or score.size == 0 or not np.any(np.isfinite(score)):
        return None
    if float(np.max(score)) <= 1e-12:
        return None
    peak = int(np.argmax(score))
    delay = float(LAGS_MS[peak])
    if 0 < peak < score.size - 1:
        left, center, right = float(score[peak - 1]), float(score[peak]), float(score[peak + 1])
        denom = left - 2.0 * center + right
        if abs(denom) > 1e-12:
            delta = float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
            delay = float(LAGS_MS[peak] + delta)
    return delay


def correlation_curve(spec_f, spec_c, freqs):
    """清理后的交叉谱在每个候选时延上的对齐程度。前额更晚时，峰在正的毫秒上。"""
    cross = spec_c * np.conj(spec_f)
    phase = -2.0 * np.pi * freqs[:, None] * LAGS_SEC[None, :]
    return np.real(cross[:, None] * np.exp(1j * phase)).sum(axis=0)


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
            mass[lo] += 1.0
            continue
        mass[lo] += 1.0 - frac
        mass[lo + 1] += frac
    return mass


def gate_differenced(fore_d, cheek_d, bg_d, fs, peak_match_hz):
    """三条硬门里的前两条，加背景够响则权重为 0。

    峰要在前额和脸颊都有。背景里有同一个峰，或者背景幅度达到较弱皮肤路的 0.5 倍，权重就是 0。
    """
    fore_d = np.asarray(fore_d, dtype=np.float64)
    cheek_d = np.asarray(cheek_d, dtype=np.float64)
    bg_d = np.asarray(bg_d, dtype=np.float64)
    count = int(min(fore_d.size, cheek_d.size, bg_d.size))
    fore_d, cheek_d, bg_d = fore_d[:count], cheek_d[:count], bg_d[:count]
    spec_f = np.fft.rfft(fore_d - np.mean(fore_d))
    spec_c = np.fft.rfft(cheek_d - np.mean(cheek_d))
    spec_b = np.fft.rfft(bg_d - np.mean(bg_d))
    freqs = np.fft.rfftfreq(count, d=1.0 / float(fs))
    power_freqs, power_f = power_spectrum(fore_d, fs)
    _, power_c = power_spectrum(cheek_d, fs)
    _, power_b = power_spectrum(bg_d, fs)
    if power_freqs.shape != freqs.shape or not np.allclose(power_freqs, freqs):
        raise RuntimeError("峰检测和重建用的不是同一组频率")
    peaks_f = spectral_peaks(freqs, power_f, BAND)
    peaks_c = spectral_peaks(freqs, power_c, BAND)
    peaks_b = spectral_peaks(freqs, power_b, BAND)
    chosen, vetoed = select_shared_skin_peak(
        freqs, peaks_f, peaks_c, peaks_b, (power_f, power_c), float(peak_match_hz)
    )
    skin = np.minimum(np.abs(spec_f), np.abs(spec_c))
    ratio = np.full(freqs.shape, np.inf, dtype=np.float64)
    audible = skin > 0.0
    ratio[audible] = np.abs(spec_b)[audible] / skin[audible]
    veto_hz = [float(item["hz"]) for item in vetoed]
    for index, freq in enumerate(freqs):
        freq = float(freq)
        if freq < BAND[0] or freq > BAND[1]:
            continue
        if audible[index] and float(ratio[index]) >= HARD_BG_RATIO:
            veto_hz.append(freq)
    if chosen is not None:
        nearest = int(np.argmin(np.abs(freqs - float(chosen["hz"]))))
        if float(ratio[nearest]) >= HARD_BG_RATIO:
            veto_hz.append(float(chosen["hz"]))
            chosen = None
    mask = np.zeros(freqs.shape, dtype=np.float64)
    if chosen is not None:
        for index, freq in enumerate(freqs):
            freq = float(freq)
            if freq < BAND[0] or freq > BAND[1]:
                continue
            if abs(freq - float(chosen["hz"])) > float(peak_match_hz):
                continue
            if (not audible[index]) or float(ratio[index]) >= HARD_BG_RATIO:
                continue
            mask[index] = 1.0
    cleaned_f = np.fft.irfft(spec_f * mask, n=count)
    cleaned_c = np.fft.irfft(spec_c * mask, n=count)
    return {
        "cleaned_f": cleaned_f,
        "cleaned_c": cleaned_c,
        "spec_f": spec_f * mask,
        "spec_c": spec_c * mask,
        "freqs": freqs,
        "chosen_hz": None if chosen is None else float(chosen["hz"]),
        "vetoed_hz": sorted({round(float(hz), 4) for hz in veto_hz}),
        "rejected": chosen is None or float(np.sum(mask)) < 1.0,
    }


def _aligned_corr(skin, contact, fs, max_lag_sec=0.4):
    """±400 ms 里最高的相关。接触式往往晚大约四分之一拍，零延迟上的相关会接近 0，不能用来判极性。"""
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
    """前半段拍和后半段拍的中位时延。用来看两区时延有没有稳住。"""
    if len(delays_ms) < 2:
        return None, None
    mid = len(delays_ms) // 2
    left = float(np.median(np.asarray(delays_ms[:mid], dtype=np.float64)))
    right = float(np.median(np.asarray(delays_ms[mid:], dtype=np.float64)))
    return left, right


def measure_cleaned_delay(cleaned_f, cleaned_c, contact_d, fs, frequency, agree_ms):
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
    if frequency is None or contact_d is None:
        empty["reason"] = "no_contact" if frequency is not None else "no_kept_peak"
        return empty
    fore_b = bandpass(cleaned_f, fs, *BAND)
    cheek_b = bandpass(cleaned_c, fs, *BAND)
    contact_b = bandpass(contact_d, fs, *BAND)
    flipped = False
    # 只在对齐之后反号明显更好时才翻转。零延迟相关接近 0 时不翻转。
    if _aligned_corr(-fore_b, contact_b, fs) > _aligned_corr(fore_b, contact_b, fs) + 0.05:
        fore_b = -fore_b
        cheek_b = -cheek_b
        flipped = True
    if _aligned_corr(-cheek_b, contact_b, fs) > _aligned_corr(cheek_b, contact_b, fs) + 0.05:
        empty["polarity_flipped"] = flipped
        empty["reason"] = "polarity_conflict"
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
        max_region_sec=float(agree_ms) / 1000.0,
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


def prepare(fore, cheek, background, contact, fs, peak_match_hz, agree_ms):
    """差分、硬门、清理后的峰时延，以及延迟轴上的两条证据。"""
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
    gated = gate_differenced(fore_d, cheek_d, bg_d, fs, peak_match_hz)
    beats = measure_cleaned_delay(
        gated["cleaned_f"], gated["cleaned_c"], contact_d, fs, gated["chosen_hz"], agree_ms
    )
    half_left, half_right = _split_delay(beats["delays_ms"])
    stable = (
        (not gated["rejected"])
        and beats["delay_ms"] is not None
        and beats["n_beats"] >= 2
        and (beats["delay_std_ms"] is None or beats["delay_std_ms"] <= STABLE_MS)
        and half_left is not None
        and half_right is not None
        and abs(float(half_left) - float(half_right)) <= STABLE_MS
    )
    corr = correlation_curve(gated["spec_f"], gated["spec_c"], gated["freqs"])
    hist = delay_histogram(beats["delays_ms"])
    return {
        "fs": float(fs),
        "rejected": bool(gated["rejected"]),
        "stable": bool(stable),
        "chosen_hz": gated["chosen_hz"],
        "vetoed_hz": gated["vetoed_hz"],
        "cleaned_f": gated["cleaned_f"],
        "cleaned_c": gated["cleaned_c"],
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
        "reason": beats["reason"] if not gated["rejected"] else "background_veto_all",
        "half_delay_ms": [half_left, half_right],
    }


def mix_evidence(corr, hist, params):
    weights = _softplus(params["mix"])
    corr_n = _unit_peak(corr)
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


def heart_rate_bpm(enhanced, fs):
    """相邻峰间隔。不读时延，也不读功率谱。"""
    band = bandpass(enhanced, fs, *BAND)
    times = peak_times(band, fs, 0.35)
    if len(times) < 2:
        return None
    intervals = np.diff(np.asarray(times, dtype=np.float64))
    intervals = intervals[np.isfinite(intervals) & (intervals > 1e-6)]
    if intervals.size == 0:
        return None
    return float(60.0 / np.median(intervals))


def forward(bundle, params):
    """注意力时延、清理后的峰时延，以及增强波形上的心率。"""
    result = {
        "attention_delay_ms": None,
        "delay_ms": None,
        "learned_delay_signal_ms": None,
        "enhanced_hr_bpm": None,
        "frequency_hz": bundle["chosen_hz"],
        "vetoed_hz": bundle["vetoed_hz"],
        "rejected": bool(bundle["rejected"] or not bundle["stable"]),
        "stable": bool(bundle["stable"]),
        "reason": bundle["reason"] if bundle["stable"] or bundle["rejected"] else "unstable_delay",
        "delay_std_ms": bundle["delay_std_ms"],
        "n_beats": bundle["n_beats"],
        "contact_match_rate": bundle["contact_match_rate"],
        "forehead_contact_jitter_ms": bundle["forehead_contact_jitter_ms"],
        "cheek_contact_jitter_ms": bundle["cheek_contact_jitter_ms"],
        "lag_ms": bundle["lag_ms"],
        "polarity_flipped": bundle["polarity_flipped"],
        "half_delay_ms": bundle["half_delay_ms"],
    }
    if bundle["rejected"] or not bundle["stable"]:
        return result
    evidence, _, _, _ = mix_evidence(bundle["corr"], bundle["hist"], params)
    score, _ = attend(evidence, params)
    attention = parabolic_delay_ms(score)
    refined = learned_delay_signal(bundle["delays_ms"], score)
    refined = [item for item in refined if item is not None]
    result["attention_delay_ms"] = attention
    result["delay_ms"] = bundle["delay_ms"]
    result["learned_delay_signal_ms"] = None if not refined else float(np.median(np.asarray(refined)))
    if attention is None:
        result["reason"] = "no_delay_peak"
        return result
    enhanced = fuse(bundle["cleaned_f"], bundle["cleaned_c"], attention, bundle["fs"])
    result["enhanced_hr_bpm"] = heart_rate_bpm(enhanced, bundle["fs"])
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
    """只更新延迟轴上的混合和核。硬门没有参数，梯度到不了那里。"""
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
