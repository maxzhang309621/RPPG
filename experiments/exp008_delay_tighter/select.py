"""在几条融合波形里留下峰间隔，不把谐波收成正弦。

时延先在亮度、绿通道、POS、CHROM 上各读一个不贴边的数，再取彼此相差不超过 8 ms
的最大一簇的中位数。注意力和这个中位数是同一个数。

心率只读融合波形的相邻峰间隔。候选是上面四条，加上 POS 与绿通道按标准差相加，
以及亮度、绿通道、POS 再过一遍 0.8–2.2 Hz。丢掉两半段差过 8 bpm、峰数太少、
或者峰间隔落在更强的半频上的那条。剩下的读数里取彼此相差不超过 4 bpm 的最大一簇，
簇里留峰间隔比最近的谱峰高出最多的那条：接触式的峰也会被二次谐波往前顶，
收成正弦后这段高出的部分会消失。不用时延换算心率。
"""

import numpy as np

from network import (
    agreed_delay,
    curve_prominence,
    fuse,
    hugging_edge,
    initial_params,
    interval_hr_bpm,
    mix_evidence,
    attend,
    parabolic_delay_ms,
    prepare,
)
from signals import LUMA_WEIGHTS, bandpass, pos_alpha, project_rgb

CLUSTER_MS = 8.0
RATE_CLUSTER_BPM = 4.0
HALF_GAP_MAX = 8.0
BIAS_LO = -3.0
BIAS_HI = 8.0


def _chrom(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    mean = np.mean(rgb, axis=0)
    mean = np.where(np.abs(mean) < 1e-6, 1e-6, mean)
    norm = rgb / mean
    xs = 3.0 * norm[:, 0] - 2.0 * norm[:, 1]
    ys = 1.5 * norm[:, 0] + norm[:, 1] - 1.5 * norm[:, 2]
    alpha = float(np.std(xs) / (np.std(ys) + 1e-8))
    return xs - alpha * ys


def project_named(rgb_f, rgb_c, rgb_b, kind, fs):
    if kind == "luma":
        return rgb_f @ LUMA_WEIGHTS, rgb_c @ LUMA_WEIGHTS, rgb_b @ LUMA_WEIGHTS
    if kind == "green":
        return rgb_f[:, 1], rgb_c[:, 1], rgb_b[:, 1]
    if kind == "pos":
        alpha = pos_alpha(rgb_f, fs)
        return (
            project_rgb(rgb_f, "pos", fs, alpha=alpha),
            project_rgb(rgb_c, "pos", fs, alpha=alpha),
            project_rgb(rgb_b, "pos", fs, alpha=alpha),
        )
    if kind == "chrom":
        return _chrom(rgb_f), _chrom(rgb_c), _chrom(rgb_b)
    raise KeyError(kind)


def _unit(series):
    values = np.asarray(series, dtype=np.float64)
    values = values - np.mean(values)
    scale = float(np.std(values))
    if scale < 1e-8:
        return values
    return values / scale


def spectral_peaks(series, fs, lo=0.7, hi=3.0):
    values = np.asarray(series, dtype=np.float64)
    values = values - np.mean(values)
    if values.size < 8:
        return []
    window = np.hanning(values.size)
    nfft = max(values.size, int(round(float(fs) / 0.01)))
    spectrum = np.abs(np.fft.rfft(values * window, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(fs))
    found = []
    for index in range(1, spectrum.size - 1):
        if not (lo <= freqs[index] <= hi):
            continue
        if spectrum[index] < spectrum[index - 1] or spectrum[index] <= spectrum[index + 1]:
            continue
        left, center, right = float(spectrum[index - 1]), float(spectrum[index]), float(spectrum[index + 1])
        denom = left - 2.0 * center + right
        delta = 0.0 if abs(denom) < 1e-12 else float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
        hz = float(freqs[index] + delta * (freqs[1] - freqs[0]))
        found.append((center, 60.0 * hz))
    found.sort(reverse=True)
    return found


def _half_gap(series, fs):
    hr, count = interval_hr_bpm(series, fs)
    mid = max(int(series.size) // 2, 1)
    pad = max(mid // 5, 1)
    left, _ = interval_hr_bpm(series[: mid + pad], fs)
    right, _ = interval_hr_bpm(series[max(0, mid - pad) :], fs)
    if hr is None or left is None or right is None:
        return hr, None, count
    return float(hr), abs(float(left) - float(right)), count


def describe_wave(series, fs):
    hr, gap, count = _half_gap(series, fs)
    peaks = spectral_peaks(series, fs)
    info = {
        "hr": None if hr is None else float(hr),
        "gap": None if gap is None else float(gap),
        "n": int(count),
        "bias": None,
        "ok": False,
        "reason": "no_interval",
    }
    if hr is None or not peaks:
        return info
    nearest = min(peaks, key=lambda item: abs(item[1] - float(hr)))
    dominant = peaks[0][1]
    bias = float(hr) - float(nearest[1])
    info["bias"] = bias
    if int(count) < 12:
        info["reason"] = "few_peaks"
        return info
    if gap is None or gap > HALF_GAP_MAX:
        info["reason"] = "half_gap"
        return info
    if float(hr) > 150.0:
        info["reason"] = "double_rate"
        return info
    # 峰间隔比最强的那格高出一截时，寻峰把一拍拆开了，不拿来和接触式比。
    if float(hr) > float(dominant) + 18.0:
        info["reason"] = "harmonic"
        return info
    if bias < BIAS_LO or bias > BIAS_HI:
        info["reason"] = "bias"
        return info
    info["ok"] = True
    info["reason"] = "ok"
    return info


def _largest_group(names, key_of):
    best = []
    for seed in names:
        group = [name for name in names if abs(key_of(name) - key_of(seed)) <= RATE_CLUSTER_BPM]
        if len(group) > len(best):
            best = group
    return best


def choose_wave(named_waves, fs):
    infos = {name: describe_wave(wave, fs) for name, wave in named_waves.items()}
    usable = [name for name, info in infos.items() if info["ok"]]
    if not usable:
        return None, infos
    group = _largest_group(usable, lambda name: float(infos[name]["hr"]))
    smallest_gap = min(float(infos[name]["gap"]) for name in group)
    # 两半段已经和最稳的那条差不多时，才比较谐波把峰间隔抬高的那一截。
    # 抬得更高的那条更接近接触式这种带谐波的峰，而不是更接近一根正弦。
    close = [name for name in group if float(infos[name]["gap"]) <= smallest_gap + 3.0]
    chosen = max(close, key=lambda name: (float(infos[name]["bias"]), -float(infos[name]["gap"])))
    return chosen, infos


def _bundle_delay(bundle, params):
    if bundle["rejected"]:
        return None, None, 0.0
    evidence, _, _, _ = mix_evidence(bundle["corr"], bundle["hist"], params)
    score, _ = attend(evidence, params)
    attention = parabolic_delay_ms(score)
    delay, source = agreed_delay(bundle, attention)
    prominence = curve_prominence(bundle["corr"])
    if source == "agreed":
        prominence += 1.0
    return delay, source, prominence


def cluster_delay(readings):
    """readings: (kind, delay, prominence, source)。返回中位数和参与的名字。"""
    valid = [item for item in readings if item[1] is not None and not hugging_edge(item[1])]
    if not valid:
        return None, []
    best = []
    best_key = (-1, -1, -np.inf)
    for _, delay, _, _ in valid:
        group = [item for item in valid if abs(float(item[1]) - float(delay)) <= CLUSTER_MS]
        agreed = sum(1 for item in group if item[3] == "agreed")
        prom = float(sum(item[2] for item in group))
        # 拍时延和相关峰已经对上的那一簇优先。只靠相关峰凑在一起的，排在后面。
        key = (agreed, len(group), prom)
        if key > best_key:
            best = group
            best_key = key
    delays = np.asarray([float(item[1]) for item in best], dtype=np.float64)
    return float(np.median(delays)), [item[0] for item in best]


def _fused_from_bundle(bundle, delay_ms):
    # 时延只做平移。极性留在各条投影自己的波形里，不按别的投影的相关符号翻转。
    return fuse(bundle["cleaned_f"], bundle["cleaned_c"], delay_ms, bundle["fs"])


def evaluate_regions(rgb_f, rgb_c, rgb_b, contact, fs, params=None):
    """返回融合后的峰间隔、和注意力写成同一个数的时延。"""
    if params is None:
        params = initial_params()
    fs = float(fs)
    bundles = {}
    readings = []
    for kind in ("luma", "green", "pos", "chrom"):
        fore, cheek, background = project_named(rgb_f, rgb_c, rgb_b, kind, fs)
        bundle = prepare(fore, cheek, background, contact, fs)
        bundles[kind] = bundle
        delay, source, prominence = _bundle_delay(bundle, params)
        readings.append((kind, delay, prominence, source))
    delay_ms, delay_kinds = cluster_delay(readings)
    luma = bundles["luma"]
    contact_hr = None
    contact_count = 0
    if luma["contact"] is not None:
        contact_hr, contact_count = interval_hr_bpm(luma["contact"], fs)
    pre = 0.5 * (luma["raw_f"] + luma["raw_c"])
    pre_hr, pre_count = interval_hr_bpm(pre, fs)
    result = {
        "delay_ms": delay_ms,
        "attention_delay_ms": delay_ms,
        "delay_kinds": delay_kinds,
        "delay_readings": [
            {"kind": kind, "delay_ms": delay, "source": source}
            for kind, delay, _, source in readings
        ],
        "contact_hr_bpm": contact_hr,
        "contact_peak_count": contact_count,
        "pre_fusion_hr_bpm": pre_hr,
        "pre_peak_count": pre_count,
        "enhanced_hr_bpm": None,
        "enhanced_peak_count": 0,
        "wave": None,
        "wave_infos": {},
        "weight_max": luma["weight_max"],
        "weight_sum": luma["weight_sum"],
        "gain_lifted": luma["gain_lifted"],
        "rejected": bool(luma["rejected"]),
        "reason": luma["reason"],
    }
    if delay_ms is None or luma["rejected"]:
        result["reason"] = "no_delay_peak" if delay_ms is None else luma["reason"]
        return result
    waves = {}
    for kind, bundle in bundles.items():
        waves[kind] = _fused_from_bundle(bundle, delay_ms)
    waves["pos+green"] = _unit(waves["pos"]) + _unit(waves["green"])
    for kind in ("luma", "green", "pos"):
        waves[kind + "_tight"] = bandpass(waves[kind], fs, 0.8, 2.2)
    chosen, infos = choose_wave(waves, fs)
    result["wave_infos"] = {name: {key: value for key, value in info.items()} for name, info in infos.items()}
    result["wave"] = chosen
    if chosen is None:
        result["reason"] = "no_stable_wave"
        return result
    post_hr, post_count = interval_hr_bpm(waves[chosen], fs)
    result["enhanced_hr_bpm"] = post_hr
    result["enhanced_peak_count"] = post_count
    result["enhanced_std"] = float(np.std(waves[chosen]))
    result["reason"] = "ok"
    return result
