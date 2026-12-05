"""共享的绿通道权重和短 FIR。

损失只拉波形和接触式的相关。没有功率谱距离，也没有把两区时间差拉向零的项。
权重是逐时刻的线性组合，FIR 对两区用同一组系数，相对延迟不会被这个入口消掉。
"""

import numpy as np

from signals import bandpass, pearson


def _softmax(logits):
    shifted = logits - np.max(logits)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent)


def _channel_band(rgb, fs, band):
    rgb = np.asarray(rgb, dtype=np.float64)
    filtered = np.empty_like(rgb)
    for channel in range(rgb.shape[1]):
        filtered[:, channel] = bandpass(rgb[:, channel], fs, band[0], band[1])
    return filtered


def correlation_loss(weights, rgb_f, rgb_c, contact):
    """1 减两区与接触式相关的平均。绿通道权重要保持最大，否则加惩罚。"""
    pulse_f = rgb_f @ weights
    pulse_c = rgb_c @ weights
    loss = 1.0 - 0.5 * (pearson(pulse_f, contact) + pearson(pulse_c, contact))
    if weights[1] < weights[0]:
        loss += 2.0 * float(weights[0] - weights[1])
    if weights[1] < weights[2]:
        loss += 2.0 * float(weights[2] - weights[1])
    return float(loss)


def fit_green_weights(samples, steps, lr, band=(0.7, 3.0)):
    """samples: (rgb_f, rgb_c, contact, fs) 列表。返回绿通道主导的 3 维权重和损失。"""
    band = (float(band[0]), float(band[1]))
    band_samples = []
    for rgb_f, rgb_c, contact, fs in samples:
        filtered_contact = bandpass(contact, fs, *band)
        band_samples.append(
            (_channel_band(rgb_f, fs, band), _channel_band(rgb_c, fs, band), filtered_contact)
        )
    logits = np.array([-1.5, 1.5, -1.5], dtype=np.float64)

    def total(candidate):
        weights = _softmax(candidate)
        losses = [correlation_loss(weights, rgb_f, rgb_c, contact) for rgb_f, rgb_c, contact in band_samples]
        return float(np.mean(losses))

    initial = total(logits)
    for _ in range(int(steps)):
        base = total(logits)
        gradient = np.zeros(3, dtype=np.float64)
        epsilon = 1e-3
        for index in range(3):
            trial = logits.copy()
            trial[index] += epsilon
            gradient[index] = (total(trial) - base) / epsilon
        step = float(lr)
        improved = False
        for _ in range(8):
            trial = logits - step * gradient
            if total(trial) < base - 1e-8:
                logits = trial
                improved = True
                break
            step *= 0.5
        if not improved:
            break
    weights = _softmax(logits)
    return weights, initial, total(logits)


def fit_shared_fir(rgb_f, rgb_c, contact, fs, weights, taps, band=(0.7, 3.0)):
    """同一组 FIR 系数同时拟合前额和脸颊，目标是接触式波形。"""
    band = (float(band[0]), float(band[1]))
    pulse_f = bandpass(np.asarray(rgb_f, dtype=np.float64) @ weights, fs, *band)
    pulse_c = bandpass(np.asarray(rgb_c, dtype=np.float64) @ weights, fs, *band)
    target = bandpass(np.asarray(contact, dtype=np.float64), fs, *band)

    def design(series):
        matrix = np.zeros((series.size, taps), dtype=np.float64)
        for lag in range(taps):
            matrix[lag:, lag] = series[: series.size - lag]
        return matrix

    coeff, _, _, _ = np.linalg.lstsq(
        np.concatenate([design(pulse_f), design(pulse_c)], axis=0),
        np.concatenate([target, target], axis=0),
        rcond=None,
    )

    def apply(series):
        filtered = np.zeros(series.size, dtype=np.float64)
        for lag in range(taps):
            filtered[lag:] += coeff[lag] * series[: series.size - lag]
        return filtered

    before = 0.5 * (pearson(pulse_f, target) + pearson(pulse_c, target))
    after_f, after_c = apply(pulse_f), apply(pulse_c)
    after = 0.5 * (pearson(after_f, target) + pearson(after_c, target))
    return coeff, float(before), float(after), after_f, after_c
