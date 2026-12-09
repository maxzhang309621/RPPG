"""10 秒段上的频谱心率。预测和参考用同一套算法。"""

import numpy as np
from scipy import signal


FS = 30.0
LOW_HZ = 0.75
HIGH_HZ = 3.0
SEGMENT = 300
WARMUP = 32


def heart_rate_bpm(wave, fs=FS, low=LOW_HZ, high=HIGH_HZ):
    """带通后取 0.75–3 Hz 的频谱峰。零填充到 0.5 bpm 一格。"""
    wave = np.asarray(wave, dtype=np.float64)
    if wave.size < int(fs * 8) or not np.isfinite(wave).all() or float(np.std(wave)) < 1e-6:
        return float("nan")
    wave = wave - np.mean(wave)
    nyquist = fs / 2.0
    butter_b, butter_a = signal.butter(2, [low / nyquist, high / nyquist], btype="bandpass")
    filtered = signal.filtfilt(butter_b, butter_a, wave)
    bin_hz = 0.5 / 60.0
    nfft = max(int(filtered.size), int(round(fs / bin_hz)))
    spectrum = np.abs(np.fft.rfft(filtered, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    keep = (freqs >= low) & (freqs <= high)
    if not np.any(keep):
        return float("nan")
    peak = freqs[keep][int(np.argmax(spectrum[keep]))]
    return float(peak * 60.0)


def segment_pairs(prediction, label, warmup=WARMUP, segment=SEGMENT):
    """预热之后每 segment 帧切一段，尾部不足一段就丢掉。"""
    prediction = np.asarray(prediction, dtype=np.float64)
    label = np.asarray(label, dtype=np.float64)
    start = warmup
    pairs = []
    while start + segment <= prediction.size and start + segment <= label.size:
        pairs.append((prediction[start:start + segment], label[start:start + segment], start))
        start += segment
    return pairs


def waveform_correlation(prediction, label):
    prediction = np.asarray(prediction, dtype=np.float64)
    label = np.asarray(label, dtype=np.float64)
    prediction = prediction - np.mean(prediction)
    label = label - np.mean(label)
    if float(np.std(prediction)) < 1e-6 or float(np.std(label)) < 1e-6:
        return float("nan")
    return float(np.corrcoef(prediction, label)[0, 1])


def summarize(predicted, reference):
    predicted = np.asarray(predicted, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    mask = np.isfinite(predicted) & np.isfinite(reference)
    predicted = predicted[mask]
    reference = reference[mask]
    result = {"n": int(predicted.size), "mae": None, "median": None, "pearson": None}
    if predicted.size == 0:
        return result
    error = predicted - reference
    result["mae"] = float(np.mean(np.abs(error)))
    result["median"] = float(np.median(np.abs(error)))
    if predicted.size >= 2 and float(np.std(predicted)) > 0 and float(np.std(reference)) > 0:
        result["pearson"] = float(np.corrcoef(predicted, reference)[0, 1])
    return result
