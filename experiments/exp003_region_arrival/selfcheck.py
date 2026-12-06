"""代码自检用的构造片段。读回来的毫秒是放进去的延迟，不是受试者测量。"""

import numpy as np

from fit import fit_green_weights, fit_shared_fir
from rois import fixed_masks, masks_from_landmarks, region_rgb
from signals import (
    bandpass,
    beat_delays,
    delays_agree,
    estimate_lag_sec,
    measure_projection,
    peak_times,
    pearson,
    rotation_decision,
)


def _paint(fs=30, seconds=20, forehead_lag=0.015, contact_lag=0.2, pulse_on_background=False):
    count = int(fs * seconds)
    height = width = 48
    time = np.arange(count, dtype=np.float64) / fs
    pulse = np.sin(2.0 * np.pi * 1.2 * time)
    pulse_forehead = np.sin(2.0 * np.pi * 1.2 * (time - forehead_lag))
    contact = np.sin(2.0 * np.pi * 1.2 * (time - contact_lag))
    chroma = np.sin(2.0 * np.pi * 1.7 * time)
    flicker = np.sin(2.0 * np.pi * 2.3 * time)

    forehead, cheek, background = fixed_masks(height, width)
    frames = np.empty((count, height, width, 3), dtype=np.float64)
    frames[:] = np.array([118.0, 118.0, 118.0])
    frames[:, forehead | cheek] = np.array([150.0, 96.0, 82.0])

    def add(mask, pulse_series, chroma_gain, flicker_gain):
        wave = np.stack(
            [
                2.0 * pulse_series + 7.0 * flicker_gain * flicker,
                14.0 * pulse_series + 9.0 * chroma_gain * chroma + 7.0 * flicker_gain * flicker,
                1.0 * pulse_series + 7.0 * flicker_gain * flicker,
            ],
            axis=1,
        )
        frames[:, mask] += wave[:, None, :]

    add(forehead, pulse_forehead, 1.0, 1.0)
    add(cheek, pulse, 1.0, 1.0)
    background_pulse = pulse if pulse_on_background else np.zeros_like(pulse)
    add(background, background_pulse, 2.0, 2.0)
    return np.clip(frames, 0, 255), contact


def _cfg():
    return {
        "band_lo": 0.7,
        "band_hi": 3.0,
        "peak_match_hz": 0.15,
        "stable_std_ms": 40,
        "agree_ms": 40,
        "match_rate_min": 0.6,
        "min_beats": 3,
        "background_min_fraction": 0.02,
    }


def _assert_rotation_switch():
    assert rotation_decision(12.0, 8.0, enabled=False)["status"] == "switch_off"
    assert rotation_decision(12.0, None, enabled=True)["status"] == "not_collected"
    flipped = rotation_decision(20.0, -15.0, enabled=True)
    assert flipped["status"] == "flipped_discarded" and flipped["accepted_ms"] is None
    kept = rotation_decision(20.0, 10.0, enabled=True)
    assert kept["status"] == "kept"
    assert abs(kept["accepted_ms"] - 15.0) < 1e-6
    assert abs(kept["flipped_ms"] - 5.0) < 1e-6


def _readback_ok(delay_ms):
    return delay_ms is not None and 10.0 <= float(delay_ms) <= 20.0


def _pair_delay_ms(fore, cheek, contact, fs, frequency):
    fore_b = bandpass(fore, fs, 0.7, 3.0)
    cheek_b = bandpass(cheek, fs, 0.7, 3.0)
    contact_b = bandpass(contact, fs, 0.7, 3.0)
    if pearson(fore_b, contact_b) < 0.0:
        fore_b = -fore_b
        cheek_b = -cheek_b
    if pearson(cheek_b, contact_b) < 0.0:
        return None, None
    lag_sec = estimate_lag_sec(fore_b, contact_b, fs, max_lag_sec=0.4)
    contact_times = peak_times(contact_b, fs, 0.45 / frequency)
    delays, match_rate, _, _ = beat_delays(fore_b, cheek_b, contact_times, fs, lag_sec)
    if not delays:
        return None, match_rate
    return float(np.median(np.asarray(delays)) * 1000.0), match_rate


def _assert_face_box_leaves_background():
    """脸没有铺满画面时，脸框外必须留下背景。全 1 再涂脸框会把背景涂没。"""
    points = np.zeros((68, 2), dtype=np.float64)
    points[:, 0] = 50.0
    points[:, 1] = 40.0
    points[list(range(17, 27)), 0] = np.linspace(30, 70, 10)
    points[list(range(17, 27)), 1] = 30.0
    points[list(range(36, 48)), 1] = 42.0
    points[[2, 3, 4, 31, 48]] = [[20, 55], [28, 58], [24, 66], [36, 52], [32, 64]]
    points[[12, 13, 14, 35, 54]] = [[80, 55], [72, 58], [76, 66], [64, 52], [68, 64]]
    points[list(range(0, 17)), 0] = np.linspace(18, 82, 17)
    points[list(range(0, 17)), 1] = 70.0
    forehead, cheek, background = masks_from_landmarks(points, 120, 160)
    assert forehead.any() and cheek.any()
    assert float(background.mean()) > 0.02


def run_self_check():
    _assert_rotation_switch()
    _assert_face_box_leaves_background()
    cfg = _cfg()
    band = (cfg["band_lo"], cfg["band_hi"])
    frames, contact = _paint()
    rgb_f, rgb_c, rgb_b, fraction = region_rgb(frames)
    assert fraction >= 0.02

    pos = measure_projection(rgb_f, rgb_c, rgb_b, contact, 30.0, "pos", cfg, fraction)
    luma = measure_projection(rgb_f, rgb_c, rgb_b, contact, 30.0, "luma", cfg, fraction)
    problems = []
    for name, result in (("pos", pos), ("luma", luma)):
        if not result["accepted"]:
            problems.append(f"{name} 未接受: {result['reason']} veto={result['vetoed_hz']}")
            continue
        if abs(result["frequency_hz"] - 1.2) > 0.12:
            problems.append(f"{name} 频率 {result['frequency_hz']}")
        if not _readback_ok(result["delay_ms"]):
            problems.append(f"{name} 延迟 {result['delay_ms']}")
        if result["contact_match_rate"] < 0.8:
            problems.append(f"{name} 接触式匹配 {result['contact_match_rate']}")
    if not any(abs(hz - 1.7) <= 0.12 for hz in pos["vetoed_hz"]):
        problems.append(f"绿通道组合没有否决背景里的 1.7 Hz: {pos['vetoed_hz']}")
    if not any(abs(hz - 2.3) <= 0.12 for hz in luma["vetoed_hz"]):
        problems.append(f"亮度没有否决背景里的 2.3 Hz: {luma['vetoed_hz']}")
    if pos["accepted"] and luma["accepted"] and not delays_agree(pos["delay_ms"], luma["delay_ms"], 40):
        problems.append(f"两种延迟不一致 {pos['delay_ms']} {luma['delay_ms']}")

    leaked_frames, leaked_contact = _paint(pulse_on_background=True)
    leak_f, leak_c, leak_b, leak_fraction = region_rgb(leaked_frames)
    leaked = measure_projection(leak_f, leak_c, leak_b, leaked_contact, 30.0, "luma", cfg, leak_fraction)
    if leaked["accepted"] and leaked["frequency_hz"] is not None and abs(leaked["frequency_hz"] - 1.2) <= 0.12:
        problems.append("背景里也有的 1.2 Hz 仍被留下")

    weights, loss_before, loss_after = fit_green_weights(
        [(rgb_f, rgb_c, contact, 30.0)], steps=40, lr=0.4, band=band
    )
    if not (weights[1] > weights[0] and weights[1] > weights[2]):
        problems.append(f"拟合后绿通道不再主导: {weights.tolist()}")
    if loss_after > loss_before + 1e-6:
        problems.append(f"相关损失上升 {loss_before} -> {loss_after}")
    fitted = measure_projection(rgb_f, rgb_c, rgb_b, contact, 30.0, weights, cfg, fraction)
    if not fitted["accepted"] or not _readback_ok(fitted["delay_ms"]):
        problems.append(f"拟合投影把延迟改掉了: reason={fitted['reason']} delay={fitted['delay_ms']}")

    coeff, pearson_before, pearson_after, fir_f, fir_c = fit_shared_fir(
        rgb_f, rgb_c, contact, 30.0, weights, taps=5, band=band
    )
    fir_delay, _ = _pair_delay_ms(fir_f, fir_c, contact, 30.0, 1.2)
    if not _readback_ok(fir_delay):
        problems.append(f"共享 FIR 后延迟异常: {fir_delay}")

    no_pair = rotation_decision(pos.get("delay_ms"), None, enabled=True)
    if no_pair["status"] != "not_collected":
        problems.append(str(no_pair))
    if problems:
        raise AssertionError(" ; ".join(problems))
    return {
        "status": "code_self_check_passed",
        "planted_forehead_minus_cheek_ms": 15.0,
        "note": "构造信号上的读数只说明规则和拟合入口能跑，不是数据集指标。",
        "pos_delay_ms": pos["delay_ms"],
        "luma_delay_ms": luma["delay_ms"],
        "fit_delay_ms": fitted["delay_ms"],
        "fit_loss_before": loss_before,
        "fit_loss_after": loss_after,
        "fir_pearson_before": pearson_before,
        "fir_pearson_after": pearson_after,
        "fir_delay_ms": fir_delay,
        "fir_taps": [round(float(item), 4) for item in coeff],
        "rotation_without_pair": no_pair["status"],
        "pos_vetoed_hz": pos["vetoed_hz"],
        "luma_vetoed_hz": luma["vetoed_hz"],
        "leaked_pulse_accepted": bool(leaked["accepted"] and leaked["frequency_hz"] and abs(leaked["frequency_hz"] - 1.2) <= 0.12),
    }
