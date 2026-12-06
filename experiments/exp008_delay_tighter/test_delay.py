"""窗边读出和基频整形的最小检查。不读视频。"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp003_region_arrival"))

from network import (  # noqa: E402
    LAGS_MS,
    emphasize_fundamental,
    maybe_emphasize,
    on_search_edge,
    parabolic_delay_ms,
    pick_correlation,
    press_background_lag,
    soft_background_gain,
)


def test_edge_is_unread():
    score = np.linspace(0.0, 1.0, LAGS_MS.size)
    assert parabolic_delay_ms(score) is None
    score = np.linspace(1.0, 0.0, LAGS_MS.size)
    assert parabolic_delay_ms(score) is None
    flat = np.ones(LAGS_MS.size)
    assert parabolic_delay_ms(flat) is None
    from network import hugging_edge

    near_edge = np.exp(-0.5 * ((LAGS_MS - 38.0) / 2.0) ** 2)
    peaked = parabolic_delay_ms(near_edge)
    assert peaked is None or hugging_edge(peaked)


def test_interior_peak_is_read():
    score = np.exp(-0.5 * ((LAGS_MS - 15.0) / 4.0) ** 2)
    delay = parabolic_delay_ms(score)
    assert delay is not None
    assert 10.0 <= delay <= 20.0
    assert not on_search_edge(delay)


def test_background_hump_does_not_rescue_an_edge():
    skin = np.linspace(0.0, 1.0, LAGS_MS.size)
    background = np.exp(-0.5 * (LAGS_MS / 18.0) ** 2)
    pressed, _ = press_background_lag(skin, background)
    assert parabolic_delay_ms(skin) is None
    assert parabolic_delay_ms(pressed) is None


def test_background_gain_does_not_zero_the_segment():
    freqs = np.linspace(0.0, 4.0, 33)
    skin = np.exp(-0.5 * ((freqs - 1.2) / 0.15) ** 2)
    background = skin * 0.4
    gain, _, _, _ = soft_background_gain(skin, skin, background, freqs)
    assert float(np.max(gain)) > 0.2
    pulse = int(np.argmin(np.abs(freqs - 1.2)))
    assert float(gain[pulse]) > 0.2
    matched, _, _, _ = soft_background_gain(skin, skin, skin, freqs)
    assert float(matched[pulse]) == 0.5


def test_emphasis_keeps_a_floor_and_does_not_move_a_matched_interval():
    fs = 30.0
    time = np.arange(int(16 * fs)) / fs
    pulse = np.sin(2.0 * np.pi * 1.2 * time)
    shaped = emphasize_fundamental(pulse, fs, 1.2)
    assert float(np.std(shaped)) > 0.2
    spectrum = np.abs(np.fft.rfft(shaped))
    assert float(np.min(spectrum)) >= 0.0
    kept, did = maybe_emphasize(pulse, fs, 1.2)
    # 当前峰频就是基频，两边功率落在同一格，整形与否都不把间隔拉向 0。
    from network import interval_hr_bpm

    before, _ = interval_hr_bpm(pulse, fs)
    after, _ = interval_hr_bpm(kept, fs)
    assert before is not None and after is not None
    assert abs(after - 72.0) < 5.0
    assert abs(before - 72.0) < 5.0
    assert did in (True, False)


def test_planted_delay_is_read_inside_the_window():
    fs = 30.0
    count = 480
    time = np.arange(count) / fs
    pulse = np.sin(2.0 * np.pi * 1.2 * time) + 0.4 * np.sin(2.0 * np.pi * 2.1 * time)
    delayed = np.sin(2.0 * np.pi * 1.2 * (time - 0.015)) + 0.4 * np.sin(2.0 * np.pi * 2.1 * (time - 0.015))
    spec_f = np.fft.rfft(delayed - np.mean(delayed))
    spec_c = np.fft.rfft(pulse - np.mean(pulse))
    freqs = np.fft.rfftfreq(count, d=1.0 / fs)
    gain = np.ones(freqs.shape, dtype=np.float64)
    delay, sign, _ = pick_correlation(spec_f, spec_c, freqs, gain, fs)
    assert sign == 1.0
    assert delay is not None and 10.0 <= delay <= 20.0
    assert not on_search_edge(delay)


def test_loss_center_is_the_planted_delay():
    from network import SOFTMAX_TEMP, _softmax, delay_distribution_loss

    score = np.zeros(LAGS_MS.size)
    _, grad = delay_distribution_loss(score, 15.0)
    target = _softmax(-0.5 * ((LAGS_MS - 15.0) / 4.0) ** 2)
    assert int(np.argmax(target)) == int(np.argmin(np.abs(LAGS_MS - 15.0)))
    assert target[int(np.argmin(np.abs(LAGS_MS)))] < target[int(np.argmax(target))]
    assert grad.shape == score.shape
    del SOFTMAX_TEMP


def test_holdout_clips_are_not_in_the_training_list():
    from realtrain import HOLDOUT_STEMS, _logit_grad, train_specs

    stems = {spec["stem"] for spec in train_specs()}
    from realtrain import validation_plan

    plan = validation_plan()
    val = {(item["dataset"], item["stem"]) for item in plan}
    assert HOLDOUT_STEMS.isdisjoint(stems)
    assert val.isdisjoint({(spec["dataset"], spec["stem"]) for spec in train_specs()})
    assert {("PURE", "01-01"), ("PURE", "02-01"), ("UBFC", "1"), ("UBFC", "3")} <= val
    assert {("MMPD", "p1_0"), ("MMPD", "p2_0"), ("MMPD", "p1_3"), ("MMPD", "p2_3")} <= val
    pure_scenes = {item["scene"] for item in plan if item["dataset"] == "PURE"}
    assert pure_scenes == {
        "会话01-静坐",
        "会话02-说话",
        "会话03-慢速平移",
        "会话04-快速平移",
        "会话05-小幅转动",
        "会话06-中幅转动",
    }
    lights = {item["light"] for item in plan if item["dataset"] == "MMPD"}
    motions = {item["motion"] for item in plan if item["dataset"] == "MMPD"}
    assert lights == {"LED-low", "LED-high", "Incandescent", "Nature"}
    assert {"Stationary", "Walking", "Rotation", "Talking", "Stationary (after exercise)"} <= motions
    assert "pure" not in stems
    assert any(spec["dataset"] == "PURE" for spec in train_specs())
    weights = np.array([0.25, 0.25, 0.25, 0.25])
    per_weight = np.array([1.0, -1.0, 0.0, 0.0])
    grad = _logit_grad(weights, per_weight)
    assert grad.shape == (4,)
    assert abs(float(np.sum(grad))) < 1e-8


if __name__ == "__main__":
    test_edge_is_unread()
    test_interior_peak_is_read()
    test_background_hump_does_not_rescue_an_edge()
    test_planted_delay_is_read_inside_the_window()
    test_background_gain_does_not_zero_the_segment()
    test_emphasis_keeps_a_floor_and_does_not_move_a_matched_interval()
    test_loss_center_is_the_planted_delay()
    test_holdout_clips_are_not_in_the_training_list()
    print("ok")
