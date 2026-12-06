"""自检：15 ms 能读回，损失中心不是 0，两条卷积不共享，背景周期会被否决。"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data import train_specs, validation_keys  # noqa: E402
from network import DelayNet, delay_distribution_loss, lag_score, read_delay_ms  # noqa: E402


def _sine(delay_s, scale=1.0, freq=1.2, n=450, fs=30.0):
    time = np.arange(n) / fs
    return scale * np.sin(2.0 * np.pi * freq * (time - delay_s))


def _rgb(wave):
    wave = np.asarray(wave, dtype=np.float32)
    return np.stack([wave, wave, wave], axis=-1)


def _forward(model, fore_waves, cheek_waves, bg_waves, valid_f, valid_c, valid_b):
    fore = torch.tensor(np.stack([_rgb(wave) for wave in fore_waves]), dtype=torch.float32).unsqueeze(0)
    cheek = torch.tensor(np.stack([_rgb(wave) for wave in cheek_waves]), dtype=torch.float32).unsqueeze(0)
    background = torch.tensor(np.stack(bg_waves), dtype=torch.float32)
    valid_f = torch.tensor(valid_f, dtype=torch.float32)
    valid_c = torch.tensor(valid_c, dtype=torch.float32)
    valid_b = torch.tensor(valid_b, dtype=torch.float32)
    fore = fore - fore.mean(dim=2, keepdim=True)
    cheek = cheek - cheek.mean(dim=2, keepdim=True)
    with torch.no_grad():
        fore_w, cheek_w = model.waveforms(fore, cheek)
        score = lag_score(fore_w[0], cheek_w[0], background, valid_f, valid_c, valid_b)
    return score


def test_fifteen_ms_is_read():
    model = DelayNet().eval()
    cheek = _sine(0.0)
    fore = _sine(0.015)
    score = _forward(
        model,
        [fore, fore * 0.8],
        [cheek, cheek * 0.9, cheek * 0.7, np.zeros(450)],
        [np.zeros(450), np.zeros(450), np.zeros(450), np.zeros(450)],
        [1, 1],
        [1, 1, 1, 0],
        [1, 0, 0, 0],
    )
    delay = read_delay_ms(score.numpy())
    assert delay is not None and 10.0 <= delay <= 20.0, delay


def test_background_period_is_vetoed():
    model = DelayNet().eval()
    cheek = _sine(0.0)
    fore = _sine(0.015)
    light = _sine(0.0, scale=3.0)
    score = _forward(
        model,
        [fore, fore],
        [cheek, cheek, cheek, cheek],
        [light, np.zeros(450), np.zeros(450), np.zeros(450)],
        [1, 1],
        [1, 1, 1, 1],
        [1, 0, 0, 0],
    )
    assert read_delay_ms(score.numpy()) is None


def test_loss_center_is_the_delay_not_zero():
    score = torch.zeros(81)
    score[55] = 1.0
    assert delay_distribution_loss(score, 15.0) < delay_distribution_loss(score, 0.0)


def test_regions_do_not_share_or_average():
    model = DelayNet()
    fore_ids = {id(item) for item in model.forehead.parameters()}
    cheek_ids = {id(item) for item in model.cheek.parameters()}
    assert fore_ids.isdisjoint(cheek_ids)
    fore = torch.zeros(1, 2, 450, 3)
    cheek_a = torch.zeros(1, 4, 450, 3)
    cheek_b = torch.ones(1, 4, 450, 3)
    left, _right = model.waveforms(fore, cheek_a)
    again, _other = model.waveforms(fore, cheek_b)
    assert torch.allclose(left, again)


def test_delay_loss_reaches_the_convolutions():
    torch.manual_seed(0)
    model = DelayNet()
    cheek = _sine(0.0)
    fore = _sine(0.0)
    fore_rgb = torch.tensor(np.stack([_rgb(fore), _rgb(fore)]), dtype=torch.float32).unsqueeze(0)
    cheek_rgb = torch.tensor(np.stack([_rgb(cheek), _rgb(cheek), _rgb(cheek), _rgb(cheek)]), dtype=torch.float32).unsqueeze(0)
    background = torch.zeros(4, 450)
    valid_f = torch.ones(2)
    valid_c = torch.ones(4)
    valid_b = torch.tensor([1.0, 0.0, 0.0, 0.0])
    fore_w, cheek_w = model.waveforms(fore_rgb, cheek_rgb)
    score = lag_score(fore_w[0], cheek_w[0], background, valid_f, valid_c, valid_b)
    loss = delay_distribution_loss(score, 15.0)
    loss.backward()
    total = sum(float(item.grad.abs().sum()) for item in model.parameters() if item.grad is not None)
    assert total > 0.0, total


def test_training_loss_has_no_consistency_or_hr():
    source = (HERE / "train.py").read_text(encoding="utf-8")
    assert "delay_distribution_loss" in source
    assert "consistency" not in source.lower()
    assert "interval_hr" not in source
    assert "pos_combine" not in source
    assert "chrom" not in source.lower()


def test_validation_clips_are_not_in_training():
    banned = validation_keys()
    overlap = {(spec["dataset"], spec["stem"]) for spec in train_specs()} & banned
    assert overlap == set()
    assert ("PURE", "01-01") in banned
    assert ("UBFC", "1") in banned


def test_heart_rate_does_not_read_delay_or_four_weights():
    import inspect

    import heart

    assert "delay" not in inspect.signature(heart.heart_rate_bpm).parameters
    source = (HERE / "heart.py").read_text(encoding="utf-8").lower()
    assert "pos_combine" not in source
    assert "def _chrom" not in source
    assert "physformer" not in source
    train_source = (HERE / "train.py").read_text(encoding="utf-8")
    assert "heart_rate_bpm" not in train_source
    assert "interval_bpm" not in train_source


def test_sine_is_near_72_bpm_and_a_shift_does_not_become_heart_rate():
    length = 450
    time = np.arange(length) / 30.0
    wave = np.sin(2.0 * np.pi * 1.2 * time)
    cheek = np.zeros((4, length, 3), dtype=np.float64)
    cheek[0, :, 1] = wave
    fore = np.zeros((2, length, 3), dtype=np.float64)
    fore[0, :, 1] = np.sin(2.0 * np.pi * 1.2 * (time - 0.015))
    from heart import heart_rate_bpm

    rate = heart_rate_bpm(fore, cheek, np.array([1.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))
    assert rate is not None and abs(rate - 72.0) < 1.0, rate


def test_missing_heart_rate_is_not_zero():
    from heart import heart_rate_bpm

    rate = heart_rate_bpm(
        np.zeros((2, 450, 3)),
        np.zeros((4, 450, 3)),
        np.zeros(2),
        np.zeros(4),
    )
    assert rate is None


def main():
    test_fifteen_ms_is_read()
    test_background_period_is_vetoed()
    test_loss_center_is_the_delay_not_zero()
    test_regions_do_not_share_or_average()
    test_delay_loss_reaches_the_convolutions()
    test_training_loss_has_no_consistency_or_hr()
    test_validation_clips_are_not_in_training()
    test_heart_rate_does_not_read_delay_or_four_weights()
    test_sine_is_near_72_bpm_and_a_shift_does_not_become_heart_rate()
    test_missing_heart_rate_is_not_zero()
    print("SELF_CHECK_OK")


if __name__ == "__main__":
    main()
