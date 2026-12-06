"""自检：15 ms 能读回，时延分布真的进了融合，没有窗内时延时中心不放在 0。"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data import train_specs, validation_keys  # noqa: E402

sys.path.insert(0, str(HERE))
from network import (  # noqa: E402
    BAND,
    DelayNet,
    background_gain,
    delay_distribution_loss,
    delay_weights,
    fuse_positions,
    lag_score,
    read_delay_ms,
    soft_align,
)
from train import WAVE_WEIGHT, sample_forward  # noqa: E402


def _sine(delay_s, scale=1.0, freq=1.2, n=450, fs=30.0):
    time = np.arange(n) / fs
    return scale * np.sin(2.0 * np.pi * freq * (time - delay_s))


def _rgb(wave):
    wave = np.asarray(wave, dtype=np.float32)
    return np.stack([wave, wave, wave], axis=-1)


def _forward_score(model, fore_waves, cheek_waves, bg_waves, valid_f, valid_c, valid_b):
    fore = torch.tensor(np.stack([_rgb(wave) for wave in fore_waves]), dtype=torch.float32).unsqueeze(0)
    cheek = torch.tensor(np.stack([_rgb(wave) for wave in cheek_waves]), dtype=torch.float32).unsqueeze(0)
    background = torch.tensor(np.stack(bg_waves), dtype=torch.float32)
    valid_f = torch.tensor(valid_f, dtype=torch.float32)
    valid_c = torch.tensor(valid_c, dtype=torch.float32)
    valid_b = torch.tensor(valid_b, dtype=torch.float32)
    fore = fore - fore.mean(dim=2, keepdim=True)
    cheek = cheek - cheek.mean(dim=2, keepdim=True)
    with torch.no_grad():
        _fused, score, _weights = model.fuse(fore, cheek, background, valid_f, valid_c, valid_b)
    return score


def test_fifteen_ms_is_read():
    model = DelayNet().eval()
    cheek = _sine(0.0)
    fore = _sine(0.015)
    score = _forward_score(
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


def test_background_gain_stays_soft():
    freqs = torch.fft.rfftfreq(450, d=1.0 / 30.0)
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    power_s = torch.zeros_like(freqs)
    power_b = torch.zeros_like(freqs)
    power_s[band] = 1.0
    peak = int(torch.argmax(torch.where(band, torch.ones_like(freqs), torch.zeros_like(freqs))))
    power_b[peak] = 100.0
    gain = background_gain(power_b, power_s, freqs)
    inside = gain[band]
    assert torch.all(inside > 0.0)
    assert float(gain[peak]) < 1.0
    assert float(gain[peak]) > 0.0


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


def test_delay_distribution_changes_the_fused_wave():
    length = 450
    time = np.arange(length) / 30.0
    cheek = np.sin(2.0 * np.pi * 1.2 * time)
    fore = np.sin(2.0 * np.pi * 1.2 * (time - 0.015))
    wave = torch.tensor(np.stack([fore, fore]), dtype=torch.float32)
    target = torch.tensor(cheek, dtype=torch.float32)
    peaked = torch.zeros(81)
    peaked[55] = 8.0
    flat = torch.zeros(81)
    aligned = soft_align(wave, delay_weights(peaked))
    missed = soft_align(wave, delay_weights(flat))
    aligned_mse = float(((aligned[0] - target) ** 2).mean())
    missed_mse = float(((missed[0] - target) ** 2).mean())
    assert aligned_mse < missed_mse * 0.5, (aligned_mse, missed_mse)


def test_waveform_loss_reaches_the_delay_weights():
    length = 450
    time = torch.arange(length) / 30.0
    cheek = torch.sin(2.0 * np.pi * 1.2 * time)
    fore = torch.sin(2.0 * np.pi * 1.2 * (time - 0.015))
    score = torch.zeros(81, requires_grad=True)
    weights = delay_weights(score)
    aligned = soft_align(torch.stack([fore, fore]), weights)[0]
    loss = ((aligned - cheek) ** 2).mean()
    loss.backward()
    assert score.grad is not None and float(score.grad.abs().sum()) > 0.0


def test_both_losses_reach_the_convolutions():
    torch.manual_seed(0)
    model = DelayNet()
    cheek = _sine(0.0)
    fore = _sine(0.015)
    sample = {
        "target": 15.0,
        "has_delay": True,
        "fore": np.stack([_rgb(fore), _rgb(fore)]),
        "cheek": np.stack([_rgb(cheek), _rgb(cheek), _rgb(cheek), _rgb(np.zeros(450))]),
        "background": np.zeros((4, 450), dtype=np.float32),
        "valid_fore": np.array([1, 1], dtype=np.float32),
        "valid_cheek": np.array([1, 1, 1, 0], dtype=np.float32),
        "valid_bg": np.array([1, 0, 0, 0], dtype=np.float32),
        "contact": cheek.astype(np.float32),
    }
    total, wave, delay, _fused, score, weights = sample_forward(model, sample, torch.device("cpu"))
    assert delay is not None
    assert weights.shape[0] == 81
    total.backward()
    grads = [float(item.grad.abs().sum()) for item in model.parameters() if item.grad is not None]
    assert sum(grads) > 0.0
    assert float(wave) >= 0.0
    assert score.grad_fn is not None


def test_clip_without_window_delay_has_no_zero_center():
    model = DelayNet()
    cheek = _sine(0.0)
    sample = {
        "target": -999.0,
        "has_delay": False,
        "fore": np.stack([_rgb(cheek), _rgb(cheek)]),
        "cheek": np.stack([_rgb(cheek)] * 4),
        "background": np.zeros((4, 450), dtype=np.float32),
        "valid_fore": np.ones(2, dtype=np.float32),
        "valid_cheek": np.ones(4, dtype=np.float32),
        "valid_bg": np.array([1, 0, 0, 0], dtype=np.float32),
        "contact": cheek.astype(np.float32),
    }
    total, wave, delay, _fused, _score, _weights = sample_forward(model, sample, torch.device("cpu"))
    assert delay is None
    assert torch.allclose(total, wave * WAVE_WEIGHT)


def test_training_source_keeps_both_losses():
    source = (HERE / "train.py").read_text(encoding="utf-8").lower()
    assert "delay_distribution_loss" in source
    assert "waveform_loss" in source
    assert "pos_combine" not in source
    assert "chrom" not in source
    assert "physformer" not in source
    network = (HERE / "network.py").read_text(encoding="utf-8")
    assert "delay_weights" in network
    assert "soft_align" in network
    assert "_veto_keep" not in network


def test_validation_clips_are_not_in_training():
    banned = validation_keys()
    overlap = {(spec["dataset"], spec["stem"]) for spec in train_specs()} & banned
    assert overlap == set()
    assert ("PURE", "01-01") in banned
    assert ("UBFC", "1") in banned


def test_fuse_uses_position_pairs_before_the_mean():
    fore = torch.zeros(2, 450)
    cheek = torch.zeros(4, 450)
    background = torch.zeros(4, 450)
    valid_f = torch.tensor([1.0, 1.0])
    valid_c = torch.tensor([1.0, 1.0, 1.0, 1.0])
    valid_b = torch.tensor([1.0, 0.0, 0.0, 0.0])
    _fused, score, weights = fuse_positions(fore, cheek, background, valid_f, valid_c, valid_b)
    direct = lag_score(fore, cheek, background, valid_f, valid_c, valid_b)
    assert torch.allclose(score, direct)
    assert torch.allclose(weights, delay_weights(direct))
    assert abs(float(weights.sum()) - 1.0) < 1e-4


def main():
    test_fifteen_ms_is_read()
    test_background_gain_stays_soft()
    test_loss_center_is_the_delay_not_zero()
    test_regions_do_not_share_or_average()
    test_delay_distribution_changes_the_fused_wave()
    test_waveform_loss_reaches_the_delay_weights()
    test_both_losses_reach_the_convolutions()
    test_clip_without_window_delay_has_no_zero_center()
    test_training_source_keeps_both_losses()
    test_validation_clips_are_not_in_training()
    test_fuse_uses_position_pairs_before_the_mean()
    print("SELF_CHECK_OK")


if __name__ == "__main__":
    main()
