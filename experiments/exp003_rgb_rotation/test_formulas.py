"""现稿里几条可以在不读数据集的情况下核对的关系。"""

import math
import os
import sys

import torch

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

import hr
from loss import hop_loss, mix_terms
from model import BLOCKS, DOM_CLIP, RGBRotation, background_activity, initial_omega


def test_initial_frequencies():
    omega = initial_omega()
    expected = 0.75 + (3.0 - 0.75) * (torch.arange(16) + 0.5) / 16
    assert torch.allclose(omega, expected)
    assert abs(float(0.995 ** 96) - 0.618) < 0.01


def test_constant_background_is_zero():
    activity = background_activity(torch.ones(2, 160))
    assert torch.allclose(activity, torch.zeros_like(activity))


def test_rotation_is_counterclockwise():
    model = RGBRotation()
    with torch.no_grad():
        model.phi.fill_(20.0)
    state = torch.zeros(1, BLOCKS, 2)
    state[0, :, 0] = 1.0
    omega = torch.full((1, BLOCKS), 7.5)
    turned = model.rotate(state, omega)
    assert torch.allclose(turned[0, :, 0], torch.zeros(BLOCKS), atol=1e-5)
    assert torch.allclose(turned[0, :, 1], torch.ones(BLOCKS), atol=1e-4)


def test_transition_ignores_current_frame():
    torch.manual_seed(0)
    model = RGBRotation()
    frames = torch.randn(1, 8, 3, 64, 64, requires_grad=True)
    luminance = torch.rand(1, 8)
    face = torch.ones(1, 8)
    output = model(frames, luminance, face, store_attention=True)
    output["predicted"][0, 5].sum().backward()
    assert float(frames.grad[0, 5:].abs().sum()) == 0.0
    assert float(frames.grad[0, :5].abs().sum()) > 0.0
    attention = output["attention"].detach()
    for index in range(8):
        assert torch.allclose(attention[0, index, : index + 1].sum(), torch.tensor(1.0), atol=1e-5)
        if index + 1 < 8:
            assert torch.all(attention[0, index, index + 1 :] == 0)


def test_frequency_step_is_clipped():
    model = RGBRotation()
    with torch.no_grad():
        model.eta.fill_(10.0)
    omega = torch.full((1, BLOCKS), 1.0)
    previous = torch.zeros(1, BLOCKS, 2)
    previous[..., 0] = 1.0
    correction = torch.zeros(1, 32)
    correction.view(1, BLOCKS, 2)[..., 1] = 1.0
    updated, raw = model.step_frequency(omega, previous, correction)
    assert float(raw.abs().min()) > DOM_CLIP
    assert torch.allclose(updated - omega, torch.full_like(updated, DOM_CLIP), atol=1e-6)


def test_frequency_clip_and_rgb_only():
    torch.manual_seed(1)
    model = RGBRotation()
    frames = torch.randn(2, 12, 3, 64, 64)
    output = model(frames, torch.rand(2, 12), torch.ones(2, 12), store_attention=True)
    delta = output["omega"][0, 1:] - output["omega"][0, :-1]
    assert float(delta.abs().max()) <= DOM_CLIP + 1e-6
    assert float(output["omega"].min()) >= 0.75 - 1e-6
    assert float(output["omega"].max()) <= 3.0 + 1e-6
    assert model.stem.conv1.in_channels == 3
    names = " ".join(model.state_dict())
    assert "nir" not in names


def test_bounded_correction_stays_finite():
    torch.manual_seed(0)
    model = RGBRotation(correction_limit=1.0)
    with torch.no_grad():
        model.correction.write.weight.mul_(1000.0)
    frames = torch.randn(1, 400, 3, 64, 64)
    output = model(frames, torch.rand(1, 400), torch.ones(1, 400))
    norms = output["correction"].norm(dim=-1)
    assert float(norms.max()) <= 1.0 + 1e-4
    assert torch.isfinite(output["wave"]).all()
    assert torch.isfinite(output["state"]).all()


def test_sine_heart_rate():
    import numpy as np

    time = np.arange(300) / 30.0
    wave = np.sin(2 * np.pi * 1.2 * time)
    assert abs(hr.heart_rate_bpm(wave) - 72.0) < 1.0
    assert np.isnan(hr.heart_rate_bpm(np.zeros(300)))


def test_loss_weights_match_the_draft_example():
    weights = mix_terms([("pulse", 1.0), ("hold", 0.25), ("comp", 0.25), ("attn", 1.0)])
    assert weights == [("pulse", 0.1), ("hold", 0.4), ("comp", 0.4), ("attn", 0.1)]


def test_backward_on_cuda_if_present():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2)
    model = RGBRotation().to(device)
    frames = torch.rand(2, 16, 3, 64, 64, device=device)
    luminance = torch.rand(2, 16, device=device)
    face = torch.ones(2, 16, device=device)
    pulse = torch.sin(torch.linspace(0, 20, 16, device=device)).view(1, 16).expand(2, 16).contiguous()
    output = model(frames, luminance, face, store_attention=True)
    loss, _parts = hop_loss(output, pulse, face)
    loss.backward()
    assert math.isfinite(float(loss))
    assert model.readout.weight.grad is not None
    assert torch.isfinite(model.readout.weight.grad).all()


if __name__ == "__main__":
    test_initial_frequencies()
    test_constant_background_is_zero()
    test_rotation_is_counterclockwise()
    test_transition_ignores_current_frame()
    test_frequency_step_is_clipped()
    test_frequency_clip_and_rgb_only()
    test_loss_weights_match_the_draft_example()
    test_bounded_correction_stays_finite()
    test_sine_heart_rate()
    test_backward_on_cuda_if_present()
    print("formula checks passed")
