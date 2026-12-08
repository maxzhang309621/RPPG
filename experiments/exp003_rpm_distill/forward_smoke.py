"""Random-tensor forward of the vendored RPM-Distill modules.

The inference path is the RGB student. The radar teacher and the spectral
policy network are the training-time modules from the same official file.
This script does not read a dataset, does not train, and does not estimate
heart rate.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import torch

from main import PolicyConvNet, forward_student, forward_teacher
from models.model_selector import get_model


def _finite(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise SystemExit(f"{name} contains non-finite values")
    print(
        f"{name} shape={tuple(tensor.shape)} dtype={tensor.dtype} device={tensor.device}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RPM-Distill random-tensor forward")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frames", type=int, default=256)
    parser.add_argument("--height", type=int, default=72)
    parser.add_argument("--width", type=int, default=72)
    parser.add_argument("--seed", type=int, default=0)
    cli = parser.parse_args()

    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is false")
    device = torch.device(cli.device)
    torch.manual_seed(cli.seed)

    build = SimpleNamespace(frame_length=cli.frames, channels=3)
    student = get_model("FactorizePhys", "rgb", build, device).eval()
    build.channels = 10
    teacher = get_model("RF_conv_decoder", "rf", build, device).eval()
    policy = PolicyConvNet(
        in_ch=3,
        base_ch=32,
        depth=3,
        k=3,
        dropout=0.1,
        md_rank=8,
        md_hidden=32,
    ).to(device).eval()

    rgb = torch.randn(1, 3, cli.frames, cli.height, cli.width, device=device)
    rf = torch.randn(1, 10, cli.frames, device=device)
    relation = torch.randn(1, 3, 64, device=device)
    teacher_args = SimpleNamespace(target_domain="equipleth")

    with torch.no_grad():
        bvp = forward_student(student, rgb)
        teacher_wave = forward_teacher(teacher, rf, teacher_args)
        gate, alpha = policy(relation)

    _finite("student_bvp", bvp)
    _finite("teacher_wave", teacher_wave)
    _finite("policy_gate", gate)
    _finite("policy_alpha", alpha)
    print("forward_ok")


if __name__ == "__main__":
    main()
