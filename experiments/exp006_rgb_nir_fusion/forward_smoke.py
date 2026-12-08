"""Random-tensor CUDA forward of the official RGB-NIR fusion model.

The class is ``double_disentangle_cross``, which ``test_double.py`` constructs
with ``video_length=224``. The tensor is a stand-in for a 6-channel STMap.
No dataset is read, nothing is trained, and no heart rate is estimated.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _finite(name: str, tensor) -> None:
    import torch

    if not torch.isfinite(tensor).all():
        raise SystemExit(f"{name} contains non-finite values")
    print(
        f"{name} shape={tuple(tensor.shape)} dtype={tensor.dtype} device={tensor.device}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RGB-NIR fusion random-tensor forward")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--length", type=int, default=224)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    cli = parser.parse_args()

    import torch

    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is false")

    official = Path(__file__).resolve().parent / "official"
    sys.path.insert(0, str(official))
    from utils.model.multi_modal_disentangle import double_disentangle_cross

    torch.manual_seed(cli.seed)
    device = torch.device(cli.device)
    net = double_disentangle_cross(video_length=cli.length).to(device).eval()
    # 6-channel STMap, square spatial size used by the file's own shape comments.
    stmap = torch.randn(cli.batch, 6, cli.length, cli.length, device=device)
    with torch.no_grad():
        hr_list, ecg, feat_hr, feat_noise, recon_rgb, recon_nir, _idx1, _idx2 = net(stmap)

    for index, hr in enumerate(hr_list):
        _finite(f"hr_head_{index}", hr)
    _finite("ecg", ecg)
    _finite("recon_rgb", recon_rgb)
    _finite("recon_nir", recon_nir)
    print(f"feat_hr={len(feat_hr)} feat_noise={len(feat_noise)}")
    print("forward_ok")


if __name__ == "__main__":
    main()
