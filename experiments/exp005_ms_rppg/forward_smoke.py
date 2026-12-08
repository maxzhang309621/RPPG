"""Random-tensor CUDA forward of the official MsMamba.

Constructor arguments match ``config.py`` defaults used by the PhysDrive and
MR-NIRP inference configs: 160 frames, depth 4, embed dim 96, 128x128 face.
RGB is 3 channels and NIR is 1 channel, layout N,T,C,H,W as in ``MsMamba.forward``.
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
    parser = argparse.ArgumentParser(description="MS-rPPG random-tensor forward")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frames", type=int, default=160)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    cli = parser.parse_args()

    import torch

    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is false")

    official = Path(__file__).resolve().parent / "official"
    sys.path.insert(0, str(official))
    from neural_methods.model.MsMamba import MsMamba

    torch.manual_seed(cli.seed)
    device = torch.device(cli.device)
    model = MsMamba(frames=cli.frames, depth=4, embed_dim=96, drop_path_rate=0.1).to(device).eval()
    rgb = torch.randn(1, cli.frames, 3, cli.size, cli.size, device=device)
    nir = torch.randn(1, cli.frames, 1, cli.size, cli.size, device=device)
    with torch.no_grad():
        wave = model(rgb, nir)
    _finite("bvp", wave)
    print("forward_ok")


if __name__ == "__main__":
    main()
