"""Random-tensor CUDA forward of the official SHINE-PPG model.

The published tree's training wrapper imports ``utils.path``, ``utils.metrics``,
and ``thop``. Those modules are not in https://github.com/Edmond-Yang/SHINE-PPG.
They are registered here as unused stubs so ``Model`` and ``Model.inference``
can be constructed from the vendored files. No dataset is read, nothing is
trained, and no heart rate is estimated.
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path


def _stub_missing_imports() -> None:
    utils = types.ModuleType("utils")
    utils.__path__ = []
    path_mod = types.ModuleType("utils.path")

    class pathManager:  # noqa: N801 - name expected by template.py
        pass

    path_mod.pathManager = pathManager
    metrics = types.ModuleType("utils.metrics")

    def predict_heart_rate(*_args, **_kwargs):
        raise RuntimeError("heart-rate helper is not used by this forward")

    def butter_bandpass(*_args, **_kwargs):
        raise RuntimeError("bandpass helper is not used by this forward")

    metrics.predict_heart_rate = predict_heart_rate
    metrics.butter_bandpass = butter_bandpass
    thop = types.ModuleType("thop")

    def profile(*_args, **_kwargs):
        return 0, 0

    thop.profile = profile
    sys.modules["utils"] = utils
    sys.modules["utils.path"] = path_mod
    sys.modules["utils.metrics"] = metrics
    sys.modules["thop"] = thop


def _finite(name: str, tensor) -> None:
    import torch

    if not torch.isfinite(tensor).all():
        raise SystemExit(f"{name} contains non-finite values")
    print(
        f"{name} shape={tuple(tensor.shape)} dtype={tensor.dtype} device={tensor.device}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SHINE-PPG random-tensor forward")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frames", type=int, default=320)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    cli = parser.parse_args()

    import torch

    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is false")

    _stub_missing_imports()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from shine import Model
    from shine.template import ModelParams

    torch.manual_seed(cli.seed)
    device = torch.device(cli.device)
    params = ModelParams(
        mode="inference",
        load=[],
        length=cli.frames,
        protocol=["smoke"],
        model_name="shine-ppg",
        device=device,
    )
    model = Model(params)
    model.model_illum.eval()
    model.model_specular.eval()
    model.model_reflect.eval()

    rgb = torch.randn(1, 3, cli.frames, cli.size, cli.size, device=device)
    with torch.no_grad():
        illumination = model.model_illum(rgb)
        specular = model.model_specular(rgb)
        signal = model.inference({"rgb_face": rgb})

    _finite("illumination", illumination)
    _finite("specular", specular)
    _finite("rppg_signal", signal)
    print("forward_ok")


if __name__ == "__main__":
    main()
