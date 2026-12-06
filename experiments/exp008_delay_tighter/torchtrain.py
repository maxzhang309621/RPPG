"""在 gs310 的 PyTorch 里训练投影混合，放到显卡上。

损失仍是延迟分布的交叉熵，中心是该片段自己的窗内时延，不是 0。
不用接触式心率，也不用时延换算心率。验证段不进训练。
已有 npz 直接读，不重新抽帧。
"""

import json
import sys
from pathlib import Path

# 脚本目录里有 select.py，会挡住标准库的 select。先让 PyTorch 完成导入。
_SCRIPT_DIR = sys.path.pop(0)
import numpy as np
import torch

sys.path.insert(0, _SCRIPT_DIR)
HERE = Path(_SCRIPT_DIR)
_EXP3 = str(HERE.parent / "exp003_region_arrival")
if _EXP3 not in sys.path:
    sys.path.insert(1, _EXP3)

from network import SOFTMAX_TEMP, parabolic_delay_ms  # noqa: E402
from realtrain import CACHE, KINDS, STEPS, _load_samples  # noqa: E402

LAGS = torch.tensor(np.arange(-40.0, 41.0), dtype=torch.float32)


def _delay_loss(score, target_ms):
    """和 NumPy 版同一条交叉熵。score 是混合后的延迟曲线。"""
    lags = LAGS.to(score.device)
    pred = torch.softmax(score / SOFTMAX_TEMP, dim=0)
    center = -0.5 * ((lags - target_ms) / 4.0) ** 2
    target = torch.softmax(center, dim=0)
    return -(target * torch.log(pred + 1e-12)).sum()


def _stats(curves, logits, targets):
    losses = []
    errors = []
    with torch.no_grad():
        weights = torch.softmax(logits, dim=0)
        mixed = torch.einsum("k,nkc->nc", weights, curves)
        for row, target in zip(mixed, targets):
            losses.append(float(_delay_loss(row, target)))
            peak = parabolic_delay_ms(row.detach().cpu().numpy())
            errors.append(40.0 if peak is None else abs(float(peak) - float(target)))
    return float(np.mean(losses)), float(np.mean(errors))


def train_dataset(samples, steps, seed, device):
    if not samples:
        return np.zeros(len(KINDS), dtype=np.float64), [{"step": 0, "loss": None, "delay_mae_ms": None, "n": 0}]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    curves = torch.tensor(np.stack([item["curves"] for item in samples]), dtype=torch.float32, device=device)
    targets = torch.tensor([item["target"] for item in samples], dtype=torch.float32, device=device)
    logits = torch.nn.Parameter(torch.zeros(len(KINDS), dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam([logits], lr=0.08, betas=(0.9, 0.999))
    history = []
    loss0, mae0 = _stats(curves, logits, targets)
    history.append({"step": 0, "loss": loss0, "delay_mae_ms": mae0, "n": len(samples)})
    print(f"train n={len(samples)} step 0 loss={loss0:.4f} delay_mae_ms={mae0:.3f}", flush=True)
    best_loss = loss0
    best = logits.detach().cpu().numpy().copy()
    count = curves.shape[0]
    for step in range(1, steps + 1):
        choice = torch.randperm(count, generator=generator)[: min(8, count)]
        optimizer.zero_grad()
        weights = torch.softmax(logits, dim=0)
        mixed = torch.einsum("k,bkc->bc", weights, curves[choice])
        loss = torch.stack([_delay_loss(mixed[index], targets[choice][index]) for index in range(mixed.shape[0])]).mean()
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == steps:
            loss_now, mae_now = _stats(curves, logits, targets)
            history.append({"step": step, "loss": loss_now, "delay_mae_ms": mae_now, "n": len(samples)})
            print(f"train n={len(samples)} step {step} loss={loss_now:.4f} delay_mae_ms={mae_now:.3f}", flush=True)
            if loss_now < best_loss:
                best_loss = loss_now
                best = logits.detach().cpu().numpy().copy()
    return best, history


def main():
    if not torch.cuda.is_available():
        raise SystemExit("gs310 里的 PyTorch 看不到 CUDA，没有改用 CPU 继续。")
    device = torch.device("cuda")
    print(f"device {torch.cuda.get_device_name(0)} torch {torch.__version__}", flush=True)
    grouped = _load_samples()
    out_dir = HERE / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    trained = {}
    arrays = {}
    seeds = {"PURE": 1, "UBFC": 2, "MMPD": 3}
    for dataset in ("PURE", "UBFC", "MMPD"):
        samples = grouped[dataset]
        cached = 0 if not (CACHE / dataset).exists() else len(list((CACHE / dataset).glob("*.npz")))
        print(f"dataset {dataset} cached_files {cached} usable {len(samples)}", flush=True)
        logits, history = train_dataset(samples, STEPS, seeds[dataset], device)
        weights = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=0).numpy()
        trained[dataset] = {
            "n_usable": len(samples),
            "cached_files": cached,
            "steps": STEPS,
            "weights": weights.tolist(),
            "kinds": list(KINDS),
            "history": history,
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
        }
        arrays[dataset] = np.asarray(logits, dtype=np.float64)
        joined = ", ".join(f"{kind}={weight:.3f}" for kind, weight in zip(KINDS, weights))
        print(f"{dataset} steps {STEPS} n {len(samples)} {joined}", flush=True)
    np.savez(out_dir / "logits.npz", **arrays)
    summary = {
        "runtime": "pytorch-cuda",
        "python": sys.executable,
        "what_this_is_not": "不把时延拉向 0，也不用时延换算心率。没有 bpm 交叉熵。验证段不在这批样本里。",
        "datasets": trained,
    }
    (out_dir / "torch_train.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TORCH_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
