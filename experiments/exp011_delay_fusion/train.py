"""在 gs310 的显卡上训练。损失是窗内时延的交叉熵，加上融合波形对接触脉搏的误差。"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data import TRAIN_CACHE, mmpd_stop_reason, train_specs  # noqa: E402
from network import (  # noqa: E402
    BAND,
    DelayNet,
    delay_distribution_loss,
    delay_ok,
    read_delay_ms,
)
from rate import interval_bpm  # noqa: E402

EPOCHS = 120
BATCH = 4
LR = 1e-3
WAVE_WEIGHT = 5.0


def bandpass_torch(wave, fs=30.0):
    centered = wave - wave.mean()
    spectrum = torch.fft.rfft(centered)
    freqs = torch.fft.rfftfreq(centered.shape[-1], d=1.0 / fs).to(wave.device)
    keep = (freqs >= BAND[0]) & (freqs <= BAND[1])
    return torch.fft.irfft(spectrum * keep.to(spectrum.dtype), n=centered.shape[-1])


def waveform_loss(fused, contact):
    """1 减相关。误差是波形对波形，不是 bpm，也不是时延换算。"""
    left = bandpass_torch(fused)
    right = bandpass_torch(contact)
    left = left - left.mean()
    right = right - right.mean()
    corr = (left * right).sum() / (left.norm() * right.norm()).clamp_min(1e-6)
    return 1.0 - corr


def load_training_samples():
    samples = []
    for dataset in ("PURE", "UBFC"):
        folder = TRAIN_CACHE / dataset
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.npz")):
            packed = np.load(path, allow_pickle=False)
            target = float(packed["target"])
            samples.append(
                {
                    "dataset": dataset,
                    "stem": str(packed["stem"]),
                    "target": target,
                    "has_delay": delay_ok(target),
                    "fore": np.asarray(packed["fore"], dtype=np.float32),
                    "cheek": np.asarray(packed["cheek"], dtype=np.float32),
                    "background": np.asarray(packed["background"], dtype=np.float32).mean(axis=-1),
                    "valid_fore": np.asarray(packed["valid_fore"], dtype=np.float32),
                    "valid_cheek": np.asarray(packed["valid_cheek"], dtype=np.float32),
                    "valid_bg": np.asarray(packed["valid_bg"], dtype=np.float32),
                    "contact": np.asarray(packed["contact"], dtype=np.float32),
                }
            )
    return samples


def _tensors(sample, device):
    def take(name):
        return torch.tensor(sample[name], dtype=torch.float32, device=device)

    fore = take("fore").unsqueeze(0)
    cheek = take("cheek").unsqueeze(0)
    fore = fore - fore.mean(dim=2, keepdim=True)
    cheek = cheek - cheek.mean(dim=2, keepdim=True)
    contact = take("contact")
    return fore, cheek, take("background"), take("valid_fore"), take("valid_cheek"), take("valid_bg"), contact


def sample_forward(model, sample, device):
    fore, cheek, background, valid_f, valid_c, valid_b, contact = _tensors(sample, device)
    fused, score, weights = model.fuse(fore, cheek, background, valid_f, valid_c, valid_b)
    wave = waveform_loss(fused, contact)
    delay = None
    if sample["has_delay"]:
        delay = delay_distribution_loss(score, sample["target"])
    total = wave * WAVE_WEIGHT if delay is None else delay + wave * WAVE_WEIGHT
    return total, wave, delay, fused, score, weights


def evaluate(model, samples, device):
    delay_errors = []
    wave_losses = []
    hr_errors = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for sample in samples:
            _total, wave, _delay, fused, score, _weights = sample_forward(model, sample, device)
            wave_losses.append(float(wave))
            if sample["has_delay"]:
                delay = read_delay_ms(score.detach().cpu().numpy())
                delay_errors.append(40.0 if delay is None else abs(float(delay) - sample["target"]))
            contact_hr = interval_bpm(sample["contact"])
            fused_hr = interval_bpm(fused.detach().cpu().numpy())
            if contact_hr is not None and fused_hr is not None:
                hr_errors.append(abs(fused_hr - contact_hr))
    if was_training:
        model.train()
    delay_mae = None if not delay_errors else float(np.mean(delay_errors))
    hr_mae = None if not hr_errors else float(np.mean(hr_errors))
    return {
        "wave": float(np.mean(wave_losses)),
        "delay_mae_ms": delay_mae,
        "delay_n": len(delay_errors),
        "hr_mae_bpm": hr_mae,
        "hr_n": len(hr_errors),
    }


def train(epochs=EPOCHS):
    if not torch.cuda.is_available():
        raise SystemExit("gs310 里的 PyTorch 看不到 CUDA，没有改用 CPU 训练。")
    device = torch.device("cuda")
    if not TRAIN_CACHE.exists():
        raise SystemExit("没有训练缓存。不要从头抽数据，把已有的 train_cache 接上再训。")
    samples = load_training_samples()
    listed = {}
    for spec in train_specs():
        listed[spec["dataset"]] = listed.get(spec["dataset"], 0) + 1
    labeled = {}
    for sample in samples:
        if sample["has_delay"]:
            labeled[sample["dataset"]] = labeled.get(sample["dataset"], 0) + 1
    banned = {item["stem"] for item in samples}
    print(f"device {torch.cuda.get_device_name(0)} torch {torch.__version__}", flush=True)
    print(f"train listed {listed} labeled {labeled} n {len(samples)}", flush=True)
    if mmpd_stop_reason():
        print(mmpd_stop_reason(), flush=True)
    if not samples:
        raise SystemExit("没有可训练的片段。")
    torch.manual_seed(11)
    model = DelayNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(11)
    history = []
    initial = evaluate(model, samples, device)
    initial["epoch"] = 0
    history.append(initial)
    print(
        f"epoch 0 wave={initial['wave']:.4f} delay_mae_ms={initial['delay_mae_ms']} "
        f"hr_mae_bpm={initial['hr_mae_bpm']} hr_n={initial['hr_n']}",
        flush=True,
    )
    best_hr = initial["hr_mae_bpm"] if initial["hr_mae_bpm"] is not None else 1e9
    best_delay = initial["delay_mae_ms"]
    best_wave = initial["wave"]
    best_epoch = 0
    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(samples), generator=generator).tolist()
        for start in range(0, len(samples), BATCH):
            batch = [samples[index] for index in order[start : start + BATCH]]
            optimizer.zero_grad()
            losses = []
            for sample in batch:
                total, _wave, _delay, _fused, _score, _weights = sample_forward(model, sample, device)
                losses.append(total)
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        current = evaluate(model, samples, device)
        current["epoch"] = epoch
        history.append(current)
        print(
            f"epoch {epoch} wave={current['wave']:.4f} delay_mae_ms={current['delay_mae_ms']} "
            f"hr_mae_bpm={current['hr_mae_bpm']} hr_n={current['hr_n']}",
            flush=True,
        )
        hr_now = current["hr_mae_bpm"]
        covered = current["hr_n"] >= int(0.9 * len(samples))
        if covered and hr_now is not None and hr_now < best_hr:
            best_hr = hr_now
            best_delay = current["delay_mae_ms"]
            best_wave = current["wave"]
            best_epoch = epoch
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best)
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best, out / "delay_net.pt")
    summary = {
        "runtime": "pytorch-cuda",
        "python": sys.executable,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "epochs": epochs,
        "lr": LR,
        "wave_weight": WAVE_WEIGHT,
        "best_epoch": best_epoch,
        "best_wave": best_wave,
        "best_delay_mae_ms": best_delay,
        "best_train_hr_mae_bpm": None if best_hr >= 1e9 else best_hr,
        "listed": listed,
        "labeled": labeled,
        "n": len(samples),
        "history": history,
        "mmpd": mmpd_stop_reason(),
        "banned_check_stems": len(banned),
        "loss": "有窗内时延的段：延迟分布交叉熵，中心是该时延。没有窗内时延的段不算这项，中心不放在 0。所有训练段另加融合波形和接触脉搏的 1 减相关。",
    }
    (out / "train.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TRAIN_DONE", flush=True)
    return summary


if __name__ == "__main__":
    train()
