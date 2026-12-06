"""在 gs310 的显卡上训练两条因果卷积。损失只有延迟分布交叉熵。"""

import json
import sys
from pathlib import Path

_SCRIPT_DIR = sys.path.pop(0)
import numpy as np
import torch

sys.path.insert(0, _SCRIPT_DIR)

from data import TRAIN_CACHE, mmpd_stop_reason, train_specs  # noqa: E402
from network import DelayNet, delay_distribution_loss, delay_ok, lag_score, read_delay_ms  # noqa: E402

HERE = Path(_SCRIPT_DIR)
EPOCHS = 80
BATCH = 4


def load_training_samples():
    samples = []
    if not TRAIN_CACHE.exists():
        return samples
    for dataset in ("PURE", "UBFC", "MMPD"):
        folder = TRAIN_CACHE / dataset
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.npz")):
            packed = np.load(path, allow_pickle=False)
            if int(packed["usable"]) != 1:
                continue
            target = float(packed["target"])
            if not delay_ok(target):
                continue
            samples.append(
                {
                    "dataset": dataset,
                    "stem": str(packed["stem"]),
                    "target": target,
                    "fore": np.asarray(packed["fore"], dtype=np.float32),
                    "cheek": np.asarray(packed["cheek"], dtype=np.float32),
                    "background": np.asarray(packed["background"], dtype=np.float32).mean(axis=-1),
                    "valid_fore": np.asarray(packed["valid_fore"], dtype=np.float32),
                    "valid_cheek": np.asarray(packed["valid_cheek"], dtype=np.float32),
                    "valid_bg": np.asarray(packed["valid_bg"], dtype=np.float32),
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
    return fore, cheek, take("background"), take("valid_fore"), take("valid_cheek"), take("valid_bg")


def sample_loss(model, sample, device):
    fore, cheek, background, valid_f, valid_c, valid_b = _tensors(sample, device)
    fore_w, cheek_w = model.waveforms(fore, cheek)
    score = lag_score(fore_w[0], cheek_w[0], background, valid_f, valid_c, valid_b)
    return delay_distribution_loss(score, sample["target"]), score


def evaluate(model, samples, device):
    losses = []
    errors = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for sample in samples:
            loss, score = sample_loss(model, sample, device)
            losses.append(float(loss))
            delay = read_delay_ms(score.detach().cpu().numpy())
            errors.append(40.0 if delay is None else abs(float(delay) - sample["target"]))
    if was_training:
        model.train()
    return float(np.mean(losses)), float(np.mean(errors))


def train(epochs=EPOCHS):
    if not torch.cuda.is_available():
        raise SystemExit("gs310 里的 PyTorch 看不到 CUDA，没有改用 CPU 训练。")
    device = torch.device("cuda")
    samples = load_training_samples()
    listed = {}
    for spec in train_specs():
        listed[spec["dataset"]] = listed.get(spec["dataset"], 0) + 1
    by_dataset = {}
    for sample in samples:
        by_dataset[sample["dataset"]] = by_dataset.get(sample["dataset"], 0) + 1
    print(f"device {torch.cuda.get_device_name(0)} torch {torch.__version__}", flush=True)
    print(f"train listed {listed} usable {by_dataset} n {len(samples)}", flush=True)
    if mmpd_stop_reason():
        print(mmpd_stop_reason(), flush=True)
    if not samples:
        raise SystemExit("没有可训练的片段。")
    torch.manual_seed(9)
    model = DelayNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(9)
    history = []
    loss0, mae0 = evaluate(model, samples, device)
    history.append({"epoch": 0, "loss": loss0, "delay_mae_ms": mae0, "n": len(samples)})
    print(f"epoch 0 loss={loss0:.4f} delay_mae_ms={mae0:.3f}", flush=True)
    best_loss = loss0
    best_mae = mae0
    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(samples), generator=generator).tolist()
        for start in range(0, len(samples), BATCH):
            batch = [samples[index] for index in order[start : start + BATCH]]
            optimizer.zero_grad()
            losses = [sample_loss(model, sample, device)[0] for sample in batch]
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        loss_now, mae_now = evaluate(model, samples, device)
        history.append({"epoch": epoch, "loss": loss_now, "delay_mae_ms": mae_now, "n": len(samples)})
        print(f"epoch {epoch} loss={loss_now:.4f} delay_mae_ms={mae_now:.3f}", flush=True)
        if mae_now < best_mae:
            best_loss = loss_now
            best_mae = mae_now
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best)
    out = HERE / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best, out / "delay_net.pt")
    summary = {
        "runtime": "pytorch-cuda",
        "python": sys.executable,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "epochs": epochs,
        "best_loss": best_loss,
        "best_delay_mae_ms": best_mae,
        "listed": listed,
        "usable": by_dataset,
        "history": history,
        "mmpd": mmpd_stop_reason(),
        "loss": "延迟分布交叉熵，中心是该片段窗内时延，不是 0。没有一致性损失，没有 bpm 损失。",
    }
    (out / "train.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TRAIN_DONE", flush=True)
    return summary


if __name__ == "__main__":
    train()
