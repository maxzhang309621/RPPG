"""用训练好的网络读验证段。误差是读出的时延和窗内时延标签的差，单位毫秒。"""

import json
import sys
from pathlib import Path

_SCRIPT_DIR = sys.path.pop(0)
import numpy as np
import torch

sys.path.insert(0, _SCRIPT_DIR)
EXP3 = str(Path(_SCRIPT_DIR).parent / "exp003_region_arrival")
if EXP3 not in sys.path:
    sys.path.insert(1, EXP3)

from data import VAL_CACHE, mmpd_stop_reason, validation_plan  # noqa: E402
from network import DelayNet, delay_ok, lag_score, read_delay_ms  # noqa: E402
from signals import bandpass, peak_times  # noqa: E402


def _interval_hr(series):
    banded = bandpass(np.asarray(series, dtype=np.float64), 30.0, 0.7, 3.0)
    if float(np.max(banded)) < -float(np.min(banded)):
        banded = -banded
    times = peak_times(banded, 30.0, 0.33)
    if len(times) < 2:
        return None
    intervals = np.diff(np.asarray(times, dtype=np.float64))
    intervals = intervals[np.isfinite(intervals) & (intervals > 1e-6)]
    if intervals.size == 0:
        return None
    return float(60.0 / np.median(intervals))


def _load_model(device):
    model = DelayNet().to(device)
    state = torch.load(Path(_SCRIPT_DIR) / "outputs" / "delay_net.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _one(model, packed, device):
    fore = torch.tensor(packed["fore"], dtype=torch.float32, device=device).unsqueeze(0)
    cheek = torch.tensor(packed["cheek"], dtype=torch.float32, device=device).unsqueeze(0)
    fore = fore - fore.mean(dim=2, keepdim=True)
    cheek = cheek - cheek.mean(dim=2, keepdim=True)
    background = torch.tensor(packed["background"].mean(axis=-1), dtype=torch.float32, device=device)
    valid_f = torch.tensor(packed["valid_fore"], dtype=torch.float32, device=device)
    valid_c = torch.tensor(packed["valid_cheek"], dtype=torch.float32, device=device)
    valid_b = torch.tensor(packed["valid_bg"], dtype=torch.float32, device=device)
    with torch.no_grad():
        fore_w, cheek_w = model.waveforms(fore, cheek)
        score = lag_score(fore_w[0], cheek_w[0], background, valid_f, valid_c, valid_b)
    delay = read_delay_ms(score.detach().cpu().numpy())
    cheek_np = cheek_w[0].detach().cpu().numpy()
    rates = []
    for index, flag in enumerate(np.asarray(packed["valid_cheek"])):
        if float(flag) < 0.5:
            continue
        rate = _interval_hr(cheek_np[index])
        if rate is not None:
            rates.append(rate)
    contact_hr = _interval_hr(np.asarray(packed["contact"], dtype=np.float64))
    cheek_hr = None if not rates else float(np.median(rates))
    hr_error = None
    if cheek_hr is not None and contact_hr is not None:
        hr_error = abs(cheek_hr - contact_hr)
    target = float(packed["target"])
    label = target if delay_ok(target) else None
    error = None if delay is None or label is None else abs(delay - label)
    return {
        "delay_ms": delay,
        "label_ms": label,
        "delay_error_ms": error,
        "cheek_hr_bpm": cheek_hr,
        "contact_hr_bpm": contact_hr,
        "hr_error_bpm": hr_error,
    }


def infer():
    if not torch.cuda.is_available():
        raise SystemExit("gs310 里的 PyTorch 看不到 CUDA。")
    device = torch.device("cuda")
    model = _load_model(device)
    rows = []
    for item in validation_plan():
        row = {"dataset": item["dataset"], "stem": item["stem"], "scene": item["scene"]}
        if item.get("stopped"):
            row["error"] = item["stopped"]
            rows.append(row)
            print(f"{item['dataset']} {item['stem']} stopped", flush=True)
            continue
        path = VAL_CACHE / item["dataset"] / f"{item['stem']}.npz"
        if not path.exists():
            row["error"] = "没有抽出这段验证画面"
            rows.append(row)
            print(f"{item['dataset']} {item['stem']} missing", flush=True)
            continue
        packed = np.load(path, allow_pickle=False)
        try:
            row.update(_one(model, packed, device))
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        print(
            f"{item['dataset']} {item['stem']} delay={row.get('delay_ms')} "
            f"label={row.get('label_ms')} err={row.get('delay_error_ms')}",
            flush=True,
        )
    out = Path(_SCRIPT_DIR) / "outputs" / "infer.json"
    out.write_text(json.dumps({"mmpd": mmpd_stop_reason(), "clips": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("INFER_DONE", flush=True)
    return rows


if __name__ == "__main__":
    infer()
