"""验证段：时延仍是分布的峰，心率是融合波形的峰间隔。缺的写成 null。"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data import VAL_CACHE, mmpd_stop_reason, validation_plan  # noqa: E402
from network import DelayNet, delay_ok  # noqa: E402
from rate import interval_bpm  # noqa: E402


def _load_model(device):
    model = DelayNet().to(device)
    state = torch.load(HERE / "outputs" / "delay_net.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _one(model, packed, device):
    fore = torch.tensor(packed["fore"], dtype=torch.float32, device=device).unsqueeze(0)
    cheek = torch.tensor(packed["cheek"], dtype=torch.float32, device=device).unsqueeze(0)
    fore = fore - fore.mean(dim=2, keepdim=True)
    cheek = cheek - cheek.mean(dim=2, keepdim=True)
    background = torch.tensor(np.asarray(packed["background"]).mean(axis=-1), dtype=torch.float32, device=device)
    valid_f = torch.tensor(packed["valid_fore"], dtype=torch.float32, device=device)
    valid_c = torch.tensor(packed["valid_cheek"], dtype=torch.float32, device=device)
    valid_b = torch.tensor(packed["valid_bg"], dtype=torch.float32, device=device)
    with torch.no_grad():
        fused, score, weights = model.fuse(fore, cheek, background, valid_f, valid_c, valid_b)
    from network import read_delay_ms

    delay = read_delay_ms(score.detach().cpu().numpy())
    rate = interval_bpm(fused.detach().cpu().numpy())
    contact = interval_bpm(np.asarray(packed["contact"], dtype=np.float64))
    target = float(packed["target"])
    label = target if delay_ok(target) else None
    delay_error = None if delay is None or label is None else abs(float(delay) - float(label))
    hr_error = None if rate is None or contact is None else abs(float(rate) - float(contact))
    return {
        "delay_ms": delay,
        "label_ms": label,
        "delay_error_ms": delay_error,
        "hr_bpm": rate,
        "contact_hr_bpm": contact,
        "hr_error_bpm": hr_error,
        "weight_peak": float(weights.max().detach().cpu()),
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
            f"label={row.get('label_ms')} delay_err={row.get('delay_error_ms')} "
            f"hr={row.get('hr_bpm')} contact={row.get('contact_hr_bpm')} hr_err={row.get('hr_error_bpm')}",
            flush=True,
        )
    errors = [row["hr_error_bpm"] for row in rows if row.get("hr_error_bpm") is not None]
    delay_errors = [row["delay_error_ms"] for row in rows if row.get("delay_error_ms") is not None]
    summary = {
        "hr_mae_bpm": None if not errors else float(np.mean(errors)),
        "hr_median_bpm": None if not errors else float(np.median(errors)),
        "hr_n": len(errors),
        "hr_under_1": int(sum(1 for value in errors if value < 1.0)),
        "delay_mae_ms": None if not delay_errors else float(np.mean(delay_errors)),
        "delay_n": len(delay_errors),
        "hr_errors_bpm": errors,
        "delay_errors_ms": delay_errors,
    }
    payload = {"mmpd": mmpd_stop_reason(), "summary": summary, "clips": rows}
    out = HERE / "outputs" / "infer.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"INFER_DONE hr_mae={summary['hr_mae_bpm']} median={summary['hr_median_bpm']} "
        f"n={summary['hr_n']} under_1={summary['hr_under_1']} "
        f"delay_mae={summary['delay_mae_ms']} delay_n={summary['delay_n']}",
        flush=True,
    )
    return rows


if __name__ == "__main__":
    infer()
