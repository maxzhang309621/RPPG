"""差分后的时延注意力：先过构造画面自检，再量同一批 15 秒片段。

自检不过就停，不放宽 10–20 ms，也不改成心率。
POS 和亮度仍各报一个时延。网络输出不顶替这两路。
outputs/ 不进版本库。没有在云端训练。
"""

import ctypes
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent / "exp003_region_arrival"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP3))

from network import (  # noqa: E402
    forward,
    initial_params,
    loss_and_grad,
    prepare,
)
from rois import region_rgb  # noqa: E402
from selfcheck import _paint  # noqa: E402
from signals import measure_projection, project_regions  # noqa: E402
from train import load_config  # noqa: E402

FS = 30.0
DELAYS_MS = np.array([-26.0, -20.0, -14.0, -10.0, 10.0, 14.0, 20.0, 26.0])
CFG = load_config(EXP3 / "config.yaml")
FACE_MODEL = r"C:\Users\max\work\models\face_detection_yunet_2023mar.onnx"
CLIP_LIST = [
    {"dataset": "PURE", "path": r"F:\datasets\PURE\01-01.zip", "start": 0, "tier": "indoor_debug"},
    {"dataset": "PURE", "path": r"F:\datasets\PURE\02-01.zip", "start": 0, "tier": "indoor_debug"},
    {"dataset": "UBFC", "path": r"F:\datasets\ubfc_h5\1.h5", "start": 0, "tier": "indoor_debug"},
    {"dataset": "UBFC", "path": r"F:\datasets\ubfc_h5\3.h5", "start": 0, "tier": "indoor_debug"},
    {"dataset": "MMPD", "path": r"F:\datasets\MMPDMamba\data\MMPD\subject1\p1_0.mat", "start": 0, "tier": "mmpd_stationary"},
    {"dataset": "MMPD", "path": r"F:\datasets\MMPDMamba\data\MMPD\subject2\p2_0.mat", "start": 0, "tier": "mmpd_stationary"},
    {"dataset": "MMPD", "path": r"F:\datasets\MMPDMamba\data\MMPD\subject1\p1_3.mat", "start": 0, "tier": "mmpd_walking"},
    {"dataset": "MMPD", "path": r"F:\datasets\MMPDMamba\data\MMPD\subject2\p2_3.mat", "start": 0, "tier": "mmpd_walking"},
]


def synthesize(rng, bg_scale, seconds=16.0, pulse_on_background=False):
    count = int(seconds * FS)
    time = np.arange(count, dtype=np.float64) / FS
    pulse_hz = float(rng.uniform(0.95, 1.55))
    delay_ms = float(rng.choice(DELAYS_MS))
    delay = delay_ms / 1000.0
    interferers = []
    while len(interferers) < 2:
        hz = float(rng.uniform(0.8, 2.85))
        if abs(hz - pulse_hz) < 0.30:
            continue
        if any(abs(hz - other) < 0.25 for other in interferers):
            continue
        interferers.append(hz)
    phase_p = float(rng.uniform(0.0, 2.0 * np.pi))
    pulse = np.sin(2.0 * np.pi * pulse_hz * time + phase_p)
    pulse_f = np.sin(2.0 * np.pi * pulse_hz * (time - delay) + phase_p)
    tones = []
    for hz in interferers:
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        amp = float(rng.uniform(0.7, 1.3))
        tones.append(amp * np.sin(2.0 * np.pi * hz * time + phase))
    pulse_amp = float(rng.uniform(10.0, 16.0))
    dc = np.array([150.0, 96.0, 82.0], dtype=np.float64)

    def paint(pulse_series, tone_gain):
        rgb = np.empty((count, 3), dtype=np.float64)
        rgb[:] = dc
        rgb[:, 0] += 0.25 * pulse_amp * pulse_series + 4.0 * tone_gain * tones[1]
        rgb[:, 1] += pulse_amp * pulse_series + 8.0 * tone_gain * tones[0] + 4.0 * tone_gain * tones[1]
        rgb[:, 2] += 0.2 * pulse_amp * pulse_series + 4.0 * tone_gain * tones[1]
        return rgb

    background_pulse = pulse if pulse_on_background else np.zeros_like(pulse)
    contact = np.sin(2.0 * np.pi * pulse_hz * (time - 0.2) + phase_p)
    return {
        "rgb_f": paint(pulse_f, 1.0),
        "rgb_c": paint(pulse, 1.0),
        "rgb_b": paint(background_pulse, bg_scale),
        "contact": contact,
        "delay_ms": None if pulse_on_background else delay_ms,
        "pulse_hz": pulse_hz,
        "fs": FS,
    }


def bundle_from_rgb(rgb_f, rgb_c, rgb_b, contact, fs):
    luma_f, luma_c, luma_b = project_regions(rgb_f, rgb_c, rgb_b, "luma", fs)
    return prepare(luma_f, luma_c, luma_b, contact, fs, CFG["peak_match_hz"], CFG["agree_ms"])


def bundle_from_sample(sample):
    return bundle_from_rgb(sample["rgb_f"], sample["rgb_c"], sample["rgb_b"], sample["contact"], sample["fs"])


def _clone(params):
    return {key: np.array(value, copy=True) for key, value in params.items()}


def _clip_grads(grads, limit=5.0):
    total = 0.0
    for value in grads.values():
        total += float(np.sum(value * value))
    norm = np.sqrt(total)
    if norm > limit and norm > 0.0:
        for key in grads:
            grads[key] *= limit / norm
    return grads


def grad_check():
    rng = np.random.default_rng(2)
    sample = synthesize(rng, 2.0, seconds=16.0)
    bundle = bundle_from_sample(sample)
    params = initial_params()
    loss, grads, _ = loss_and_grad(bundle, params, sample["delay_ms"])
    if not bundle["stable"]:
        raise RuntimeError(f"梯度检查的样本没有稳定时延: {bundle['reason']} half={bundle['half_delay_ms']}")
    eps = 1e-4
    key, index = "mix", 1
    params[key][index] += eps
    loss_up, _, _ = loss_and_grad(bundle, params, sample["delay_ms"])
    params[key][index] -= 2.0 * eps
    loss_down, _, _ = loss_and_grad(bundle, params, sample["delay_ms"])
    params[key][index] += eps
    numeric = (loss_up - loss_down) / (2.0 * eps)
    analytic = float(grads[key][index])
    denom = max(abs(numeric), abs(analytic), 1e-8)
    rel = abs(numeric - analytic) / denom
    print(f"grad_check numeric={numeric:.6e} analytic={analytic:.6e} rel={rel:.3e} loss={loss:.4f}", flush=True)
    if rel > 0.05:
        raise RuntimeError("时延注意力的梯度对不上，停止训练")
    return rel


def proxy_error(params, samples):
    errors = []
    for sample in samples:
        bundle = bundle_from_sample(sample)
        out = forward(bundle, params)
        for key in ("attention_delay_ms", "delay_ms"):
            if out[key] is None or sample["delay_ms"] is None:
                errors.append(40.0)
            else:
                errors.append(abs(float(out[key]) - float(sample["delay_ms"])))
    return float(np.mean(errors)) if errors else 40.0


def train(steps=30, batch=8):
    rng = np.random.default_rng(0)
    params = initial_params()
    moment = {key: np.zeros_like(value) for key, value in params.items()}
    velocity = {key: np.zeros_like(value) for key, value in params.items()}
    proxy_rng = np.random.default_rng(1)
    proxy = [synthesize(proxy_rng, 2.0 if index < 4 else 0.35, seconds=16.0) for index in range(8)]
    best = _clone(params)
    best_error = proxy_error(params, proxy)
    history = [{"step": 0, "proxy_mae_ms": best_error}]
    print(f"train step 0 proxy_mae_ms={best_error:.3f}", flush=True)
    beta1, beta2, lr = 0.9, 0.999, 0.05
    for step in range(1, steps + 1):
        grads = {key: np.zeros_like(value) for key, value in params.items()}
        losses = []
        for index in range(batch):
            bg_scale = 2.0 if index < batch // 2 else 0.35
            sample = synthesize(rng, bg_scale, seconds=16.0)
            bundle = bundle_from_sample(sample)
            loss, grad, _ = loss_and_grad(bundle, params, sample["delay_ms"])
            if not np.isfinite(loss):
                continue
            losses.append(loss)
            for key in grads:
                grads[key] += grad[key] / batch
        _clip_grads(grads)
        for key in params:
            moment[key] = beta1 * moment[key] + (1.0 - beta1) * grads[key]
            velocity[key] = beta2 * velocity[key] + (1.0 - beta2) * (grads[key] ** 2)
            mhat = moment[key] / (1.0 - beta1 ** step)
            vhat = velocity[key] / (1.0 - beta2 ** step)
            params[key] -= lr * mhat / (np.sqrt(vhat) + 1e-8)
        if step % 5 == 0 or step == steps:
            error = proxy_error(params, proxy)
            mean_loss = float(np.mean(losses)) if losses else None
            history.append({"step": step, "proxy_mae_ms": error, "loss": mean_loss})
            print(f"train step {step} proxy_mae_ms={error:.3f} loss={mean_loss}", flush=True)
            if error < best_error:
                best_error = error
                best = _clone(params)
    return best, history, best_error


def _near(values, hz, tol=0.12):
    return any(abs(float(item) - hz) <= tol for item in values)


def network_on_rgb(rgb_f, rgb_c, rgb_b, contact, fs, params):
    bundle = bundle_from_rgb(rgb_f, rgb_c, rgb_b, contact, fs)
    return forward(bundle, params)


def self_check(params):
    frames, contact = _paint()
    rgb_f, rgb_c, rgb_b, fraction = region_rgb(frames)
    network = network_on_rgb(rgb_f, rgb_c, rgb_b, contact, FS, params)
    problems = []
    attention = network["attention_delay_ms"]
    peaked = network["delay_ms"]
    if attention is None or not (10.0 <= float(attention) <= 20.0):
        problems.append(f"注意力时延 {attention}")
    if peaked is None or not (10.0 <= float(peaked) <= 20.0):
        problems.append(f"峰时延 {peaked}")
    if network.get("contact_match_rate") is None or network["contact_match_rate"] < 0.8:
        problems.append(f"接触式匹配 {network.get('contact_match_rate')}")
    if network.get("frequency_hz") is None or abs(network["frequency_hz"] - 1.2) > 0.12:
        problems.append(f"留下的频率 {network.get('frequency_hz')}")
    if not _near(network["vetoed_hz"], 1.7):
        problems.append(f"没有否决 1.7 Hz: {network['vetoed_hz'][:12]}")
    if not _near(network["vetoed_hz"], 2.3):
        problems.append(f"没有否决 2.3 Hz: {network['vetoed_hz'][:12]}")

    leak_frames, leak_contact = _paint(pulse_on_background=True)
    leak_f, leak_c, leak_b, _ = region_rgb(leak_frames)
    leaked = network_on_rgb(leak_f, leak_c, leak_b, leak_contact, FS, params)
    pulse_kept = leaked["frequency_hz"] is not None and abs(leaked["frequency_hz"] - 1.2) <= 0.12
    if pulse_kept or leaked["attention_delay_ms"] is not None or leaked["delay_ms"] is not None or not _near(leaked["vetoed_hz"], 1.2):
        problems.append(
            f"背景里的 1.2 Hz 没有被否决: kept={leaked['frequency_hz']} "
            f"attention={leaked['attention_delay_ms']} peak={leaked['delay_ms']} "
            f"veto_has_1.2={_near(leaked['vetoed_hz'], 1.2)}"
        )

    raw = {}
    for mode in ("pos", "luma"):
        measured = measure_projection(rgb_f, rgb_c, rgb_b, contact, FS, mode, CFG, fraction)
        raw[mode] = {
            "delay_ms": measured["delay_ms"],
            "accepted": bool(measured["accepted"]),
            "reason": measured["reason"],
            "vetoed_hz": measured["vetoed_hz"],
            "forehead_contact_jitter_ms": measured["forehead_contact_jitter_ms"],
            "cheek_contact_jitter_ms": measured["cheek_contact_jitter_ms"],
            "contact_match_rate": measured["contact_match_rate"],
        }
    return {
        "passed": not problems,
        "problems": problems,
        "planted_forehead_minus_cheek_ms": 15.0,
        "network": network,
        "leak": {
            "frequency_hz": leaked["frequency_hz"],
            "attention_delay_ms": leaked["attention_delay_ms"],
            "delay_ms": leaked["delay_ms"],
            "vetoed_has_1.2": _near(leaked["vetoed_hz"], 1.2),
            "rejected": leaked["rejected"],
        },
        "pos_raw": raw["pos"],
        "luma_raw": raw["luma"],
        "note": "POS 和亮度是原来的复合峰，不参与这次通过与否。网络读数不能顶替它们。心率只从增强波形的峰间隔来，不作为通过条件。",
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _sign(value):
    if value is None:
        return None
    if abs(float(value)) < 2.0:
        return 0
    return 1 if float(value) > 0.0 else -1


def load_clip_record(spec):
    from sources import close_mmpd, open_mmpd, read_pure, read_ubfc, slice_mmpd

    path = Path(spec["path"])
    if not path.exists():
        raise FileNotFoundError(str(path))
    frames_n = int(round(15.0 * FS))
    if spec["dataset"] == "PURE":
        return read_pure(path, spec["start"], frames_n, FACE_MODEL, spec["tier"])
    if spec["dataset"] == "UBFC":
        return read_ubfc(path, spec["start"], frames_n, FACE_MODEL, spec["tier"])
    bundle = open_mmpd(path)
    labels = bundle["labels"]
    if labels["light"] != "LED-low":
        close_mmpd(bundle)
        raise RuntimeError(f"{path.name} 光照是 {labels['light']}，不是 LED-low")
    if spec["tier"] == "mmpd_stationary" and labels["motion"] != "Stationary":
        close_mmpd(bundle)
        raise RuntimeError(f"{path.name} 动作是 {labels['motion']}")
    if spec["tier"] == "mmpd_walking" and labels["motion"] != "Walking":
        close_mmpd(bundle)
        raise RuntimeError(f"{path.name} 动作是 {labels['motion']}")
    if labels["light"] == "Nature" and labels["motion"] == "Walking":
        close_mmpd(bundle)
        raise RuntimeError("不跑自然光×步行")
    subject = path.stem.split("_")[0][1:]
    clip = slice_mmpd(bundle, spec["start"], frames_n, FACE_MODEL, spec["tier"], subject)
    close_mmpd(bundle)
    return clip


def _public_network(network):
    return {key: value for key, value in network.items() if key != "score"}


def evaluate_clip(clip, params):
    rgb_f, rgb_c, rgb_b, fraction = region_rgb(clip["frames"], clip["landmarks"])
    fs = float(clip["fs"])
    count = len(clip["bvp"])
    spans = [("full_15s", 0, count), ("window_0_10s", 0, int(round(10 * fs))), ("window_5_15s", int(round(5 * fs)), count)]
    windows = []
    for name, start, end in spans:
        if end - start < int(4 * fs):
            continue
        network = _public_network(
            network_on_rgb(rgb_f[start:end], rgb_c[start:end], rgb_b[start:end], clip["bvp"][start:end], fs, params)
        )
        pathways = {}
        for mode in ("pos", "luma"):
            measured = measure_projection(
                rgb_f[start:end], rgb_c[start:end], rgb_b[start:end], clip["bvp"][start:end], fs, mode, CFG, fraction
            )
            pathways[mode] = {
                "delay_ms": measured["delay_ms"],
                "accepted": bool(measured["accepted"]),
                "reason": measured["reason"],
                "frequency_hz": measured["frequency_hz"],
                "vetoed_hz": measured["vetoed_hz"],
                "delay_std_ms": measured["delay_std_ms"],
                "forehead_contact_jitter_ms": measured["forehead_contact_jitter_ms"],
                "cheek_contact_jitter_ms": measured["cheek_contact_jitter_ms"],
                "contact_match_rate": measured["contact_match_rate"],
            }
        windows.append({"name": name, "start": start, "end": end, "network": network, "pathways": pathways})
    full = next(item for item in windows if item["name"] == "full_15s")
    signs = [_sign(item["network"]["delay_ms"]) for item in windows]
    usable = [item for item in signs if item not in (None, 0)]
    same_sign = len(usable) == len(windows) and len(set(usable)) == 1
    delay = full["network"]["delay_ms"]
    in_range = delay is not None and 2.0 <= abs(float(delay)) <= 30.0
    return {
        "clip_id": clip["clip_id"],
        "dataset": clip["dataset"],
        "tier": clip["tier"],
        "path": clip["path"],
        "start_frame": clip["start_frame"],
        "n_frames": clip["n_frames"],
        "fs": fs,
        "light": clip.get("light"),
        "motion": clip.get("motion"),
        "face_detect_rate": clip.get("face_detect_rate"),
        "background_fraction": fraction,
        "rotation_control": "not_collected",
        "windows": windows,
        "full_delay_ms": delay,
        "attention_delay_ms": full["network"]["attention_delay_ms"],
        "enhanced_hr_bpm": full["network"]["enhanced_hr_bpm"],
        "abs_delay_in_2_30": in_range,
        "no_sign_flip": same_sign,
        "meets_pure_bar": bool(clip["dataset"] == "PURE" and in_range and same_sign),
    }


def _keep_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        return


def main():
    _keep_awake()
    print("grad check", flush=True)
    grad_check()
    print("train", flush=True)
    params, history, best_error = train()
    print("self-check", flush=True)
    report = self_check(params)
    out_dir = HERE / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "exp005_delay_attention",
        "hard_bg_ratio": 0.5,
        "what_this_is_not": "不是窗口心率，也不是把时延拉向 0。时延不换算成心率。POS 和亮度仍单独报告。",
        "train_history": history,
        "proxy_mae_ms": best_error,
        "self_check": report,
        "clips": [],
    }
    if not report["passed"]:
        payload["stopped"] = "自检未通过，没有跑 8 段。"
        (out_dir / "run.json").write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(_jsonable({"problems": report["problems"], "network": report["network"]}), ensure_ascii=False, indent=2), flush=True)
        return 2
    print("self-check passed", json.dumps(_jsonable(report["network"]), ensure_ascii=False), flush=True)
    for spec in CLIP_LIST:
        print(f"clip {spec['dataset']} {spec['path']}", flush=True)
        try:
            clip = load_clip_record(spec)
            measured = evaluate_clip(clip, params)
            del clip
        except Exception as exc:  # noqa: BLE001
            measured = {"path": spec["path"], "dataset": spec["dataset"], "error": str(exc)}
        payload["clips"].append(measured)
        (out_dir / "run.json").write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
        brief = {
            key: measured.get(key)
            for key in ("clip_id", "full_delay_ms", "attention_delay_ms", "enhanced_hr_bpm", "abs_delay_in_2_30", "no_sign_flip", "meets_pure_bar", "error")
        }
        print(json.dumps(_jsonable(brief), ensure_ascii=False), flush=True)
    pure_hits = [item for item in payload["clips"] if item.get("meets_pure_bar")]
    payload["pure_bar_met"] = bool(pure_hits)
    payload["pure_bar_clips"] = [item.get("clip_id") for item in pure_hits]
    (out_dir / "run.json").write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print("pure_bar", payload["pure_bar_met"], payload["pure_bar_clips"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
