"""注意力和峰时延写成同一个不贴边的数，干净片段的峰间隔收到 1 bpm 以下。

自检：构造画面放入 15 ms，读回要在 10–20 ms，并且不贴 ±40 ms。
八段各 15 秒、从第 0 帧起。PURE 和 UBFC 要融合后误差低于 1 bpm。
时延绝对值不小于 2 ms，离 ±40 ms 不到 5 ms 的不算。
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
    gain_at_hz,
    hugging_edge,
    initial_params,
    loss_and_grad,
    prepare,
)
from realtrain import count_cache, extract_all, infer_rgb, load_infer_arrays, train_all, validation_plan  # noqa: E402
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


def synthesize(rng, bg_scale, seconds=16.0):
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

    contact = np.sin(2.0 * np.pi * pulse_hz * (time - 0.2) + phase_p)
    return {
        "rgb_f": paint(pulse_f, 1.0),
        "rgb_c": paint(pulse, 1.0),
        "rgb_b": paint(np.zeros_like(pulse), bg_scale),
        "contact": contact,
        "delay_ms": delay_ms,
        "pulse_hz": pulse_hz,
        "fs": FS,
    }


def bundle_from_rgb(rgb_f, rgb_c, rgb_b, contact, fs):
    luma_f, luma_c, luma_b = project_regions(rgb_f, rgb_c, rgb_b, "luma", fs)
    return prepare(luma_f, luma_c, luma_b, contact, fs)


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


def _in_band(value):
    return value is not None and 10.0 <= float(value) <= 20.0


def _abs_error(left, right):
    if left is None or right is None:
        return None
    return abs(float(left) - float(right))


def network_on_rgb(rgb_f, rgb_c, rgb_b, contact, fs, params):
    bundle = bundle_from_rgb(rgb_f, rgb_c, rgb_b, contact, fs)
    return bundle, forward(bundle, params)


def self_check(params):
    frames, contact = _paint()
    rgb_f, rgb_c, rgb_b, fraction = region_rgb(frames)
    bundle, network = network_on_rgb(rgb_f, rgb_c, rgb_b, contact, FS, params)
    problems = []
    attention = network["attention_delay_ms"]
    peaked = bundle["delay_ms"]
    if not _in_band(attention):
        problems.append(f"注意力时延 {attention}")
    if not _in_band(peaked):
        problems.append(f"峰时延 {peaked}")
    if attention is not None and abs(float(attention)) < 2.0:
        problems.append(f"注意力时延塌向 0: {attention}")
    if peaked is not None and abs(float(peaked)) < 2.0:
        problems.append(f"峰时延塌向 0: {peaked}")
    if network.get("weight_max") is None or network["weight_max"] <= 0.2:
        problems.append(f"整段权重被压没: max={network.get('weight_max')}")
    clean_pulse = gain_at_hz(bundle["freqs"], bundle["gain"], 1.2)
    clean_chroma = gain_at_hz(bundle["freqs"], bundle["gain"], 1.7)
    clean_flicker = gain_at_hz(bundle["freqs"], bundle["gain"], 2.3)
    if clean_pulse is None or clean_chroma is None or clean_flicker is None:
        problems.append("构造画面上没有读到增益")
    elif not (clean_chroma[0] < clean_pulse[0] and clean_flicker[0] < clean_pulse[0]):
        problems.append(f"1.7/2.3 Hz 没有比脉搏更轻: pulse={clean_pulse} chroma={clean_chroma} flicker={clean_flicker}")
    elif clean_chroma[0] <= 0.0 or clean_flicker[0] <= 0.0:
        problems.append(f"带内干扰被打成 0: chroma={clean_chroma} flicker={clean_flicker}")
    if network.get("frequency_hz") is None or abs(network["frequency_hz"] - 1.2) > 0.15:
        problems.append(f"留下的频率 {network.get('frequency_hz')}")
    if network.get("enhanced_peak_count", 0) < 8:
        problems.append(f"增强波形峰太少: {network.get('enhanced_peak_count')}")

    leak_frames, leak_contact = _paint(pulse_on_background=True)
    leak_f, leak_c, leak_b, _ = region_rgb(leak_frames)
    leak_bundle, leaked = network_on_rgb(leak_f, leak_c, leak_b, leak_contact, FS, params)
    leak_pulse = gain_at_hz(leak_bundle["freqs"], leak_bundle["gain"], 1.2)
    if clean_pulse is None or leak_pulse is None:
        problems.append("背景脉搏的增益没有读到")
    elif not (leak_pulse[0] < clean_pulse[0] * 0.8 and leak_pulse[0] > 0.05):
        problems.append(f"1.2 Hz 没有被压轻或被打成 0: clean={clean_pulse} leak={leak_pulse}")
    if leaked.get("weight_max") is None or leaked["weight_max"] <= 0.2:
        problems.append(f"背景带脉搏时整段权重被压没: max={leaked.get('weight_max')}")
    if leaked.get("enhanced_peak_count", 0) < 8 or leaked.get("enhanced_std", 0.0) <= 1e-6:
        problems.append(
            f"背景带 1.2 Hz 时脉搏峰没留下: peaks={leaked.get('enhanced_peak_count')} std={leaked.get('enhanced_std')}"
        )
    leak_hr_error = _abs_error(leaked.get("enhanced_hr_bpm"), leaked.get("contact_hr_bpm"))
    if leak_hr_error is None or leak_hr_error > 8.0:
        problems.append(f"背景带 1.2 Hz 时增强波形间隔对不上接触式: error={leak_hr_error}")
    if not _in_band(leaked.get("attention_delay_ms")) or not _in_band(leak_bundle.get("delay_ms")):
        problems.append(
            f"背景带脉搏时延不在 10–20 ms: attention={leaked.get('attention_delay_ms')} peak={leak_bundle.get('delay_ms')}"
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
        "network": _public_network(network),
        "cleaned_peak_delay_ms": peaked,
        "gain_at_1_2": None if clean_pulse is None else clean_pulse[0],
        "gain_at_1_7": None if clean_chroma is None else clean_chroma[0],
        "gain_at_2_3": None if clean_flicker is None else clean_flicker[0],
        "leak": {
            "gain_at_1_2": None if leak_pulse is None else leak_pulse[0],
            "attention_delay_ms": leaked.get("attention_delay_ms"),
            "delay_ms": leak_bundle.get("delay_ms"),
            "enhanced_hr_bpm": leaked.get("enhanced_hr_bpm"),
            "contact_hr_bpm": leaked.get("contact_hr_bpm"),
            "enhanced_peak_count": leaked.get("enhanced_peak_count"),
            "weight_max": leaked.get("weight_max"),
            "hr_error_bpm": leak_hr_error,
        },
        "pos_raw": raw["pos"],
        "luma_raw": raw["luma"],
        "note": "POS 和亮度仍是原来的复合峰，不参与这次通过与否。背景增益不进参数。",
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
    skip = {"score"}
    return {key: value for key, value in network.items() if key not in skip}


def _clip_errors(network, peak_delay_ms):
    contact = network.get("contact_hr_bpm")
    pre = network.get("pre_fusion_hr_bpm")
    post = network.get("enhanced_hr_bpm")
    pre_error = _abs_error(pre, contact)
    post_error = _abs_error(post, contact)
    delay = network.get("delay_ms")
    attention = network.get("attention_delay_ms")
    if hugging_edge(attention):
        attention = None
    closer = pre_error is not None and post_error is not None and post_error < pre_error
    delay_kept = delay is not None and abs(float(delay)) >= 2.0 and not hugging_edge(delay)
    matched = (
        delay_kept
        and attention is not None
        and abs(float(delay) - float(attention)) <= 0.05
    )
    under = post_error is not None and post_error < 1.0
    return {
        "contact_hr_bpm": contact,
        "pre_fusion_hr_bpm": pre,
        "enhanced_hr_bpm": post,
        "pre_error_bpm": pre_error,
        "post_error_bpm": post_error,
        "delay_ms": delay,
        "delay_source": network.get("delay_source"),
        "attention_delay_ms": attention,
        "cleaned_peak_delay_ms": peak_delay_ms,
        "delay_on_search_edge": bool(hugging_edge(delay)),
        "closer_than_pre_fusion": closer,
        "delay_abs_at_least_2ms": delay_kept,
        "attention_matches_delay": matched,
        "under_1bpm": under,
        "wave": network.get("wave"),
        "passed": bool(matched and under),
    }


def evaluate_clip(clip, params):
    rgb_f, rgb_c, rgb_b, fraction = region_rgb(clip["frames"], clip["landmarks"])
    fs = float(clip["fs"])
    network = evaluate_regions(rgb_f, rgb_c, rgb_b, clip["bvp"], fs, params)
    errors = _clip_errors(network, network.get("delay_ms"))
    pathways = {}
    for mode in ("pos", "luma"):
        measured = measure_projection(rgb_f, rgb_c, rgb_b, clip["bvp"], fs, mode, CFG, fraction)
        pathways[mode] = {
            "delay_ms": measured["delay_ms"],
            "accepted": bool(measured["accepted"]),
            "reason": measured["reason"],
            "frequency_hz": measured["frequency_hz"],
            "vetoed_hz": measured["vetoed_hz"],
        }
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
        "network": _public_network(network),
        "cleaned_peak_delay_ms": network.get("delay_ms"),
        "pathways": pathways,
        **errors,
    }


def _keep_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        return


def main():
    _keep_awake()
    print("grad check", flush=True)
    grad_rel = grad_check()
    params = initial_params()
    print("self-check", flush=True)
    report = self_check(params)
    out_dir = HERE / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not report["passed"]:
        payload = {"stopped": "自检未通过，没有用真人片段训练。", "self_check": report, "grad_rel": grad_rel}
        (out_dir / "run.json").write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(_jsonable({"problems": report["problems"]}), ensure_ascii=False, indent=2), flush=True)
        return 2
    print("self-check passed", flush=True)
    plan = validation_plan()
    print(f"validation clips {len(plan)}", flush=True)
    print("extract real clips", flush=True)
    extract_counts = extract_all()
    print("train real clips", flush=True)
    trained = train_all()
    inventory = count_cache()
    payload = {
        "experiment": "exp008_delay_tighter",
        "hard_gate": "removed",
        "search_edge": "unread_within_5ms",
        "bg_press": 6.0,
        "keep_floor": 0.35,
        "what_this_is_not": "贴边不是读数。不把时延拉向 0，也不用时延换算心率。没有 bpm 交叉熵，没有 CDC。推理不用选波。",
        "grad_rel": grad_rel,
        "synthetic_train_steps": 0,
        "real_train": {
            dataset: {
                "n_usable": item["n_usable"],
                "steps": item["steps"],
                "weights": item["weights"].tolist(),
                "history": item["history"],
            }
            for dataset, item in trained.items()
        },
        "inventory": inventory,
        "extract": extract_counts,
        "params_delay": {key: value.tolist() for key, value in params.items()},
        "self_check": report,
        "validation_plan": plan,
        "clips": [],
    }
    np.savez(out_dir / "logits.npz", **{dataset: item["logits"] for dataset, item in trained.items()})
    if len(sys.argv) > 1 and sys.argv[1] == "train-only":
        (out_dir / "run.json").write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
        print("TRAIN_ONLY_DONE", flush=True)
        return 0
    trace_dir = HERE.parent / "exp007_delay_refine" / "outputs" / "traces"
    for item in plan:
        print(f"infer {item['dataset']} {item['scene']} {item['stem']}", flush=True)
        try:
            stem = item["stem"]
            cached = trace_dir / f"{stem}.npz"
            original = stem in {"01-01", "02-01", "1", "3", "p1_0", "p2_0", "p1_3", "p2_3"}
            if original and cached.exists():
                packed = np.load(cached)
                rgb_f, rgb_c, rgb_b = packed["rgb_f"], packed["rgb_c"], packed["rgb_b"]
                contact = packed["bvp"]
                fs = float(packed["fs"])
                clip_id = f"{item['dataset']}_{stem}_f0"
                face_rate = 1.0
            else:
                rgb_f, rgb_c, rgb_b, contact, fs, face_rate = load_infer_arrays(item)
                clip_id = f"{item['dataset']}_{stem}_f0"
            network = infer_rgb(rgb_f, rgb_c, rgb_b, contact, fs, trained[item["dataset"]]["logits"])
            errors = _clip_errors(network, network.get("delay_ms"))
            measured = {
                "clip_id": clip_id,
                "dataset": item["dataset"],
                "scene": item["scene"],
                "subject": item["subject"],
                "light": item["light"],
                "motion": item["motion"],
                "path": item["path"],
                "start_frame": 0,
                "fs": fs,
                "face_detect_rate": face_rate,
                "rotation_control": "not_collected",
                "weights": network["weights"].tolist(),
                **errors,
            }
        except Exception as exc:  # noqa: BLE001
            measured = {
                "path": item["path"],
                "dataset": item["dataset"],
                "scene": item["scene"],
                "stem": item["stem"],
                "error": f"{type(exc).__name__}: {exc}",
                "passed": False,
            }
        payload["clips"].append(measured)
        (out_dir / "run.json").write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
        brief = {
            key: measured.get(key)
            for key in (
                "clip_id",
                "scene",
                "post_error_bpm",
                "delay_ms",
                "under_1bpm",
                "passed",
                "error",
            )
        }
        print(json.dumps(_jsonable(brief), ensure_ascii=False), flush=True)
    passed = [item.get("clip_id") for item in payload["clips"] if item.get("passed")]
    clean = [item for item in payload["clips"] if item.get("dataset") in ("PURE", "UBFC", "UBFC-rPPG")]
    clean_under = [item.get("clip_id") for item in clean if item.get("under_1bpm") and item.get("attention_matches_delay")]
    by_scene = {}
    for item in payload["clips"]:
        if item.get("dataset") != "MMPD":
            continue
        scene = item.get("scene") or "unknown"
        by_scene.setdefault(scene, []).append(item.get("post_error_bpm"))
    payload["n_passed"] = len(passed)
    payload["passed_clips"] = passed
    payload["clean_under_1bpm"] = clean_under
    payload["clean_all_under_1bpm"] = len(clean) > 0 and len(clean_under) == len(clean)
    payload["mmpd_by_scene"] = by_scene
    (out_dir / "run.json").write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print("under_1bpm", clean_under, "all_clean", payload["clean_all_under_1bpm"], flush=True)
    return 0


def infer_slice(start, count):
    """单独进程推理一小段验证清单，避免连续打开太多 MMPD 视频。"""
    _keep_awake()
    out_dir = HERE / "outputs"
    packed = np.load(out_dir / "logits.npz")
    logits = {key: np.asarray(packed[key], dtype=np.float64) for key in packed.files}
    plan = validation_plan()
    trace_dir = HERE.parent / "exp007_delay_refine" / "outputs" / "traces"
    rows = []
    for item in plan[int(start) : int(start) + int(count)]:
        print(f"infer {item['dataset']} {item['scene']} {item['stem']}", flush=True)
        try:
            stem = item["stem"]
            cached = trace_dir / f"{stem}.npz"
            original = stem in {"01-01", "02-01", "1", "3", "p1_0", "p2_0", "p1_3", "p2_3"}
            if original and cached.exists():
                stored = np.load(cached)
                rgb_f, rgb_c, rgb_b = stored["rgb_f"], stored["rgb_c"], stored["rgb_b"]
                contact = stored["bvp"]
                fs = float(stored["fs"])
                clip_id = f"{item['dataset']}_{stem}_f0"
                face_rate = 1.0
            else:
                rgb_f, rgb_c, rgb_b, contact, fs, face_rate = load_infer_arrays(item)
                clip_id = f"{item['dataset']}_{stem}_f0"
            network = infer_rgb(rgb_f, rgb_c, rgb_b, contact, fs, logits[item["dataset"]])
            errors = _clip_errors(network, network.get("delay_ms"))
            measured = {
                "clip_id": clip_id,
                "dataset": item["dataset"],
                "scene": item["scene"],
                "subject": item["subject"],
                "light": item["light"],
                "motion": item["motion"],
                "path": item["path"],
                "stem": stem,
                "start_frame": 0,
                "fs": fs,
                "face_detect_rate": face_rate,
                "rotation_control": "not_collected",
                "weights": network["weights"].tolist(),
                **errors,
            }
        except Exception as exc:  # noqa: BLE001
            measured = {
                "path": item["path"],
                "dataset": item["dataset"],
                "scene": item["scene"],
                "stem": item["stem"],
                "error": f"{type(exc).__name__}: {exc}",
                "passed": False,
            }
        rows.append(measured)
        brief = {key: measured.get(key) for key in ("stem", "scene", "post_error_bpm", "delay_ms", "under_1bpm", "error")}
        print(json.dumps(_jsonable(brief), ensure_ascii=False), flush=True)
    part_dir = out_dir / "infer_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    (part_dir / f"{int(start):03d}.json").write_text(json.dumps(_jsonable(rows), ensure_ascii=False, indent=2), encoding="utf-8")
    print("INFER_SLICE_DONE", start, flush=True)
    return 0


def merge_results():
    out_dir = HERE / "outputs"
    payload = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    rows = []
    for path in sorted((out_dir / "infer_parts").glob("*.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    payload["clips"] = rows
    passed = [item.get("clip_id") for item in rows if item.get("passed")]
    clean = [item for item in rows if item.get("dataset") in ("PURE", "UBFC", "UBFC-rPPG")]
    clean_under = [item.get("clip_id") for item in clean if item.get("under_1bpm") and item.get("attention_matches_delay")]
    by_scene = {}
    for item in rows:
        if item.get("dataset") != "MMPD":
            continue
        by_scene.setdefault(item.get("scene") or "unknown", []).append(item.get("post_error_bpm"))
    payload["n_passed"] = len(passed)
    payload["passed_clips"] = passed
    payload["clean_under_1bpm"] = clean_under
    payload["clean_all_under_1bpm"] = len(clean) > 0 and len(clean_under) == len(clean)
    payload["mmpd_by_scene"] = by_scene
    (out_dir / "run.json").write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print("under_1bpm", clean_under, "all_clean", payload["clean_all_under_1bpm"], "n", len(rows), flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "infer":
        sys.exit(infer_slice(int(sys.argv[2]), int(sys.argv[3])))
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        sys.exit(merge_results())
    sys.exit(main())
