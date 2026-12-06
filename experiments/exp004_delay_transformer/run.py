"""训练一层时延注意力，先过构造画面自检，再量同一批 15 秒片段。

自检不过就停，不放宽 10–20 ms，也不改成心率。
POS 和亮度仍各报一个时延。网络输出不顶替这两路。
outputs/ 不进版本库。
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
    build_tokens,
    initial_params,
    loss_and_grad,
    reconstruct,
    vetoed_frequencies,
    vote_delay,
)
from rois import region_rgb  # noqa: E402
from selfcheck import _paint  # noqa: E402
from signals import (  # noqa: E402
    _jitter_ms,
    bandpass,
    beat_delays,
    estimate_lag_sec,
    measure_projection,
    peak_times,
    pearson,
    project_regions,
)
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


def _crop(series, fs):
    start = int(round(1.6 * fs))
    end = len(series) - int(round(0.3 * fs))
    if end - start < int(4 * fs):
        return 0, len(series)
    return start, end


def traces_from_rgb(rgb_f, rgb_c, rgb_b, contact, fs):
    luma = project_regions(rgb_f, rgb_c, rgb_b, "luma", fs)
    pos = project_regions(rgb_f, rgb_c, rgb_b, "pos", fs)
    start, end = _crop(luma[0], fs)
    def cut(triple):
        return tuple(np.asarray(item[start:end], dtype=np.float64) for item in triple)
    contact_c = None if contact is None else np.asarray(contact[start:end], dtype=np.float64)
    return cut(luma), cut(pos), contact_c


def tokens_of_traces(luma, pos, fs):
    return [
        build_tokens(luma[0], luma[1], luma[2], fs, 0.0),
        build_tokens(pos[0], pos[1], pos[2], fs, 1.0),
    ]


def synthesize(rng, bg_scale, seconds=10.0, pulse_on_background=False):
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
    if rng.random() < 0.5 and pulse_hz * 2.0 < 2.9:
        harm = pulse_hz * 2.0
        if all(abs(harm - hz) > 0.25 for hz in interferers):
            pulse = pulse + 0.4 * np.sin(2.0 * np.pi * harm * time + phase_p)
            pulse_f = pulse_f + 0.4 * np.sin(2.0 * np.pi * harm * (time - delay) + phase_p)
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


def groups_from_sample(sample):
    luma, pos, _ = traces_from_rgb(sample["rgb_f"], sample["rgb_c"], sample["rgb_b"], sample["contact"], sample["fs"])
    return tokens_of_traces(luma, pos, sample["fs"])


def _clone(params):
    return {key: np.array(value, copy=True) for key, value in params.items()}


def _clip_grads(grads, limit=5.0):
    total = 0.0
    for value in grads.values():
        total += float(np.sum(value * value))
    norm = np.sqrt(total)
    if norm > limit:
        for key in grads:
            grads[key] *= limit / norm
    return grads


def _add_grads(total, extra, scale):
    for key in total:
        total[key] += scale * extra[key]
    return total


def grad_check():
    rng = np.random.default_rng(2)
    sample = synthesize(rng, 0.35, seconds=8.0)
    groups = groups_from_sample(sample)
    params = initial_params()
    loss, grads, _ = loss_and_grad(groups, params, sample["delay_ms"])
    eps = 1e-4
    key, index = "w_skip", 1
    params[key][index] += eps
    loss_up, _, _ = loss_and_grad(groups, params, sample["delay_ms"])
    params[key][index] -= 2.0 * eps
    loss_down, _, _ = loss_and_grad(groups, params, sample["delay_ms"])
    params[key][index] += eps
    numeric = (loss_up - loss_down) / (2.0 * eps)
    analytic = float(grads[key][index])
    denom = max(abs(numeric), abs(analytic), 1e-8)
    rel = abs(numeric - analytic) / denom
    print(f"grad_check numeric={numeric:.6e} analytic={analytic:.6e} rel={rel:.3e} loss={loss:.4f}", flush=True)
    if rel > 0.05:
        raise RuntimeError("时延注意力的梯度对不上，停止训练")
    return rel


def train(steps=30, batch=8):
    rng = np.random.default_rng(0)
    params = initial_params()
    moment = {key: np.zeros_like(value) for key, value in params.items()}
    velocity = {key: np.zeros_like(value) for key, value in params.items()}
    proxy_rng = np.random.default_rng(1)
    proxy = [synthesize(proxy_rng, 2.0, seconds=10.0) for _ in range(4)]
    proxy += [synthesize(proxy_rng, 0.35, seconds=10.0) for _ in range(4)]
    best = _clone(params)
    best_error = proxy_error(params, proxy)
    history = [{"step": 0, "proxy_mae_ms": best_error}]
    print(f"train step 0 proxy_mae_ms={best_error:.3f}", flush=True)
    beta1, beta2, lr = 0.9, 0.999, 0.08
    for step in range(1, steps + 1):
        grads = {key: np.zeros_like(value) for key, value in params.items()}
        losses = []
        for index in range(batch):
            bg_scale = 2.0 if index < batch // 2 else 0.35
            sample = synthesize(rng, bg_scale, seconds=8.0)
            groups = groups_from_sample(sample)
            loss, grad, _ = loss_and_grad(groups, params, sample["delay_ms"])
            if not np.isfinite(loss):
                continue
            losses.append(loss)
            _add_grads(grads, grad, 1.0 / batch)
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


def proxy_error(params, samples):
    """注意力时延和清理后的峰时延都要靠近预先放入的毫秒，不看心率。"""
    errors = []
    for sample in samples:
        groups = groups_from_sample(sample)
        voted = vote_delay(groups, params)
        if voted["delay_ms"] is None or sample["delay_ms"] is None:
            errors.append(40.0)
        else:
            errors.append(abs(float(voted["delay_ms"]) - float(sample["delay_ms"])))
        network = network_on_rgb(sample["rgb_f"], sample["rgb_c"], sample["rgb_b"], sample["contact"], sample["fs"], params)
        if network["delay_ms"] is None or sample["delay_ms"] is None:
            errors.append(40.0)
        else:
            errors.append(abs(float(network["delay_ms"]) - float(sample["delay_ms"])))
    return float(np.mean(errors))


def _near(values, hz, tol=0.12):
    return any(abs(float(item) - hz) <= tol for item in values)


def peak_on_cleaned(fore, cheek, contact, fs, frequency):
    fore_b = bandpass(fore, fs, 0.7, 3.0)
    cheek_b = bandpass(cheek, fs, 0.7, 3.0)
    contact_b = bandpass(contact, fs, 0.7, 3.0)
    flipped = False
    if pearson(fore_b, contact_b) < 0.0:
        fore_b = -fore_b
        cheek_b = -cheek_b
        flipped = True
    if pearson(cheek_b, contact_b) < 0.0:
        return {"delay_ms": None, "reason": "polarity_conflict", "polarity_flipped": flipped}
    lag = estimate_lag_sec(fore_b, contact_b, fs, max_lag_sec=0.4)
    times = peak_times(contact_b, fs, 0.45 / max(float(frequency), 0.7))
    delays, match_rate, fore_off, cheek_off = beat_delays(
        fore_b, cheek_b, times, fs, lag, gate_sec=0.08, max_region_sec=CFG["agree_ms"] / 1000.0
    )
    delay_ms = None if not delays else float(np.median(np.asarray(delays)) * 1000.0)
    std_ms = None
    if len(delays) >= 2:
        std_ms = float(np.std(np.asarray(delays), ddof=1) * 1000.0)
    return {
        "delay_ms": delay_ms,
        "delay_std_ms": std_ms,
        "n_beats": len(delays),
        "contact_match_rate": None if match_rate is None else float(match_rate),
        "forehead_contact_jitter_ms": _jitter_ms(fore_off),
        "cheek_contact_jitter_ms": _jitter_ms(cheek_off),
        "lag_ms": float(lag * 1000.0),
        "polarity_flipped": flipped,
        "reason": "ok" if delays else "fiducial_mismatch",
    }


def strongest_hz(token, alpha):
    if token is None or alpha is None:
        return None
    best_hz, best_weight = None, -1.0
    for freq, mask, weight, skin in zip(token["freq"], token["mask"], alpha, token["skin"]):
        if mask <= 0.5:
            continue
        score = float(weight) * float(skin)
        if score > best_weight:
            best_weight = score
            best_hz = float(freq)
    return best_hz


def network_on_rgb(rgb_f, rgb_c, rgb_b, contact, fs, params):
    luma, pos, contact_c = traces_from_rgb(rgb_f, rgb_c, rgb_b, contact, fs)
    groups = tokens_of_traces(luma, pos, fs)
    voted = vote_delay(groups, params)
    luma_token = groups[0]
    luma_alpha = voted["alphas"][0] if voted["alphas"] else None
    veto = vetoed_frequencies(luma_token)
    kept_hz = strongest_hz(luma_token, luma_alpha)
    luma_kept = luma_token is not None and float(np.sum(luma_token["mask"])) >= 1.0
    result = {
        "attention_delay_ms": None if not luma_kept else voted["delay_ms"],
        "delay_ms": None,
        "frequency_hz": kept_hz,
        "vetoed_hz": veto,
        "rejected": bool(voted["rejected"] or not luma_kept),
    }
    if luma_token is None or luma_alpha is None or contact_c is None or kept_hz is None:
        result["reason"] = "background_veto_all" if voted["rejected"] else "no_kept_bin"
        return result
    cleaned_f = reconstruct(luma[0], luma_token, luma_alpha)
    cleaned_c = reconstruct(luma[1], luma_token, luma_alpha)
    peaks = peak_on_cleaned(cleaned_f, cleaned_c, contact_c, fs, kept_hz)
    result.update(peaks)
    return result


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
    if pulse_kept or not _near(leaked["vetoed_hz"], 1.2):
        problems.append(f"背景里的 1.2 Hz 没有被否决: kept={leaked['frequency_hz']} veto_has_1.2={_near(leaked['vetoed_hz'], 1.2)}")

    luma_tr, pos_tr, _ = traces_from_rgb(rgb_f, rgb_c, rgb_b, contact, FS)
    token_groups = tokens_of_traces(luma_tr, pos_tr, FS)

    def _kept(token):
        if token is None:
            return []
        return [round(float(freq), 4) for freq, mask in zip(token["freq"], token["mask"]) if mask > 0.5]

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
    report = {
        "passed": not problems,
        "problems": problems,
        "planted_forehead_minus_cheek_ms": 15.0,
        "network": network,
        "leak": {
            "frequency_hz": leaked["frequency_hz"],
            "attention_delay_ms": leaked["attention_delay_ms"],
            "vetoed_has_1.2": _near(leaked["vetoed_hz"], 1.2),
            "rejected": leaked["rejected"],
        },
        "pos_raw": raw["pos"],
        "luma_raw": raw["luma"],
        "luma_kept_hz": _kept(token_groups[0]),
        "pos_kept_hz": _kept(token_groups[1]),
        "note": "POS 和亮度是原来的复合峰，不参与这次通过与否。网络读数不能顶替它们。",
    }
    return report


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
    from sources import open_mmpd, read_pure, read_ubfc, slice_mmpd, close_mmpd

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


def evaluate_clip(clip, params):
    rgb_f, rgb_c, rgb_b, fraction = region_rgb(clip["frames"], clip["landmarks"])
    fs = float(clip["fs"])
    count = len(clip["bvp"])
    spans = [("full_15s", 0, count), ("window_0_10s", 0, int(round(10 * fs))), ("window_5_15s", int(round(5 * fs)), count)]
    windows = []
    for name, start, end in spans:
        if end - start < int(4 * fs):
            continue
        network = network_on_rgb(rgb_f[start:end], rgb_c[start:end], rgb_b[start:end], clip["bvp"][start:end], fs, params)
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
        "abs_delay_in_2_30": in_range,
        "no_sign_flip": same_sign,
        "meets_pure_bar": bool(clip["dataset"] == "PURE" and in_range and same_sign),
    }


def _keep_awake():
    """跑实验时挡住系统空闲睡眠。不改用户环境变量，进程结束就松开。"""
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
        "experiment": "exp004_delay_transformer",
        "hard_bg_ratio": 0.5,
        "what_this_is_not": "不是窗口心率，也不是把时延拉向 0。POS 和亮度仍单独报告。",
        "train_history": history,
        "proxy_mae_ms": best_error,
        "self_check": report,
        "clips": [],
    }
    if not report["passed"]:
        payload["stopped"] = "自检未通过，没有跑 8 段。"
        (out_dir / "run.json").write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(_jsonable(report), ensure_ascii=False, indent=2), flush=True)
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
        brief = {key: measured.get(key) for key in ("clip_id", "full_delay_ms", "abs_delay_in_2_30", "no_sign_flip", "meets_pure_bar", "error")}
        print(json.dumps(_jsonable(brief), ensure_ascii=False), flush=True)
    pure_hits = [item for item in payload["clips"] if item.get("meets_pure_bar")]
    payload["pure_bar_met"] = bool(pure_hits)
    payload["pure_bar_clips"] = [item.get("clip_id") for item in pure_hits]
    (out_dir / "run.json").write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print("pure_bar", payload["pure_bar_met"], payload["pure_bar_clips"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
