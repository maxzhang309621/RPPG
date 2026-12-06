"""用留出 8 段以外的 PURE、UBFC、MMPD 片段训练投影混合。

损失是延迟分布的交叉熵，中心是该片段自己的窗内时延，不是 0。
不用接触式心率做损失，也不用时延换算心率。
推理时只用训练得到的混合权重，不再在 8 段上挑选波形。
"""

import gc
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent / "exp003_region_arrival"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(EXP3) not in sys.path:
    sys.path.insert(0, str(EXP3))

from network import (  # noqa: E402
    _delay_ok,
    _softmax,
    delay_distribution_loss,
    fuse,
    hugging_edge,
    interval_hr_bpm,
    parabolic_delay_ms,
    prepare,
)
_select_spec = importlib.util.spec_from_file_location("exp008_wave_select", HERE / "select.py")
_select_mod = importlib.util.module_from_spec(_select_spec)
_select_spec.loader.exec_module(_select_mod)
project_named = _select_mod.project_named

KINDS = ("luma", "green", "pos", "chrom")
HOLDOUT_STEMS = {"01-01", "02-01", "1", "3", "p1_0", "p2_0", "p1_3", "p2_3"}
# 盘上没有 mat 时仍要挡住这些验证段。清单来自光线×动作各 2 段的那一次均匀抽取。
FROZEN_MMPD = (
    ("p1_9", "1", "Incandescent / Rotation"),
    ("p17_9", "17", "Incandescent / Rotation"),
    ("p2_8", "2", "Incandescent / Stationary"),
    ("p18_8", "18", "Incandescent / Stationary"),
    ("p3_12", "3", "Incandescent / Stationary (after exercise)"),
    ("p19_12", "19", "Incandescent / Stationary (after exercise)"),
    ("p4_10", "4", "Incandescent / Talking"),
    ("p20_10", "20", "Incandescent / Talking"),
    ("p5_11", "5", "Incandescent / Walking"),
    ("p21_11", "21", "Incandescent / Walking"),
    ("p6_5", "6", "LED-high / Rotation"),
    ("p22_5", "22", "LED-high / Rotation"),
    ("p7_4", "7", "LED-high / Stationary"),
    ("p23_4", "23", "LED-high / Stationary"),
    ("p8_13", "8", "LED-high / Stationary (after exercise)"),
    ("p24_13", "24", "LED-high / Stationary (after exercise)"),
    ("p9_6", "9", "LED-high / Talking"),
    ("p25_6", "25", "LED-high / Talking"),
    ("p10_7", "10", "LED-high / Walking"),
    ("p26_7", "26", "LED-high / Walking"),
    ("p11_1", "11", "LED-low / Rotation"),
    ("p27_1", "27", "LED-low / Rotation"),
    ("p1_0", "1", "LED-low / Stationary"),
    ("p2_0", "2", "LED-low / Stationary"),
    ("p13_14", "13", "LED-low / Stationary (after exercise)"),
    ("p29_14", "29", "LED-low / Stationary (after exercise)"),
    ("p14_2", "14", "LED-low / Talking"),
    ("p30_2", "30", "LED-low / Talking"),
    ("p1_3", "1", "LED-low / Walking"),
    ("p2_3", "2", "LED-low / Walking"),
    ("p16_17", "16", "Nature / Rotation"),
    ("p32_17", "32", "Nature / Rotation"),
    ("p17_16", "17", "Nature / Stationary"),
    ("p33_16", "33", "Nature / Stationary"),
    ("p18_15", "18", "Nature / Stationary (after exercise)"),
    ("p1_15", "1", "Nature / Stationary (after exercise)"),
    ("p19_18", "19", "Nature / Talking"),
    ("p2_18", "2", "Nature / Talking"),
    ("p20_19", "20", "Nature / Walking"),
    ("p3_19", "3", "Nature / Walking"),
)
PURE_ROOT = Path(r"E:\datasets\PURE")
UBFC_ROOT = Path(r"E:\datasets\ubfc_h5")
MMPD_ROOT = Path(r"F:\datasets\MMPDMamba\data\MMPD")
FACE_MODEL = r"C:\Users\max\work\models\face_detection_yunet_2023mar.onnx"
CACHE = HERE / "outputs" / "train_cache"
LANDMARK_STRIDE = 8
STEPS = 80
BATCH = 8
PER_SCENE = 2
UBFC_SUBJECTS = 8
# 文件名里的会话号就是 PURE 的六种活动，zip 里没有单独的活动字段。
PURE_ACTIVITY = {
    "01": "静坐",
    "02": "说话",
    "03": "慢速平移",
    "04": "快速平移",
    "05": "小幅转动",
    "06": "中幅转动",
}
_PLAN = None


def _linspace_indexes(count, take):
    """从第一项到最后一项均匀取下标，含两端。"""
    if take <= 0 or count <= 0:
        return []
    if take >= count:
        return list(range(count))
    if take == 1:
        return [0]
    return [int(index * (count - 1) / (take - 1) + 0.5) for index in range(take)]


def _spread_indexes(count, take, shift):
    """隔开取下标，shift 让不同场景落到不同受试者。"""
    if take <= 0 or count <= 0:
        return []
    if take >= count:
        return list(range(count))
    chosen = []
    used = set()
    for step in range(take):
        index = int((shift + step * count / take) % count)
        guard = 0
        while index in used and guard < count:
            index = (index + 1) % count
            guard += 1
        used.add(index)
        chosen.append(index)
    return chosen


def _pure_files():
    if not PURE_ROOT.exists():
        return []
    return sorted(path for path in PURE_ROOT.glob("*.zip") if path.name.lower() != "pure.zip")


def _ubfc_files():
    if not UBFC_ROOT.exists():
        return []
    return sorted(
        (path for path in UBFC_ROOT.glob("*.h5") if path.stem.isdigit()),
        key=lambda item: int(item.stem),
    )


def _mmpd_files():
    if not MMPD_ROOT.exists():
        return []
    paths = list(MMPD_ROOT.glob("subject*/p*.mat"))

    def sort_key(path):
        digits = "".join(char for char in path.parent.name if char.isdigit())
        subject = int(digits) if digits else 0
        return subject, path.name

    paths.sort(key=sort_key)
    return paths


def validation_plan():
    """验证段：原来的 8 段，再加上按场景均匀抽出的段。这些段不进训练。"""
    global _PLAN
    if _PLAN is not None:
        return _PLAN
    plan = []
    grouped = {}
    for path in _pure_files():
        session = path.stem.split("-")[-1]
        grouped.setdefault(session, []).append(path)
    for order, session in enumerate(sorted(grouped)):
        paths = grouped[session]
        reserved = [path for path in paths if path.stem in HOLDOUT_STEMS]
        pool = [path for path in paths if path.stem not in HOLDOUT_STEMS]
        extra = max(0, PER_SCENE - len(reserved))
        picked = reserved + [pool[index] for index in _spread_indexes(len(pool), extra, order * 2)]
        activity = PURE_ACTIVITY.get(session, f"会话{session}")
        for path in picked:
            plan.append(
                {
                    "dataset": "PURE",
                    "stem": path.stem,
                    "path": str(path),
                    "subject": path.stem.split("-")[0],
                    "scene": f"会话{session}-{activity}",
                    "activity": activity,
                    "light": "indoor",
                    "motion": activity,
                }
            )
    ubfc = _ubfc_files()
    indexes = set(_linspace_indexes(len(ubfc), min(UBFC_SUBJECTS, len(ubfc))))
    for index, path in enumerate(ubfc):
        if path.stem in HOLDOUT_STEMS:
            indexes.add(index)
    for index in sorted(indexes):
        path = ubfc[index]
        plan.append(
            {
                "dataset": "UBFC",
                "stem": path.stem,
                "path": str(path),
                "subject": path.stem,
                "scene": f"受试者{path.stem}",
                "activity": "游戏任务",
                "light": "indoor",
                "motion": "受试者均匀",
            }
        )
    from sources import _read_mmpd_labels

    scenes = {}
    for path in _mmpd_files():
        labels = _read_mmpd_labels(path)
        scenes.setdefault((labels["light"], labels["motion"]), []).append(path)
    for order, key in enumerate(sorted(scenes)):
        light, motion = key
        paths = scenes[key]
        reserved = [path for path in paths if path.stem in HOLDOUT_STEMS]
        pool = [path for path in paths if path.stem not in HOLDOUT_STEMS]
        extra = max(0, PER_SCENE - len(reserved))
        picked = reserved + [pool[index] for index in _spread_indexes(len(pool), extra, order)]
        for path in picked:
            subject = "".join(char for char in path.parent.name if char.isdigit())
            plan.append(
                {
                    "dataset": "MMPD",
                    "stem": path.stem,
                    "path": str(path),
                    "subject": subject,
                    "scene": f"{light} / {motion}",
                    "activity": motion,
                    "light": light,
                    "motion": motion,
                }
            )
    if not scenes:
        for stem, subject, scene in FROZEN_MMPD:
            light, motion = [part.strip() for part in scene.split("/", 1)]
            plan.append(
                {
                    "dataset": "MMPD",
                    "stem": stem,
                    "path": str(MMPD_ROOT / f"subject{int(subject)}" / f"{stem}.mat"),
                    "subject": subject,
                    "scene": scene,
                    "activity": motion,
                    "light": light,
                    "motion": motion,
                }
            )
    _PLAN = plan
    return plan


def validation_keys():
    return {(item["dataset"], item["stem"]) for item in validation_plan()}


def train_specs():
    """各数据集里除验证段以外的文件。pure.zip 是整包，不是一段会话。"""
    banned = validation_keys()
    specs = []
    for path in _pure_files():
        if ("PURE", path.stem) in banned:
            continue
        specs.append({"dataset": "PURE", "path": path, "stem": path.stem})
    for path in _ubfc_files():
        if ("UBFC", path.stem) in banned:
            continue
        specs.append({"dataset": "UBFC", "path": path, "stem": path.stem})
    for path in _mmpd_files():
        if ("MMPD", path.stem) in banned:
            continue
        specs.append({"dataset": "MMPD", "path": path, "stem": path.stem})
    return specs


_GUIDE = None
_STRIDE = 1


def _shared_guide():
    global _GUIDE
    if _GUIDE is None:
        from sources import _FaceGuide

        _GUIDE = _FaceGuide(FACE_MODEL)
    return _GUIDE


def _detect_frames(frames):
    """同一个检测器反复用，避免每段都新建一份 YuNet。"""
    guide = _shared_guide()
    count = len(frames)
    output = np.empty((count, 68, 2), dtype=np.float64)
    output[:] = np.nan
    hits = 0
    last = None
    for index in range(count):
        found = guide.landmarks(frames[index])
        if found is None:
            if last is not None:
                output[index] = last
            continue
        hits += 1
        last = found
        output[index] = found
    if hits == 0:
        return None, 0.0
    valid = np.isfinite(output[:, 0, 0])
    first = int(np.argmax(valid))
    output[:first] = output[first]
    return output, hits / float(count)


def _install_landmark_stride(stride):
    import sources

    global _STRIDE
    _STRIDE = max(int(stride), 1)
    original = sources.landmarks_for_frames

    def wrapped(frames, model_path):
        count = len(frames)
        indexes = list(range(0, count, _STRIDE))
        landmarks, rate = _detect_frames(frames[indexes])
        if landmarks is None:
            return None, 0.0
        output = np.empty((count, landmarks.shape[1], landmarks.shape[2]), dtype=np.float64)
        for position, index in enumerate(indexes):
            end = indexes[position + 1] if position + 1 < len(indexes) else count
            output[index:end] = landmarks[position]
        return output, float(rate)

    sources.landmarks_for_frames = wrapped
    return original, sources


def _restore_landmarks(original, sources):
    global _STRIDE
    _STRIDE = 1
    sources.landmarks_for_frames = original


def _label_delay(bundle):
    """窗内时延。绝对值小于 2 ms 或贴着 ±40 ms 的不用，避免把损失中心放到 0 或窗边上。"""
    beat = bundle.get("delay_ms")
    corr = bundle.get("corr_delay_ms")
    beat_ok = (
        _delay_ok(beat)
        and int(bundle.get("n_beats") or 0) >= 4
        and (bundle.get("delay_std_ms") is None or float(bundle["delay_std_ms"]) <= 20.0)
    )
    corr_ok = _delay_ok(corr)
    if beat_ok and corr_ok and np.sign(float(beat)) == np.sign(float(corr)) and abs(float(beat) - float(corr)) <= 12.0:
        return float(beat)
    if corr_ok:
        return float(corr)
    if beat_ok:
        return float(beat)
    return None


def _orient_curve(curve):
    values = np.asarray(curve, dtype=np.float64)
    if values.size == 0 or not np.any(np.isfinite(values)):
        return np.zeros(81, dtype=np.float64)
    shifted = values - np.min(values)
    peak = float(np.max(shifted))
    if peak <= 1e-12:
        return np.zeros_like(shifted)
    return shifted / peak


def _uint8_frames(video, count):
    """只留下前 count 帧的副本，马上放开整段视频。mat 里的视频是 float32，整段大约 1.6 GB。"""
    window = np.array(video[:count], copy=True)
    base = getattr(video, "base", None)
    del video
    if hasattr(base, "close"):
        base.close()
    del base
    gc.collect()
    if window.dtype == np.uint8:
        return window
    peak = float(np.nanmax(window)) if window.size else 0.0
    if peak <= 1.5:
        window = window * 255.0
    return np.clip(window, 0, 255).astype(np.uint8)


def _rgb_from_frames(frames, bvp, fs):
    from rois import region_rgb

    if _STRIDE > 1:
        count = len(frames)
        indexes = list(range(0, count, _STRIDE))
        landmarks, rate = _detect_frames(frames[indexes])
        if landmarks is None:
            raise RuntimeError("没有检测到脸")
        full = np.empty((count, landmarks.shape[1], landmarks.shape[2]), dtype=np.float64)
        for position, index in enumerate(indexes):
            end = indexes[position + 1] if position + 1 < len(indexes) else count
            full[index:end] = landmarks[position]
        landmarks = full
    else:
        landmarks, rate = _detect_frames(frames)
        if landmarks is None:
            raise RuntimeError("没有检测到脸")
    rgb_f, rgb_c, rgb_b, _ = region_rgb(frames, landmarks)
    del frames, landmarks
    gc.collect()
    return rgb_f, rgb_c, rgb_b, np.asarray(bvp, dtype=np.float64), float(fs), float(rate)


def _load_mmpd_window(path):
    import scipy.io

    packed = scipy.io.loadmat(str(path), variable_names=["video", "GT_ppg"])
    video = packed.pop("video")
    bvp = np.asarray(packed.pop("GT_ppg"), dtype=np.float64).reshape(-1)
    del packed
    count = int(round(15.0 * 30.0))
    frames = _uint8_frames(video, count)
    return _rgb_from_frames(frames, bvp[:count], 30.0)


def _rgb_from_clip(clip):
    from rois import region_rgb

    rgb_f, rgb_c, rgb_b, _ = region_rgb(clip["frames"], clip["landmarks"])
    rate = clip.get("face_detect_rate")
    frames = clip.pop("frames", None)
    del frames
    gc.collect()
    return (
        rgb_f,
        rgb_c,
        rgb_b,
        np.asarray(clip["bvp"], dtype=np.float64),
        float(clip["fs"]),
        float(0.0 if rate is None else rate),
    )


def _load_rgb(spec):
    from sources import read_pure, read_ubfc

    path = spec["path"]
    frames_n = int(round(15.0 * 30.0))
    if spec["dataset"] == "PURE":
        return _rgb_from_clip(read_pure(path, 0, frames_n, FACE_MODEL, "train"))[:5]
    if spec["dataset"] == "UBFC":
        return _rgb_from_clip(read_ubfc(path, 0, frames_n, FACE_MODEL, "train"))[:5]
    rgb_f, rgb_c, rgb_b, contact, fs, _rate = _load_mmpd_window(path)
    return rgb_f, rgb_c, rgb_b, contact, fs


def load_infer_arrays(item):
    """验证段从第 0 帧取 15 秒，返回区域 RGB。MMPD 不把整段视频留在内存里。"""
    from sources import read_pure, read_ubfc

    path = Path(item["path"])
    if not path.exists():
        raise FileNotFoundError(str(path))
    frames_n = int(round(15.0 * 30.0))
    if item["dataset"] == "PURE":
        return _rgb_from_clip(read_pure(path, 0, frames_n, FACE_MODEL, "validation"))
    if item["dataset"] == "UBFC":
        return _rgb_from_clip(read_ubfc(path, 0, frames_n, FACE_MODEL, "validation"))
    return _load_mmpd_window(path)


def _cache_path(spec):
    return CACHE / spec["dataset"] / f"{spec['stem']}.npz"


def extract_spec(spec):
    """抽出四条投影的延迟曲线和窗内时延。接触式心率不写入，不进损失。"""
    destination = _cache_path(spec)
    if destination.exists():
        return "cached"
    rgb_f, rgb_c, rgb_b, contact, fs = _load_rgb(spec)
    curves = []
    labels = []
    hist = None
    for kind in KINDS:
        fore, cheek, background = project_named(rgb_f, rgb_c, rgb_b, kind, fs)
        bundle = prepare(fore, cheek, background, contact, fs)
        curves.append(_orient_curve(bundle["corr"]))
        labels.append(_label_delay(bundle))
        if kind == "luma":
            hist = np.asarray(bundle["hist"], dtype=np.float64)
    finite = [value for value in labels if value is not None]
    target = None
    if finite:
        target = float(np.median(np.asarray(finite, dtype=np.float64)))
        if not _delay_ok(target):
            target = None
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        destination,
        curves=np.stack(curves, axis=0),
        target=np.float64(-999.0 if target is None else target),
        usable=np.int8(0 if target is None else 1),
        hist=np.zeros(curves[0].shape, dtype=np.float64) if hist is None else hist,
        dataset=spec["dataset"],
        stem=spec["stem"],
    )
    del rgb_f, rgb_c, rgb_b, contact
    gc.collect()
    return "usable" if target is not None else "skipped"


def extract_all(stride=LANDMARK_STRIDE):
    specs = train_specs()
    original, sources = _install_landmark_stride(stride)
    counts = {"cached": 0, "usable": 0, "skipped": 0, "failed": 0}
    try:
        for index, spec in enumerate(specs, start=1):
            try:
                status = extract_spec(spec)
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                print(f"extract fail {spec['dataset']} {spec['stem']}: {exc}", flush=True)
            counts[status] = counts.get(status, 0) + 1
            if index % 10 == 0 or index == len(specs):
                print(
                    f"extract {index}/{len(specs)} usable={counts['usable']} skipped={counts['skipped']} "
                    f"cached={counts['cached']} failed={counts['failed']}",
                    flush=True,
                )
    finally:
        _restore_landmarks(original, sources)
    counts["listed"] = len(specs)
    return counts


def _load_samples():
    grouped = {"PURE": [], "UBFC": [], "MMPD": []}
    if not CACHE.exists():
        return grouped
    for dataset, samples in grouped.items():
        folder = CACHE / dataset
        if not folder.exists():
            continue
        banned = {item["stem"] for item in validation_plan() if item["dataset"] == dataset}
        if dataset == "MMPD":
            banned.update(stem for stem, _subject, _scene in FROZEN_MMPD)
        for path in sorted(folder.glob("*.npz")):
            if path.stem in banned:
                continue
            packed = np.load(path, allow_pickle=True)
            if int(packed["usable"]) != 1:
                continue
            target = float(packed["target"])
            if not _delay_ok(target):
                continue
            samples.append(
                {
                    "curves": np.asarray(packed["curves"], dtype=np.float64),
                    "target": target,
                    "stem": str(packed["stem"]),
                }
            )
    return grouped


def _mixture(curves, logits):
    weights = _softmax(np.asarray(logits, dtype=np.float64))
    mixed = np.zeros(curves.shape[1], dtype=np.float64)
    for index, weight in enumerate(weights):
        mixed = mixed + float(weight) * curves[index]
    return mixed, weights


def _logit_grad(weights, per_weight):
    """softmax 的雅可比。per_weight 是损失对混合权重的导数。"""
    dotted = float(np.dot(weights, per_weight))
    return weights * (per_weight - dotted)


def train_logits(samples, steps=STEPS, batch=BATCH, seed=0):
    """只更新投影混合。损失中心是片段时延，不是 0，也不是心率。"""
    logits = np.zeros(len(KINDS), dtype=np.float64)
    if not samples:
        return logits, [{"step": 0, "loss": None, "delay_mae_ms": None, "n": 0}]
    rng = np.random.default_rng(seed)
    moment = np.zeros_like(logits)
    velocity = np.zeros_like(logits)
    beta1, beta2, lr = 0.9, 0.999, 0.08
    history = []

    def epoch_stats(current):
        losses = []
        errors = []
        for sample in samples:
            mixed, _ = _mixture(sample["curves"], current)
            loss, _ = delay_distribution_loss(mixed, sample["target"])
            peak = parabolic_delay_ms(mixed)
            losses.append(loss)
            errors.append(40.0 if peak is None else abs(float(peak) - sample["target"]))
        return float(np.mean(losses)), float(np.mean(errors))

    loss0, mae0 = epoch_stats(logits)
    history.append({"step": 0, "loss": loss0, "delay_mae_ms": mae0, "n": len(samples)})
    print(f"train n={len(samples)} step 0 loss={loss0:.4f} delay_mae_ms={mae0:.3f}", flush=True)
    best = logits.copy()
    best_loss = loss0
    for step in range(1, steps + 1):
        grad = np.zeros_like(logits)
        losses = []
        chosen = rng.choice(len(samples), size=min(batch, len(samples)), replace=False)
        for index in chosen:
            sample = samples[int(index)]
            mixed, weights = _mixture(sample["curves"], logits)
            loss, grad_score = delay_distribution_loss(mixed, sample["target"])
            if not np.isfinite(loss):
                continue
            losses.append(loss)
            per_weight = np.array(
                [float(np.dot(grad_score, sample["curves"][kind])) for kind in range(len(KINDS))],
                dtype=np.float64,
            )
            grad += _logit_grad(weights, per_weight) / len(chosen)
        moment = beta1 * moment + (1.0 - beta1) * grad
        velocity = beta2 * velocity + (1.0 - beta2) * (grad ** 2)
        mhat = moment / (1.0 - beta1 ** step)
        vhat = velocity / (1.0 - beta2 ** step)
        logits = logits - lr * mhat / (np.sqrt(vhat) + 1e-8)
        if step % 10 == 0 or step == steps:
            loss_now, mae_now = epoch_stats(logits)
            history.append({"step": step, "loss": loss_now, "delay_mae_ms": mae_now, "n": len(samples)})
            print(f"train n={len(samples)} step {step} loss={loss_now:.4f} delay_mae_ms={mae_now:.3f}", flush=True)
            if loss_now < best_loss:
                best_loss = loss_now
                best = logits.copy()
    return best, history


def _present_datasets():
    present = set()
    if PURE_ROOT.exists():
        present.add("PURE")
    if UBFC_ROOT.exists():
        present.add("UBFC")
    if MMPD_ROOT.exists():
        present.add("MMPD")
    return present


def train_all(steps=STEPS):
    present = _present_datasets()
    grouped = _load_samples()
    trained = {}
    for dataset, samples in grouped.items():
        if dataset not in present:
            print(f"dataset {dataset} skipped, root missing, cached usable {len(samples)}", flush=True)
            continue
        print(f"dataset {dataset} usable {len(samples)}", flush=True)
        logits, history = train_logits(samples, steps=steps, seed={"PURE": 1, "UBFC": 2, "MMPD": 3}[dataset])
        trained[dataset] = {
            "logits": logits,
            "weights": _softmax(logits),
            "history": history,
            "n_usable": len(samples),
            "steps": steps,
        }
    return trained


def infer_rgb(rgb_f, rgb_c, rgb_b, contact, fs, logits):
    """一组混合权重，一条融合波形，一个时延。不在候选波形里挑误差最小的。"""
    weights = _softmax(np.asarray(logits, dtype=np.float64))
    curves = []
    waves = []
    luma_bundle = None
    for kind in KINDS:
        fore, cheek, background = project_named(rgb_f, rgb_c, rgb_b, kind, fs)
        bundle = prepare(fore, cheek, background, contact, fs)
        curves.append(_orient_curve(bundle["corr"]))
        if kind == "luma":
            luma_bundle = bundle
        waves.append(None)
        bundle["_kind"] = kind
        waves[-1] = bundle
    curves = np.stack(curves, axis=0)
    mixed, weights = _mixture(curves, logits)
    delay = parabolic_delay_ms(mixed)
    if delay is not None and (hugging_edge(delay) or abs(float(delay)) < 2.0):
        delay = None
    contact_hr = None
    pre_hr = None
    if luma_bundle is not None and luma_bundle["contact"] is not None:
        contact_hr, _ = interval_hr_bpm(luma_bundle["contact"], fs)
        pre_hr, _ = interval_hr_bpm(0.5 * (luma_bundle["raw_f"] + luma_bundle["raw_c"]), fs)
    enhanced = None
    post_hr = None
    post_count = 0
    if delay is not None:
        fused = None
        for weight, bundle in zip(weights, waves):
            piece = fuse(bundle["cleaned_f"], bundle["cleaned_c"], float(delay), fs)
            piece = piece - np.mean(piece)
            scale = float(np.std(piece))
            if scale > 1e-8:
                piece = piece / scale
            fused = float(weight) * piece if fused is None else fused + float(weight) * piece
        enhanced = fused
        post_hr, post_count = interval_hr_bpm(enhanced, fs)
    return {
        "delay_ms": None if delay is None else float(delay),
        "attention_delay_ms": None if delay is None else float(delay),
        "enhanced_hr_bpm": post_hr,
        "enhanced_peak_count": post_count,
        "contact_hr_bpm": contact_hr,
        "pre_fusion_hr_bpm": pre_hr,
        "weights": weights,
        "weight_max": None if luma_bundle is None else luma_bundle["weight_max"],
        "wave": "trained_mixture",
        "reason": "ok" if delay is not None else "no_delay_peak",
    }


def write_remaining():
    """把还没有缓存的训练片段写成清单。验证段不在这份清单里。"""
    lines = []
    for spec in train_specs():
        if _cache_path(spec).exists():
            continue
        lines.append(f"{spec['dataset']}\t{spec['stem']}\t{spec['path']}")
    destination = CACHE.parent / "remaining_train.txt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(len(lines), flush=True)
    return len(lines)


def extract_batch(count):
    """新进程里只抽还没缓存的一小批。一批开头就读失败的记下来，不再卡住后面的。"""
    listing = CACHE.parent / "remaining_train.txt"
    if not listing.exists():
        write_remaining()
    lines = [line for line in listing.read_text(encoding="utf-8").splitlines() if line.strip()]
    pending = []
    for line in lines:
        dataset, stem, file_path = line.split("\t", 2)
        spec = {"dataset": dataset, "stem": stem, "path": Path(file_path)}
        if _cache_path(spec).exists() or _cache_path(spec).with_suffix(".fail").exists():
            continue
        pending.append(spec)
    if not pending:
        print("NONE_LEFT", flush=True)
        return
    batch = pending[: int(count)]
    original, sources = _install_landmark_stride(LANDMARK_STRIDE)
    stopped = False
    try:
        for index, spec in enumerate(batch):
            try:
                status = extract_spec(spec)
                print(status, spec["dataset"], spec["stem"], flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"extract fail {spec['dataset']} {spec['stem']}: {type(exc).__name__}: {exc}", flush=True)
                if "Errno 22" in str(exc):
                    print("STOP_BATCH", flush=True)
                    break
    finally:
        _restore_landmarks(original, sources)
    left = len(pending) - (0 if stopped else len(batch))
    print(f"LEFT {max(left, 0)}", flush=True)


def _main():
    command = sys.argv[1] if len(sys.argv) > 1 else "extract"
    if command == "extract":
        print(extract_all(), flush=True)
        return
    if command == "remaining":
        write_remaining()
        return
    if command == "batch":
        extract_batch(int(sys.argv[2]))
        return
    if command == "train":
        trained = train_all()
        for dataset, item in trained.items():
            weights = ", ".join(f"{kind}={weight:.3f}" for kind, weight in zip(KINDS, item["weights"]))
            print(dataset, "n", item["n_usable"], "steps", item["steps"], weights, flush=True)
        return
    raise SystemExit(f"未知命令 {command}")


if __name__ == "__main__":
    _main()


def count_cache():
    grouped = _load_samples()
    listed = train_specs()
    by_dataset = {}
    for spec in listed:
        by_dataset.setdefault(spec["dataset"], {"listed": 0, "files": 0, "usable": 0})
        by_dataset[spec["dataset"]]["listed"] += 1
    for dataset, samples in grouped.items():
        folder = CACHE / dataset
        files = 0 if not folder.exists() else len(list(folder.glob("*.npz")))
        by_dataset.setdefault(dataset, {"listed": 0, "files": 0, "usable": 0})
        by_dataset[dataset]["files"] = files
        by_dataset[dataset]["usable"] = len(samples)
    return {"listed": len(listed), "by_dataset": by_dataset, "holdout_excluded": sorted(HOLDOUT_STEMS)}
