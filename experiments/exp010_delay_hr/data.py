"""抽出多位置原始 RGB。验证段单独放，不进训练缓存。

MMPD 的 mat 不在 E 盘、F 盘也没挂上时，这里不抽、不训、不推理。
"""

import gc
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent / "exp003_region_arrival"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(EXP3) not in sys.path:
    sys.path.insert(0, str(EXP3))

from labels import reference_delay_ms  # noqa: E402
from positions import clip_positions  # noqa: E402

PURE_ROOT = Path(r"E:\datasets\PURE")
UBFC_ROOT = Path(r"E:\datasets\ubfc_h5")
MMPD_CANDIDATES = (
    Path(r"E:\datasets\MMPDMamba\data\MMPD"),
    Path(r"F:\datasets\MMPDMamba\data\MMPD"),
)
FACE_MODEL = r"C:\Users\max\work\models\face_detection_yunet_2023mar.onnx"
TRAIN_CACHE = HERE / "outputs" / "train_cache"
VAL_CACHE = HERE / "outputs" / "val_cache"
GRID_N = 450
GRID_FS = 30.0
PER_SCENE = 2
UBFC_SUBJECTS = 8
PURE_ACTIVITY = {
    "01": "静坐",
    "02": "说话",
    "03": "慢速平移",
    "04": "快速平移",
    "05": "小幅转动",
    "06": "中幅转动",
}
HOLDOUT_STEMS = {"01-01", "02-01", "1", "3", "p1_0", "p2_0", "p1_3", "p2_3"}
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
_PLAN = None
_GUIDE = None
_STRIDE = 8


def mmpd_root():
    for path in MMPD_CANDIDATES:
        if path.exists():
            return path
    return None


def mmpd_stop_reason():
    if mmpd_root() is not None:
        return None
    return (
        "MMPD 的 mat 不在 E:\\datasets\\MMPDMamba\\data\\MMPD，"
        "F:\\datasets\\MMPDMamba\\data\\MMPD 也打不开。抽帧、训练和按场景推理都停在这里。"
    )


def _linspace_indexes(count, take):
    if take <= 0 or count <= 0:
        return []
    if take >= count:
        return list(range(count))
    if take == 1:
        return [0]
    return [int(index * (count - 1) / (take - 1) + 0.5) for index in range(take)]


def _spread_indexes(count, take, shift):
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
    return sorted((path for path in UBFC_ROOT.glob("*.h5") if path.stem.isdigit()), key=lambda item: int(item.stem))


def _mmpd_files():
    root = mmpd_root()
    if root is None:
        return []
    paths = list(root.glob("subject*/p*.mat"))

    def sort_key(path):
        digits = "".join(char for char in path.parent.name if char.isdigit())
        subject = int(digits) if digits else 0
        return subject, path.name

    paths.sort(key=sort_key)
    return paths


def validation_plan():
    """和上一轮相同的场景划分。这些段只进 val_cache。"""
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
                    "scene": f"会话{session}-{activity}",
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
                "scene": f"受试者{path.stem}",
            }
        )
    root = mmpd_root()
    if root is None:
        for stem, _subject, scene in FROZEN_MMPD:
            plan.append(
                {
                    "dataset": "MMPD",
                    "stem": stem,
                    "path": "",
                    "scene": scene,
                    "stopped": mmpd_stop_reason(),
                }
            )
    else:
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
                plan.append(
                    {
                        "dataset": "MMPD",
                        "stem": path.stem,
                        "path": str(path),
                        "scene": f"{light} / {motion}",
                    }
                )
    _PLAN = plan
    return plan


def validation_keys():
    return {(item["dataset"], item["stem"]) for item in validation_plan()}


def train_specs():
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


def _resample(values, fs):
    values = np.asarray(values, dtype=np.float64)
    src = np.arange(values.shape[0]) / float(fs)
    dst = np.arange(GRID_N) / GRID_FS
    if src.size < 2:
        raise RuntimeError("片段太短")
    return np.interp(dst, src, values)


def _resample_rgb(rgb, fs):
    out = np.zeros((rgb.shape[0], GRID_N, 3), dtype=np.float64)
    for position in range(rgb.shape[0]):
        for channel in range(3):
            out[position, :, channel] = _resample(rgb[position, :, channel], fs)
    return out


def _shared_guide():
    global _GUIDE
    if _GUIDE is None:
        from sources import _FaceGuide

        _GUIDE = _FaceGuide(FACE_MODEL)
    return _GUIDE


def _install_stride():
    import sources

    original = sources.landmarks_for_frames

    def wrapped(frames, model_path):
        count = len(frames)
        indexes = list(range(0, count, _STRIDE))
        guide = _shared_guide()
        found = []
        last = None
        hits = 0
        for index in indexes:
            points = guide.landmarks(frames[index])
            if points is None:
                points = last
            else:
                hits += 1
                last = points
            found.append(points)
        if hits == 0:
            return None, 0.0
        output = np.empty((count, 68, 2), dtype=np.float64)
        for position, index in enumerate(indexes):
            points = found[position]
            if points is None:
                continue
            end = indexes[position + 1] if position + 1 < len(indexes) else count
            output[index:end] = points
        valid = np.isfinite(output[:, 0, 0])
        if not np.any(valid):
            return None, 0.0
        first = int(np.argmax(valid))
        output[:first] = output[first]
        return output, hits / float(len(indexes))

    sources.landmarks_for_frames = wrapped
    return original, sources


def _load_clip(spec):
    from sources import read_pure, read_ubfc

    frames_n = 450
    if spec["dataset"] == "PURE":
        clip = read_pure(spec["path"], 0, frames_n, FACE_MODEL, "train")
    elif spec["dataset"] == "UBFC":
        clip = read_ubfc(spec["path"], 0, frames_n, FACE_MODEL, "train")
    else:
        raise RuntimeError("MMPD 的 mat 不在盘上，不读取")
    if clip.get("landmarks") is None:
        raise RuntimeError("没有检测到脸")
    fore, valid_f, cheek, valid_c, background, valid_b = clip_positions(clip["frames"], clip["landmarks"])
    fs = float(clip["fs"])
    contact = _resample(np.asarray(clip["bvp"], dtype=np.float64), fs)
    packed = {
        "fore": _resample_rgb(fore, fs),
        "cheek": _resample_rgb(cheek, fs),
        "background": _resample_rgb(background, fs),
        "valid_fore": valid_f,
        "valid_cheek": valid_c,
        "valid_bg": valid_b,
        "contact": contact,
    }
    del clip
    gc.collect()
    return packed


def _cache_path(folder, spec):
    return folder / spec["dataset"] / f"{spec['stem']}.npz"


def extract_spec(spec, folder):
    destination = _cache_path(folder, spec)
    if destination.exists():
        return "cached"
    packed = _load_clip(spec)
    target = reference_delay_ms(
        packed["fore"],
        packed["cheek"],
        packed["valid_fore"],
        packed["valid_cheek"],
        packed["contact"],
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        fore=packed["fore"].astype(np.float32),
        cheek=packed["cheek"].astype(np.float32),
        background=packed["background"].astype(np.float32),
        valid_fore=packed["valid_fore"].astype(np.float32),
        valid_cheek=packed["valid_cheek"].astype(np.float32),
        valid_bg=packed["valid_bg"].astype(np.float32),
        contact=packed["contact"].astype(np.float32),
        target=np.float64(-999.0 if target is None else target),
        usable=np.int8(0 if target is None else 1),
        dataset=spec["dataset"],
        stem=spec["stem"],
    )
    return "usable" if target is not None else "skipped"


def extract_split(split):
    if split == "train":
        specs = train_specs()
        folder = TRAIN_CACHE
    elif split == "val":
        specs = [item for item in validation_plan() if item["dataset"] != "MMPD" or not item.get("stopped")]
        folder = VAL_CACHE
    else:
        raise ValueError(split)
    original, sources = _install_stride()
    counts = {"cached": 0, "usable": 0, "skipped": 0, "failed": 0, "listed": len(specs)}
    try:
        for index, spec in enumerate(specs, start=1):
            try:
                status = extract_spec(spec, folder)
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                print(f"extract fail {spec['dataset']} {spec['stem']}: {exc}", flush=True)
            counts[status] = counts.get(status, 0) + 1
            if index % 5 == 0 or index == len(specs):
                print(
                    f"extract {split} {index}/{len(specs)} usable={counts['usable']} "
                    f"skipped={counts['skipped']} cached={counts['cached']} failed={counts['failed']}",
                    flush=True,
                )
    finally:
        sources.landmarks_for_frames = original
    return counts
