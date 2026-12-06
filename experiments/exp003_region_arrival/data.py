"""寻找已有的面部视频和接触式脉搏。几何缓存和一维模型输出不算可用。"""

import os
from pathlib import Path

import numpy as np

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "outputs"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
H5_EXT = {".h5", ".hdf5"}


def repo_root():
    return Path(__file__).resolve().parents[2]


def default_roots():
    roots = [repo_root()]
    extra = os.environ.get("RPPG_DATA")
    if extra:
        roots.append(Path(extra))
    return roots


def _subject_from_stem(stem):
    if stem.startswith("subject"):
        digits = []
        for char in stem[len("subject") :]:
            if char.isdigit():
                digits.append(char)
            else:
                break
        if digits:
            return "subject" + "".join(digits)
    if len(stem) >= 2 and stem[:2].isdigit():
        return stem[:2]
    return stem


def _rotation_from_name(stem):
    lowered = stem.lower()
    if lowered.endswith("_rot90") or lowered.endswith("-rot90"):
        return 90
    if lowered.endswith("_rot0") or lowered.endswith("-rot0"):
        return 0
    return None


def _pair_key(stem, rotation):
    for suffix in ("_rot90", "-rot90", "_rot0", "-rot0"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem if rotation is None else stem


def inspect_npz(path):
    with np.load(path) as packed:
        keys = list(packed.files)
        shapes = {key: list(packed[key].shape) for key in keys}
    has_frames = "frames" in keys or "imgs" in keys
    has_bvp = "bvp" in keys or "pulse" in keys or "label" in keys
    if has_frames and has_bvp:
        kind = "usable_arrays"
    elif set(keys) <= {"landmarks", "transforms", "valid"}:
        kind = "geometry_only"
    else:
        kind = "unused_arrays"
    return {"path": str(path), "kind": kind, "keys": keys, "shapes": shapes}


def _walk_files(roots):
    seen = set()
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        if root.is_file():
            yield root
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
            for name in filenames:
                path = Path(dirpath) / name
                resolved = str(path.resolve()) if path.exists() else str(path)
                if resolved in seen:
                    continue
                seen.add(resolved)
                yield path


def inventory(extra_roots=None):
    roots = default_roots()
    if extra_roots:
        roots.extend(Path(item) for item in extra_roots)
    records = []
    for path in _walk_files(roots):
        suffix = path.suffix.lower()
        if suffix == ".npz":
            try:
                records.append(inspect_npz(path))
            except Exception as exc:
                records.append({"path": str(path), "kind": "unreadable", "error": str(exc)})
        elif suffix in H5_EXT:
            records.append(_inspect_h5(path))
        elif suffix in VIDEO_EXT:
            records.append({"path": str(path), "kind": "video_file", "note": "需要单独的接触式通道才可用"})
        elif suffix == ".pickle":
            records.append(
                {
                    "path": str(path),
                    "kind": "model_output_pickle",
                    "note": "一维预测或标签，没有面部区域画面",
                }
            )
        elif suffix == ".png" and "pure" in path.name.lower():
            records.append({"path": str(path), "kind": "single_image"})
    return records


def _inspect_h5(path):
    try:
        import h5py
    except ImportError:
        return {"path": str(path), "kind": "h5_unreadable", "error": "未安装 h5py"}
    with h5py.File(path, "r") as handle:
        keys = list(handle.keys())
        has_frames = "imgs" in handle or "frames" in handle
        has_bvp = "bvp" in handle or "pulse" in handle
    kind = "usable_h5" if has_frames and has_bvp else "h5_other"
    return {"path": str(path), "kind": kind, "keys": keys}


def usable_records(records):
    return [item for item in records if item["kind"] in {"usable_arrays", "usable_h5"}]


def load_clip(record):
    path = Path(record["path"])
    if record["kind"] == "usable_arrays":
        with np.load(path) as packed:
            frames = packed["frames"] if "frames" in packed.files else packed["imgs"]
            if "bvp" in packed.files:
                bvp = packed["bvp"]
            elif "pulse" in packed.files:
                bvp = packed["pulse"]
            else:
                bvp = packed["label"]
            fs = float(packed["fs"]) if "fs" in packed.files else 30.0
            landmarks = packed["landmarks"] if "landmarks" in packed.files else None
            rotation = int(packed["rotation_deg"]) if "rotation_deg" in packed.files else None
        frames = np.asarray(frames)
        bvp = np.asarray(bvp, dtype=np.float64).reshape(-1)
    else:
        import h5py

        with h5py.File(path, "r") as handle:
            frames = handle["imgs"][:] if "imgs" in handle else handle["frames"][:]
            bvp = handle["bvp"][:] if "bvp" in handle else handle["pulse"][:]
            fs = float(handle.attrs["fs"]) if "fs" in handle.attrs else 30.0
            landmarks = handle["landmarks"][:] if "landmarks" in handle else None
            rotation = int(handle.attrs["rotation_deg"]) if "rotation_deg" in handle.attrs else None
        bvp = np.asarray(bvp, dtype=np.float64).reshape(-1)
    stem = path.stem
    if rotation is None:
        rotation = _rotation_from_name(stem)
    usable = min(len(frames), len(bvp))
    return {
        "clip_id": stem,
        "subject": _subject_from_stem(stem),
        "path": str(path),
        "frames": frames[:usable],
        "bvp": bvp[:usable],
        "fs": fs,
        "landmarks": None if landmarks is None else landmarks[:usable],
        "rotation_deg": rotation,
        "pair_key": _pair_key(stem, rotation),
    }


def split_clips(clips, seed):
    """按受试者留出约两成。只有一个受试者时，调用方改用时间切分。"""
    subjects = sorted({clip["subject"] for clip in clips})
    if len(subjects) < 2:
        return clips, []
    rng = np.random.default_rng(seed)
    n_test = max(1, int(round(0.2 * len(subjects))))
    test_subjects = set(rng.choice(np.array(subjects), size=n_test, replace=False).tolist())
    train = [clip for clip in clips if clip["subject"] not in test_subjects]
    test = [clip for clip in clips if clip["subject"] in test_subjects]
    if not train:
        return clips[:-1], clips[-1:]
    return train, test
