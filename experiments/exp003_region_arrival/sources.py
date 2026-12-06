"""从本机短片段读 PURE、UBFC-rPPG、MMPD。

只取调用方指定的少数受试者和一小段帧。不复制整段数据集，也不把画面写进仓库。
PURE / UBFC 是室内调试档。MMPD 的 Walking 是数据集标签，不是户外树影实验。
没有 68 点关键点时，若给出 YuNet 模型，就用五个脸点摆前额和脸颊；检测不到则回退到固定比例。
"""

import gc
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from rois import fixed_masks, masks_from_landmarks


def _mat_str(value):
    array = np.asarray(value).reshape(-1)
    if array.size == 0:
        return ""
    item = array[0]
    if hasattr(item, "item"):
        item = item.item()
    if isinstance(item, bytes):
        return item.decode("utf-8", "replace").strip()
    return str(item).strip()


def _exercise_false(value):
    text = _mat_str(value).lower()
    return text in {"false", "0", "0.0"}


def pure_targets(root, max_subjects):
    """每人取 01 段。PURE 的 01 是室内静坐，不是平移或转头。"""
    root = Path(root)
    chosen = []
    for subject in range(1, 11):
        path = root / f"{subject:02d}-01.zip"
        if path.exists():
            chosen.append(path)
        if len(chosen) >= int(max_subjects):
            break
    return chosen


def ubfc_targets(root, max_subjects):
    root = Path(root)
    files = [path for path in root.glob("*.h5") if path.stem.isdigit()]
    files.sort(key=lambda path: int(path.stem))
    return files[: int(max_subjects)]


def mmpd_targets(root, subject_ids, light, motion):
    """按 mat 里的 light / motion 选文件，不靠文件序号猜测。"""
    root = Path(root)
    chosen = []
    for subject in subject_ids:
        folder = root / f"subject{subject}"
        if not folder.is_dir():
            continue
        matched = None
        for path in sorted(folder.glob(f"p{subject}_*.mat")):
            labels = _read_mmpd_labels(path)
            if labels["light"] == light and labels["motion"] == motion and labels["exercise_false"]:
                matched = {"path": path, **labels, "subject": f"{subject:02d}"}
                break
        if matched is not None:
            chosen.append(matched)
    return chosen


def mmpd_subject_ids(root, max_subjects):
    root = Path(root)
    ids = []
    for path in root.glob("subject*"):
        if not path.is_dir():
            continue
        suffix = path.name[len("subject") :]
        if suffix.isdigit():
            ids.append(int(suffix))
    ids.sort()
    return ids[: int(max_subjects)]


def summarize_mmpd_labels(root):
    """只读 light / motion / exercise，不读 video。"""
    import scipy.io

    root = Path(root)
    counts = {}
    walking_by_light = {}
    nature_walking = 0
    n_files = 0
    subjects = [path for path in root.glob("subject*") if path.is_dir()]
    for folder in subjects:
        for path in folder.glob("*.mat"):
            labels = _read_mmpd_labels(path, scipy_io=scipy.io)
            n_files += 1
            key = (labels["light"], labels["motion"], "exercise" if not labels["exercise_false"] else "rest")
            counts[key] = counts.get(key, 0) + 1
            if labels["motion"] == "Walking":
                walking_by_light[labels["light"]] = walking_by_light.get(labels["light"], 0) + 1
            if labels["light"] == "Nature" and labels["motion"] == "Walking":
                nature_walking += 1
    return {
        "n_subject_dirs": len(subjects),
        "n_files": n_files,
        "n_walking": int(sum(walking_by_light.values())),
        "walking_by_light": walking_by_light,
        "n_nature_and_walking": nature_walking,
        "pair_counts": {f"{light}|{motion}|{state}": count for (light, motion, state), count in sorted(counts.items())},
    }


def _read_mmpd_labels(path, scipy_io=None):
    if scipy_io is None:
        import scipy.io

        scipy_io = scipy.io
    packed = scipy_io.loadmat(path, variable_names=["light", "motion", "exercise"])
    return {
        "light": _mat_str(packed["light"]),
        "motion": _mat_str(packed["motion"]),
        "exercise_false": _exercise_false(packed["exercise"]),
    }


class _FaceGuide:
    def __init__(self, model_path):
        import cv2

        self.cv2 = cv2
        self.model_path = str(model_path)
        self.detector = None
        self.size = None

    def landmarks(self, frame_rgb):
        height, width = frame_rgb.shape[:2]
        scale = 1.0
        image = frame_rgb
        if width > 360:
            scale = 360.0 / float(width)
            image = self.cv2.resize(
                frame_rgb,
                (360, max(1, int(round(height * scale)))),
                interpolation=self.cv2.INTER_AREA,
            )
        small_h, small_w = image.shape[:2]
        if self.detector is None or self.size != (small_w, small_h):
            self.detector = self.cv2.FaceDetectorYN.create(
                self.model_path, "", (small_w, small_h), 0.6, 0.3, 5000
            )
            self.size = (small_w, small_h)
        bgr = self.cv2.cvtColor(image, self.cv2.COLOR_RGB2BGR)
        _, faces = self.detector.detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        face = max(faces, key=lambda row: float(row[2]) * float(row[3]))
        if float(face[-1]) < 0.6:
            return None
        points = _five_to_dlib68(face)
        if scale != 1.0:
            points = points / scale
        if not np.isfinite(points).all():
            return None
        return points


def _five_to_dlib68(face):
    """YuNet 的五个点只用来摆已有的前额、脸颊和脸框外背景，不新定义区域。"""
    face = np.asarray(face, dtype=np.float64)
    right_eye = face[4:6]
    left_eye = face[6:8]
    nose = face[8:10]
    right_mouth = face[10:12]
    left_mouth = face[12:14]
    eye_span = left_eye - right_eye
    eye_dist = float(np.linalg.norm(eye_span))
    if eye_dist < 4.0:
        return np.full((68, 2), np.nan)
    eye_axis = eye_span / eye_dist
    normal = np.array([-eye_axis[1], eye_axis[0]], dtype=np.float64)
    mid_eye = 0.5 * (right_eye + left_eye)
    if float(np.dot(normal, nose - mid_eye)) > 0.0:
        normal = -normal
    points = np.repeat(mid_eye.reshape(1, 2), 68, axis=0)
    brow_lift = 0.38 * eye_dist
    for index, shift in enumerate(np.linspace(-0.62, 0.62, 10)):
        points[17 + index] = mid_eye + normal * brow_lift + eye_axis * (shift * eye_dist)
    for index in range(6):
        points[36 + index] = right_eye
        points[42 + index] = left_eye
    for index, along in enumerate(np.linspace(0.0, 1.0, 17)):
        side = (along - 0.5) * 2.0
        drop = 0.12 + 0.70 * np.sin(np.pi * along)
        points[index] = mid_eye + eye_axis * (side * 1.25 * eye_dist) - normal * (drop * eye_dist)
    _place_cheek(points, _CHEEK_RIGHT, right_eye, right_mouth, nose, -eye_axis, normal, eye_dist)
    _place_cheek(points, _CHEEK_LEFT, left_eye, left_mouth, nose, eye_axis, normal, eye_dist)
    return points


_CHEEK_RIGHT = (2, 3, 4, 31, 48)
_CHEEK_LEFT = (12, 13, 14, 35, 54)


def _place_cheek(points, indexes, eye, mouth, nose, outward, normal, eye_dist):
    down = -normal * (0.12 * eye_dist)
    outer = outward * (0.28 * eye_dist)
    center = 0.35 * eye + 0.65 * mouth + outer
    wing = nose + outward * (0.22 * eye_dist)
    points[indexes[0]] = center + outer
    points[indexes[1]] = center
    points[indexes[2]] = center + down
    points[indexes[3]] = wing
    points[indexes[4]] = mouth


def landmarks_for_frames(frames, model_path):
    if not model_path:
        return None, 0.0
    guide = _FaceGuide(model_path)
    count = len(frames)
    output = np.empty((count, 68, 2), dtype=np.float64)
    output[:] = np.nan
    hits = 0
    last = None
    for index, frame in enumerate(frames):
        found = guide.landmarks(frame)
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


def save_roi_preview(frame, landmarks, path):
    from PIL import Image

    height, width = frame.shape[:2]
    if landmarks is None or not np.isfinite(landmarks).all():
        masks = fixed_masks(height, width)
    else:
        masks = masks_from_landmarks(landmarks, height, width)
    canvas = np.asarray(frame, dtype=np.float64).copy()
    colors = (np.array([255, 64, 64]), np.array([64, 220, 64]), np.array([64, 128, 255]))
    for mask, color in zip(masks, colors):
        canvas[mask] = 0.55 * canvas[mask] + 0.45 * color
    Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).save(path)


def _finish_clip(frames, bvp, fs, landmarks, detect_rate, meta):
    usable = min(len(frames), len(bvp))
    frames = np.asarray(frames[:usable])
    bvp = np.asarray(bvp[:usable], dtype=np.float64).reshape(-1)
    if landmarks is not None:
        landmarks = landmarks[:usable]
    return {
        "clip_id": meta["clip_id"],
        "subject": meta["subject"],
        "path": meta["path"],
        "frames": frames,
        "bvp": bvp,
        "fs": float(fs),
        "landmarks": landmarks,
        "rotation_deg": None,
        "pair_key": meta["clip_id"],
        "dataset": meta["dataset"],
        "tier": meta["tier"],
        "light": meta.get("light"),
        "motion": meta.get("motion"),
        "note": meta.get("note", ""),
        "start_frame": int(meta["start_frame"]),
        "n_frames": int(usable),
        "face_detect_rate": float(detect_rate),
    }


def _to_uint8_video(video):
    array = np.asarray(video)
    if array.dtype == np.uint8:
        return array
    peak = float(np.nanmax(array))
    if peak <= 1.5:
        array = array * 255.0
    return np.clip(array, 0, 255).astype(np.uint8)


def read_pure(path, start_frame, max_frames, face_model, tier="indoor_debug"):
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        json_name = next(name for name in archive.namelist() if name.lower().endswith(".json"))
        payload = json.loads(archive.read(json_name))
        names = [name for name in archive.namelist() if name.lower().endswith(".png")]

        def stamp(name):
            stem = name.rsplit("/", 1)[-1]
            digits = "".join(char for char in stem if char.isdigit())
            return int(digits)

        names.sort(key=stamp)
        stop = min(len(names), int(start_frame) + int(max_frames))
        chosen = names[int(start_frame) : stop]
        frames = []
        times = []
        for name in chosen:
            from PIL import Image

            image = Image.open(io.BytesIO(archive.read(name))).convert("RGB")
            frames.append(np.asarray(image))
            times.append(stamp(name))
    frames = np.stack(frames, axis=0)
    times = np.asarray(times, dtype=np.float64)
    package = payload["/FullPackage"]
    wave_t = np.asarray([item["Timestamp"] for item in package], dtype=np.float64)
    wave_v = np.asarray([item["Value"]["waveform"] for item in package], dtype=np.float64)
    order = np.argsort(wave_t)
    wave_t = wave_t[order]
    wave_v = wave_v[order]
    bvp = np.interp(times, wave_t, wave_v)
    dt = np.diff(times)
    fs = 30.0 if dt.size == 0 else 1e9 / float(np.median(dt))
    landmarks, rate = landmarks_for_frames(frames, face_model)
    subject = path.stem[:2]
    return _finish_clip(
        frames,
        bvp,
        fs,
        landmarks,
        rate,
        {
            "clip_id": f"PURE_{path.stem}_f{int(start_frame)}",
            "subject": subject,
            "path": str(path),
            "dataset": "PURE",
            "tier": tier,
            "light": "indoor",
            "motion": "session-01-still",
            "note": "室内静坐 01 段。zip 内是 PNG 和血氧仪 JSON，不是户外。",
            "start_frame": int(start_frame),
        },
    )


def read_ubfc(path, start_frame, max_frames, face_model, tier="indoor_debug"):
    import h5py

    path = Path(path)
    start = int(start_frame)
    stop = start + int(max_frames)
    with h5py.File(path, "r") as handle:
        frames = np.asarray(handle["imgs"][start:stop])
        bvp = np.asarray(handle["bvp"][start:stop], dtype=np.float64).reshape(-1)
        fs = float(handle.attrs["fs"]) if "fs" in handle.attrs else 30.0
    landmarks, rate = landmarks_for_frames(frames, face_model)
    return _finish_clip(
        frames,
        bvp,
        fs,
        landmarks,
        rate,
        {
            "clip_id": f"UBFC_{path.stem}_f{start}",
            "subject": path.stem,
            "path": str(path),
            "dataset": "UBFC-rPPG",
            "tier": tier,
            "light": "indoor",
            "motion": "h5-bvp",
            "note": "室内。这份是 128×128 的脸部帧加 bvp，不是原始 avi，文件里没有单独的血氧饱和度序列。",
            "start_frame": start,
        },
    )


def open_mmpd(path):
    import scipy.io

    path = Path(path)
    packed = scipy.io.loadmat(path, variable_names=["video", "GT_ppg", "light", "motion", "exercise"])
    video = _to_uint8_video(packed.pop("video"))
    bvp = np.asarray(packed["GT_ppg"], dtype=np.float64).reshape(-1)
    labels = {
        "light": _mat_str(packed["light"]),
        "motion": _mat_str(packed["motion"]),
        "exercise_false": _exercise_false(packed["exercise"]),
    }
    del packed
    gc.collect()
    return {"path": path, "video": video, "bvp": bvp, "labels": labels}


def slice_mmpd(bundle, start_frame, max_frames, face_model, tier, subject):
    start = int(start_frame)
    stop = start + int(max_frames)
    frames = np.asarray(bundle["video"][start:stop])
    bvp = np.asarray(bundle["bvp"][start:stop], dtype=np.float64)
    landmarks, rate = landmarks_for_frames(frames, face_model)
    path = Path(bundle["path"])
    labels = bundle["labels"]
    return _finish_clip(
        frames,
        bvp,
        30.0,
        landmarks,
        rate,
        {
            "clip_id": f"MMPD_{path.stem}_{labels['motion']}_f{start}",
            "subject": subject,
            "path": str(path),
            "dataset": "MMPD",
            "tier": tier,
            "light": labels["light"],
            "motion": labels["motion"],
            "note": "发布版 mat 已是 30 fps、约 320×240，不是手机原始 1280×720。Walking 是数据集里的步行/手持自拍标签。",
            "start_frame": start,
        },
    )


def close_mmpd(bundle):
    bundle.pop("video", None)
    bundle.pop("bvp", None)
    gc.collect()
