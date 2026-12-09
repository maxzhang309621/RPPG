"""把 PURE、UBFC、MMPD 收成 64×64 的 RGB 块和脸框外亮度。

不下载。MMPD 的 mat 在 E:\\datasets\\MMPDMamba\\data\\MMPD，没有名为
E:\\datasets\\MMPD 的目录。短训练只用每个受试者的 0、5、10、15 四段。
UBFC 的 h5 只有人脸块，没有脸框外的像素，背景亮度记 0，不拿脸的亮度冒充背景。
"""

import argparse
import glob
import json
import os
import re
import time
import zipfile

import cv2
import h5py
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


PURE_ROOT = r"E:\datasets\PURE"
UBFC_ROOT = r"E:\datasets\ubfc_h5"
MMPD_ROOT = r"E:\datasets\MMPDMamba\data\MMPD"
CACHE_ROOT = r"E:\datasets\_cache_rgb_rotation"
YUNET = r"C:\Users\max\work\models\face_detection_yunet_2023mar.onnx"
MANIFEST = os.path.join(CACHE_ROOT, "manifest.json")
TRIALS = (0, 5, 10, 15)
DETECT_STRIDE = 2
WINDOW = 160
HOP = 32
MAT_NAME = re.compile(r"^p(\d+)_(\d+)\.mat$", re.IGNORECASE)


def _text(value):
    item = np.asarray(value).reshape(-1)[0]
    if isinstance(item, bytes):
        return item.decode("utf-8", errors="replace")
    return str(item)


class FaceFinder:
    def __init__(self, model_path=YUNET):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        self.detector = cv2.FaceDetectorYN.create(model_path, "", (64, 64), 0.6, 0.3, 5000)
        self.size = None

    def box(self, rgb):
        height, width = rgb.shape[:2]
        if self.size != (width, height):
            self.detector.setInputSize((width, height))
            self.size = (width, height)
        _faces, found = self.detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if found is None or len(found) == 0:
            return None
        row = found[int(np.argmax(found[:, -1]))]
        if float(row[-1]) < 0.6:
            return None
        x, y, w, h = [float(value) for value in row[:4]]
        if w < 8 or h < 8:
            return None
        side = max(w, h) * 1.4
        x0 = max(0.0, x + w / 2.0 - side / 2.0)
        y0 = max(0.0, y + h / 2.0 - side / 2.0)
        x1 = min(float(width), x0 + side)
        y1 = min(float(height), y0 + side)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        return (x0, y0, x1, y1)


def _sample_indices(length, stride):
    indices = list(range(0, length, stride))
    if not indices or indices[-1] != length - 1:
        indices.append(length - 1)
    return indices


def track_boxes(frames, finder, stride=DETECT_STRIDE):
    detected = {}
    for index in _sample_indices(frames.shape[0], stride):
        detected[index] = finder.box(frames[index])
    boxes = [None] * frames.shape[0]
    face = np.zeros(frames.shape[0], dtype=np.float32)
    indices = sorted(detected)
    for pos, index in enumerate(indices):
        if detected[index] is not None:
            boxes[index] = detected[index]
            face[index] = 1.0
        if pos == 0:
            continue
        previous = indices[pos - 1]
        if detected[previous] is None or detected[index] is None:
            continue
        start = detected[previous]
        stop = detected[index]
        gap = index - previous
        for cursor in range(previous + 1, index):
            weight = (cursor - previous) / gap
            boxes[cursor] = tuple((1.0 - weight) * a + weight * b for a, b in zip(start, stop))
            face[cursor] = 1.0
    return boxes, face


def _clip_box(box, height, width):
    x0, y0, x1, y1 = [int(round(value)) for value in box]
    x0 = min(max(x0, 0), width - 2)
    y0 = min(max(y0, 0), height - 2)
    x1 = min(max(x1, x0 + 1), width)
    y1 = min(max(y1, y0 + 1), height)
    return x0, y0, x1, y1


def pack_video(frames, boxes):
    """frames 是 RGB uint8。返回 64×64 块和脸框外亮度。"""
    count, height, width, _channels = frames.shape
    crops = np.empty((count, 64, 64, 3), dtype=np.uint8)
    background = np.empty(count, dtype=np.float32)
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    for index in range(count):
        frame = frames[index]
        luma = frame.astype(np.float32) @ weights / 255.0
        box = boxes[index]
        if box is None:
            side = min(height, width)
            y0 = (height - side) // 2
            x0 = (width - side) // 2
            patch = frame[y0:y0 + side, x0:x0 + side]
            background[index] = float(luma.mean())
        else:
            x0, y0, x1, y1 = _clip_box(box, height, width)
            patch = frame[y0:y1, x0:x1]
            total = float(luma.sum())
            inside = float(luma[y0:y1, x0:x1].sum())
            outside = luma.size - (y1 - y0) * (x1 - x0)
            if outside < 16:
                background[index] = float(luma.mean())
            else:
                background[index] = (total - inside) / outside
        crops[index] = cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA)
    return crops, background


def _save_row(dataset, key, subject, crops, background, pulse, face, extra):
    folder = os.path.join(CACHE_ROOT, dataset.lower())
    os.makedirs(folder, exist_ok=True)
    crops_path = os.path.join(folder, key + "_crops.npy")
    aux_path = os.path.join(folder, key + "_aux.npz")
    np.save(crops_path, crops)
    np.savez(
        aux_path,
        bg=np.asarray(background, dtype=np.float32),
        bvp=np.asarray(pulse, dtype=np.float32).reshape(-1),
        face=np.asarray(face, dtype=np.float32).reshape(-1),
    )
    row = {
        "dataset": dataset,
        "key": key,
        "subject": int(subject),
        "length": int(crops.shape[0]),
        "fs": 30.0,
        "crops": crops_path,
        "aux": aux_path,
        "face_rate": float(np.mean(face)),
    }
    row.update(extra)
    return row


def _cached_row(dataset, key, subject, extra):
    folder = os.path.join(CACHE_ROOT, dataset.lower())
    crops_path = os.path.join(folder, key + "_crops.npy")
    aux_path = os.path.join(folder, key + "_aux.npz")
    if not (os.path.isfile(crops_path) and os.path.isfile(aux_path)):
        return None
    crops = np.load(crops_path, mmap_mode="r")
    aux = np.load(aux_path)
    row = {
        "dataset": dataset,
        "key": key,
        "subject": int(subject),
        "length": int(crops.shape[0]),
        "fs": 30.0,
        "crops": crops_path,
        "aux": aux_path,
        "face_rate": float(np.mean(aux["face"])),
    }
    row.update(extra)
    return row


def _load_pure(path):
    with zipfile.ZipFile(path) as handle:
        images = []
        label_name = None
        for name in handle.namelist():
            if name.lower().endswith(".png"):
                stamp = re.search(r"Image(\d+)", name)
                if stamp is None:
                    continue
                images.append((int(stamp.group(1)), name))
            elif name.lower().endswith(".json"):
                label_name = name
        images.sort()
        frames = []
        for _stamp, name in images:
            decoded = cv2.imdecode(np.frombuffer(handle.read(name), np.uint8), cv2.IMREAD_COLOR)
            frames.append(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))
        video = np.stack(frames, axis=0)
        package = json.loads(handle.read(label_name))["/FullPackage"]
    stamps = np.array([stamp for stamp, _name in images], dtype=np.float64)
    pulse_time = np.array([float(item["Timestamp"]) for item in package], dtype=np.float64)
    waveform = np.array([float(item["Value"]["waveform"]) for item in package], dtype=np.float64)
    order = np.argsort(pulse_time)
    pulse = np.interp(stamps, pulse_time[order], waveform[order]).astype(np.float32)
    return video, pulse


def _load_mmpd(path):
    mat = sio.loadmat(path)
    video = np.asarray(mat["video"])
    pulse = np.asarray(mat["GT_ppg"], dtype=np.float32).reshape(-1)
    extra = {
        "light": _text(mat["light"]),
        "motion": _text(mat["motion"]),
    }
    del mat
    frames = np.clip(np.round(video * 255.0), 0, 255).astype(np.uint8)
    del video
    return frames, pulse, extra


def _wanted(limit, produced):
    return limit is None or produced < limit


def build(datasets, limit=None):
    os.makedirs(CACHE_ROOT, exist_ok=True)
    datasets = [item.upper() for item in datasets]
    finder = None
    rows = []
    failures = []
    started = time.time()
    if os.path.isfile(MANIFEST):
        previous = load_manifest()
        rows.extend(row for row in previous["rows"] if row["dataset"] not in datasets)
        failures.extend(item for item in previous.get("failures", []) if item["dataset"] not in datasets)

    def consume(dataset, key, subject, loader, extra):
        nonlocal finder
        cached = _cached_row(dataset, key, subject, extra)
        if cached is not None:
            rows.append(cached)
            print(f"skip {dataset} {key} frames={cached['length']} face={cached['face_rate']:.2f}", flush=True)
            return
        began = time.time()
        loaded = loader()
        if dataset == "UBFC":
            frames, pulse = loaded
            crops = np.empty((frames.shape[0], 64, 64, 3), dtype=np.uint8)
            for index in range(frames.shape[0]):
                crops[index] = cv2.resize(frames[index], (64, 64), interpolation=cv2.INTER_AREA)
            background = np.zeros(frames.shape[0], dtype=np.float32)
            face = np.ones(frames.shape[0], dtype=np.float32)
        else:
            if finder is None:
                finder = FaceFinder()
            frames, pulse = loaded[0], loaded[1]
            if len(loaded) == 3:
                extra.update(loaded[2])
            boxes, face = track_boxes(frames, finder)
            crops, background = pack_video(frames, boxes)
        if pulse.shape[0] != crops.shape[0]:
            raise RuntimeError(f"{key} pulse {pulse.shape[0]} != frames {crops.shape[0]}")
        row = _save_row(dataset, key, subject, crops, background, pulse, face, extra)
        preview = os.path.join(CACHE_ROOT, f"preview_{dataset}.png")
        if not os.path.isfile(preview):
            middle = crops[crops.shape[0] // 2]
            cv2.imwrite(preview, cv2.cvtColor(middle, cv2.COLOR_RGB2BGR))
        rows.append(row)
        print(
            f"built {dataset} {key} frames={row['length']} face={row['face_rate']:.2f} "
            f"sec={time.time() - began:.1f}",
            flush=True,
        )

    if "UBFC" in datasets:
        paths = sorted(glob.glob(os.path.join(UBFC_ROOT, "*.h5")), key=lambda item: int(os.path.splitext(os.path.basename(item))[0]))
        produced = 0
        for path in paths:
            if not _wanted(limit, produced):
                break
            key = os.path.splitext(os.path.basename(path))[0]
            subject = int(key)

            def loader(path=path):
                with h5py.File(path, "r") as handle:
                    return handle["imgs"][:], np.asarray(handle["bvp"], dtype=np.float32).reshape(-1)

            try:
                consume("UBFC", key, subject, loader, {"source": path, "background": "absent"})
            except Exception as exc:
                failures.append({"dataset": "UBFC", "key": key, "error": str(exc)})
                print(f"fail UBFC {key}: {exc}", flush=True)
            produced += 1

    if "PURE" in datasets:
        paths = sorted(
            path
            for path in glob.glob(os.path.join(PURE_ROOT, "*.zip"))
            if re.fullmatch(r"\d+-\d+", os.path.splitext(os.path.basename(path))[0])
        )
        skipped = [
            name
            for name in os.listdir(PURE_ROOT)
            if name.lower().endswith(".zip") and not re.fullmatch(r"\d+-\d+\.zip", name, re.IGNORECASE)
        ]
        if skipped:
            print("skip non-session PURE zip:", ", ".join(skipped), flush=True)
        produced = 0
        for path in paths:
            if not _wanted(limit, produced):
                break
            key = os.path.splitext(os.path.basename(path))[0]
            subject = int(key.split("-")[0])

            def loader(path=path):
                return _load_pure(path)

            try:
                consume("PURE", key, subject, loader, {"source": path, "background": "outside-face"})
            except Exception as exc:
                failures.append({"dataset": "PURE", "key": key, "error": str(exc)})
                print(f"fail PURE {key}: {exc}", flush=True)
            produced += 1

    if "MMPD" in datasets:
        missing = []
        jobs = []
        subjects = sorted(
            [name for name in os.listdir(MMPD_ROOT) if name.lower().startswith("subject")],
            key=lambda name: int(re.sub(r"\D", "", name) or 0),
        )
        for folder in subjects:
            subject = int(re.sub(r"\D", "", folder) or 0)
            present = {}
            for name in os.listdir(os.path.join(MMPD_ROOT, folder)):
                match = MAT_NAME.match(name)
                if match:
                    present[int(match.group(2))] = os.path.join(MMPD_ROOT, folder, name)
            for trial in TRIALS:
                if trial not in present:
                    missing.append(f"subject{subject}/p{subject}_{trial}.mat")
                else:
                    jobs.append((subject, trial, present[trial]))
        produced = 0
        for subject, trial, path in jobs:
            if not _wanted(limit, produced):
                break
            key = f"{subject:02d}-{trial:02d}"

            def loader(path=path):
                return _load_mmpd(path)

            try:
                consume("MMPD", key, subject, loader, {"source": path, "background": "outside-face", "trial": trial})
            except Exception as exc:
                failures.append({"dataset": "MMPD", "key": key, "error": str(exc)})
                print(f"fail MMPD {key}: {exc}", flush=True)
            produced += 1
        if missing:
            print("missing MMPD mats:", ", ".join(missing), flush=True)

    holdout = assign_splits(rows)
    payload = {
        "holdout_subjects": {key: values for key, values in holdout.items()},
        "failures": failures,
        "detect_stride": DETECT_STRIDE,
        "mmpd_trials": list(TRIALS),
        "rows": rows,
    }
    destination = MANIFEST if limit is None else os.path.join(CACHE_ROOT, "manifest_partial.json")
    with open(destination, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    counts = {}
    for row in rows:
        counts.setdefault(row["dataset"], {"train": 0, "holdout": 0})
        counts[row["dataset"]][row["split"]] += 1
    print(f"manifest {MANIFEST} counts={counts} failures={len(failures)} minutes={(time.time() - started) / 60:.1f}", flush=True)
    return payload


def assign_splits(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["dataset"], set()).add(int(row["subject"]))
    holdout = {}
    for dataset, subjects in grouped.items():
        ordered = sorted(subjects)
        count = max(1, int(round(0.2 * len(ordered))))
        holdout[dataset] = ordered[-count:]
        held = set(holdout[dataset])
        for row in rows:
            if row["dataset"] == dataset:
                row["split"] = "holdout" if int(row["subject"]) in held else "train"
    return holdout


def load_manifest(path=MANIFEST):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


class WindowDataset(Dataset):
    def __init__(self, rows):
        self.rows = [row for row in rows if int(row["length"]) >= WINDOW]
        self.index = []
        self.aux = []
        self.maps = []
        for row_index, row in enumerate(self.rows):
            aux = np.load(row["aux"])
            self.aux.append(
                {
                    "bg": np.asarray(aux["bg"], dtype=np.float32),
                    "face": np.asarray(aux["face"], dtype=np.float32),
                    "bvp": np.asarray(aux["bvp"], dtype=np.float32),
                }
            )
            self.maps.append(np.load(row["crops"], mmap_mode="r"))
            for start in range(0, int(row["length"]) - WINDOW + 1, HOP):
                self.index.append((row_index, start))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        row_index, start = self.index[item]
        stop = start + WINDOW
        crops = np.array(self.maps[row_index][start:stop], dtype=np.float32) / 255.0
        frames = np.transpose(crops, (0, 3, 1, 2))
        aux = self.aux[row_index]
        return (
            torch.from_numpy(np.ascontiguousarray(frames)),
            torch.from_numpy(np.ascontiguousarray(aux["bg"][start:stop])),
            torch.from_numpy(np.ascontiguousarray(aux["face"][start:stop])),
            torch.from_numpy(np.ascontiguousarray(aux["bvp"][start:stop])),
        )


def load_cached_video(row):
    crops = np.load(row["crops"], mmap_mode="r")
    frames = np.transpose(np.array(crops, dtype=np.float32) / 255.0, (0, 3, 1, 2))
    aux = np.load(row["aux"])
    return (
        frames,
        np.asarray(aux["bg"], dtype=np.float32),
        np.asarray(aux["face"], dtype=np.float32),
        np.asarray(aux["bvp"], dtype=np.float32),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["UBFC", "PURE", "MMPD"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    build([item.upper() for item in args.datasets], args.limit)
