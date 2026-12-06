"""把前额、脸颊、背景各自切成多块位置。每块只保留自己的原始 RGB 均值。"""

import numpy as np

from rois import masks_from_landmarks


FORE_SLOTS = 2
CHEEK_SLOTS = 4
BG_SLOTS = 4
MIN_PIXELS = 8


def _mean_rgb(frame, mask):
    pixels = frame[mask]
    if pixels.shape[0] < MIN_PIXELS:
        return None
    return pixels.astype(np.float64).mean(axis=0)


def _grid_patches(mask, rows, cols):
    ys, xs = np.where(mask)
    if ys.size < MIN_PIXELS:
        return []
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    patches = []
    for iy in range(rows):
        top = y0 + (y1 - y0) * iy // rows
        bottom = y0 + (y1 - y0) * (iy + 1) // rows
        for ix in range(cols):
            left = x0 + (x1 - x0) * ix // cols
            right = x0 + (x1 - x0) * (ix + 1) // cols
            patch = np.zeros_like(mask)
            patch[top:bottom, left:right] = True
            patch &= mask
            if int(patch.sum()) >= MIN_PIXELS:
                patches.append(patch)
    return patches


def _background_strips(mask):
    height, width = mask.shape
    strips = []
    top = mask.copy()
    top[height // 2 :, :] = False
    bottom = mask.copy()
    bottom[: height // 2, :] = False
    left = mask.copy()
    left[:, width // 2 :] = False
    right = mask.copy()
    right[:, : width // 2] = False
    for strip in (top, bottom, left, right):
        if int(strip.sum()) >= MIN_PIXELS:
            strips.append(strip)
    return strips


def _pack(samples, slots):
    """samples 是长度不超过 slots 的 (3,) 列表。空位记成无效。"""
    values = np.zeros((slots, 3), dtype=np.float64)
    valid = np.zeros(slots, dtype=np.float64)
    for index, sample in enumerate(samples[:slots]):
        values[index] = sample
        valid[index] = 1.0
    return values, valid


def frame_positions(frame, landmarks):
    height, width = frame.shape[:2]
    forehead, cheek, background = masks_from_landmarks(landmarks, height, width)
    fore = [item for item in (_mean_rgb(frame, patch) for patch in _grid_patches(forehead, 1, 2)) if item is not None]
    cheek_samples = [
        item for item in (_mean_rgb(frame, patch) for patch in _grid_patches(cheek, 2, 2)) if item is not None
    ]
    bg = [item for item in (_mean_rgb(frame, patch) for patch in _background_strips(background)) if item is not None]
    fore_v, fore_m = _pack(fore, FORE_SLOTS)
    cheek_v, cheek_m = _pack(cheek_samples, CHEEK_SLOTS)
    bg_v, bg_m = _pack(bg, BG_SLOTS)
    return fore_v, fore_m, cheek_v, cheek_m, bg_v, bg_m


def clip_positions(frames, landmarks):
    """返回 (slots, T, 3) 和 (slots,)。某一帧无效的位置，整段都不用。"""
    frames = np.asarray(frames)
    count = frames.shape[0]
    fore = np.zeros((FORE_SLOTS, count, 3), dtype=np.float64)
    cheek = np.zeros((CHEEK_SLOTS, count, 3), dtype=np.float64)
    background = np.zeros((BG_SLOTS, count, 3), dtype=np.float64)
    fore_m = np.ones((FORE_SLOTS, count), dtype=np.float64)
    cheek_m = np.ones((CHEEK_SLOTS, count), dtype=np.float64)
    bg_m = np.ones((BG_SLOTS, count), dtype=np.float64)
    for index in range(count):
        points = landmarks[index]
        if not np.isfinite(points).all():
            fore_m[:, index] = 0.0
            cheek_m[:, index] = 0.0
            bg_m[:, index] = 0.0
            continue
        fore[:, index], fore_m[:, index], cheek[:, index], cheek_m[:, index], background[:, index], bg_m[:, index] = (
            frame_positions(frames[index], points)
        )
    return (
        fore,
        fore_m.min(axis=1),
        cheek,
        cheek_m.min(axis=1),
        background,
        bg_m.min(axis=1),
    )
