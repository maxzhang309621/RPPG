"""前额、脸颊、背景三个区域。背景取脸框外面，供谱否决。"""

import numpy as np

# dlib 68 点：眉 17–26，眼 36–47，鼻翼 31 / 35，嘴角 48 / 54。
_BROW = list(range(17, 27))
_EYE = list(range(36, 48))
_CHEEK_A = [2, 3, 4, 31, 48]
_CHEEK_B = [12, 13, 14, 35, 54]
_FACE = list(range(0, 27))


def fixed_masks(height, width):
    """没有关键点时用的固定比例。自检和紧裁剪的回退都走这里。"""
    forehead = np.zeros((height, width), dtype=bool)
    cheek = np.zeros((height, width), dtype=bool)
    background = np.zeros((height, width), dtype=bool)
    forehead[int(0.12 * height) : int(0.38 * height), int(0.30 * width) : int(0.70 * width)] = True
    cheek[int(0.48 * height) : int(0.78 * height), int(0.12 * width) : int(0.40 * width)] = True
    cheek[int(0.48 * height) : int(0.78 * height), int(0.60 * width) : int(0.88 * width)] = True
    margin = max(2, int(0.10 * min(height, width)))
    background[:margin, :] = True
    background[-margin:, :] = True
    background[:, :margin] = True
    background[:, -margin:] = True
    skin = forehead | cheek
    background &= ~skin
    return forehead, cheek, background


def _as_pixels(points, height, width):
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape != (68, 2):
        raise ValueError(f"需要 68 个点，得到 {pts.shape}")
    if np.nanmax(pts) <= 2.0:
        pts = pts.copy()
        pts[:, 0] *= width
        pts[:, 1] *= height
    return pts


def _fill_box(mask, x0, y0, x1, y1):
    height, width = mask.shape
    left = int(np.clip(np.floor(min(x0, x1)), 0, width - 1))
    right = int(np.clip(np.ceil(max(x0, x1)), left + 1, width))
    top = int(np.clip(np.floor(min(y0, y1)), 0, height - 1))
    bottom = int(np.clip(np.ceil(max(y0, y1)), top + 1, height))
    mask[top:bottom, left:right] = True


def masks_from_landmarks(points, height, width):
    """由一帧 68 点框出前额、双侧脸颊和脸框外的背景。"""
    pts = _as_pixels(points, height, width)
    forehead = np.zeros((height, width), dtype=bool)
    cheek = np.zeros((height, width), dtype=bool)
    background = np.zeros((height, width), dtype=bool)

    brows = pts[_BROW]
    eyes = pts[_EYE]
    span = max(4.0, float(np.median(eyes[:, 1]) - np.median(brows[:, 1])))
    y_brow = float(np.median(brows[:, 1]))
    _fill_box(
        forehead,
        brows[:, 0].min(),
        y_brow - 1.35 * span,
        brows[:, 0].max(),
        y_brow - 0.15 * span,
    )
    face_w = max(8.0, float(pts[:, 0].max() - pts[:, 0].min()))
    pad = 0.08 * face_w
    for index in (_CHEEK_A, _CHEEK_B):
        group = pts[index]
        _fill_box(
            cheek,
            group[:, 0].min() - pad,
            group[:, 1].min() - pad,
            group[:, 0].max() + pad,
            group[:, 1].max() + pad,
        )
    face = pts[_FACE]
    fx0 = float(face[:, 0].min()) - 0.05 * face_w
    fx1 = float(face[:, 0].max()) + 0.05 * face_w
    fy0 = float(min(face[:, 1].min(), brows[:, 1].min())) - span
    fy1 = float(pts[:, 1].max()) + 0.05 * face_w
    # 先画脸框，再取反。全 1 再涂脸框等于没涂，取反后背景会整幅为空。
    face_box = np.zeros((height, width), dtype=bool)
    _fill_box(face_box, fx0, fy0, fx1, fy1)
    outside = ~face_box
    skin = forehead | cheek
    background = outside & ~skin
    cheek &= ~forehead
    return forehead, cheek, background


def _mean_rgb(frame, mask):
    pixels = frame[mask]
    if pixels.size == 0:
        return np.full(3, np.nan, dtype=np.float64)
    return pixels.astype(np.float64).mean(axis=0)


def region_rgb(frames, landmarks=None):
    """frames: (T, H, W, 3)。返回三条 (T, 3) 和背景像素占比。"""
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"需要 (T,H,W,3) 帧，得到 {frames.shape}")
    count, height, width, _ = frames.shape
    use_landmarks = landmarks is not None and len(landmarks) == count
    fixed = None if use_landmarks else fixed_masks(height, width)
    forehead = np.empty((count, 3), dtype=np.float64)
    cheek = np.empty((count, 3), dtype=np.float64)
    background = np.empty((count, 3), dtype=np.float64)
    fractions = np.empty(count, dtype=np.float64)
    for index in range(count):
        if use_landmarks:
            masks = masks_from_landmarks(landmarks[index], height, width)
        else:
            masks = fixed
        forehead[index] = _mean_rgb(frames[index], masks[0])
        cheek[index] = _mean_rgb(frames[index], masks[1])
        background[index] = _mean_rgb(frames[index], masks[2])
        fractions[index] = float(masks[2].mean())
    return forehead, cheek, background, float(np.nanmean(fractions))
