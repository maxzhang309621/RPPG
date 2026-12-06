"""两区时差的一层注意力。

借 PhysFormer 的是：Q、K 走差分特征，分数是 QK 的内积除以温度，再乘 V。
不借的是：脸部时空管、一条波形、以及按功率谱做的心率交叉熵。

这里的差分是前额相对脸颊的相位，再加上背景幅度。
注意力在候选时延上投票。正值表示前额峰更晚。
硬否决不进参数：某一频率上背景幅度达到较弱皮肤路的 0.5 倍，该频率权重为 0。
学习不能把这条门打开。损失对准预先放入的时延，不把时延拉向 0，也不对齐两区功率谱。
"""

import numpy as np

FEATURE_DIM = 6
HEAD_DIM = 4
LAGS_MS = np.arange(-40.0, 40.0 + 1e-9, 1.0)
LAGS_SEC = LAGS_MS / 1000.0
HARD_BG_RATIO = 0.5
SOFTMAX_TEMP = 0.35


def initial_params(rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    scale = 0.01
    return {
        "Wq": rng.normal(0.0, scale, size=(FEATURE_DIM, HEAD_DIM)),
        "Wk": rng.normal(0.0, scale, size=(FEATURE_DIM, HEAD_DIM)),
        "Wv": rng.normal(0.0, scale, size=(FEATURE_DIM, HEAD_DIM)),
        "w_skip": np.array([0.0, -0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "w_attn": np.full(HEAD_DIM, 0.05, dtype=np.float64),
    }


def _softmax(logits):
    shifted = logits - np.max(logits)
    weights = np.exp(shifted)
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        return np.full(logits.shape, 1.0 / max(logits.size, 1))
    return weights / total


def _softplus(values):
    return np.maximum(values, 0.0) + np.log1p(np.exp(-np.abs(values)))


def _sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def spectra(series, fs):
    values = np.asarray(series, dtype=np.float64)
    values = values - np.mean(values)
    spec = np.fft.rfft(values)
    freqs = np.fft.rfftfreq(values.size, d=1.0 / float(fs))
    return freqs, spec


def build_tokens(fore, cheek, background, fs, projection_id):
    freqs, spec_f = spectra(fore, fs)
    _, spec_c = spectra(cheek, fs)
    _, spec_b = spectra(background, fs)
    rows = []
    for index, freq in enumerate(freqs):
        freq = float(freq)
        if freq < 0.7 or freq > 3.0:
            continue
        amp_f = float(abs(spec_f[index]))
        amp_c = float(abs(spec_c[index]))
        amp_b = float(abs(spec_b[index]))
        skin = min(amp_f, amp_c)
        ratio = amp_b / max(skin, 1e-8)
        kept = 1.0 if ratio < HARD_BG_RATIO and skin > 0.0 else 0.0
        dphi = float(np.angle(spec_c[index] * np.conj(spec_f[index])))
        rows.append((index, freq, skin, float(np.clip(ratio, 0.0, 2.0)), dphi, kept))
    if not rows:
        return None
    skin = np.array([row[2] for row in rows], dtype=np.float64)
    log_skin = np.log(skin + 1e-8)
    mask = np.array([row[5] for row in rows], dtype=np.float64)
    base = float(np.mean(log_skin[mask > 0.5])) if np.any(mask > 0.5) else float(np.mean(log_skin))
    features = np.stack(
        [
            log_skin - base,
            np.array([row[3] for row in rows], dtype=np.float64),
            np.cos([row[4] for row in rows]),
            np.sin([row[4] for row in rows]),
            np.array([row[1] for row in rows], dtype=np.float64) / 3.0,
            np.full(len(rows), float(projection_id), dtype=np.float64),
        ],
        axis=1,
    )
    return {
        "features": features,
        "skin": skin,
        "dphi": np.array([row[4] for row in rows], dtype=np.float64),
        "freq": np.array([row[1] for row in rows], dtype=np.float64),
        "mask": mask,
        "index": np.array([row[0] for row in rows], dtype=np.int64),
    }


def _attention(features, mask, params):
    scale = np.sqrt(HEAD_DIM)
    query = features @ params["Wq"]
    key = features @ params["Wk"]
    value = features @ params["Wv"]
    logits = (query @ key.T) / scale
    if np.any(mask <= 0.5):
        logits = np.array(logits, copy=True)
        logits[:, mask <= 0.5] = -1e9
    weights = np.vstack([_softmax(row) for row in logits])
    mixed = weights @ value
    return mixed, query, key, value, weights


def _scores(features, skin, dphi, freq, mask, params):
    mixed, query, key, value, weights = _attention(features, mask, params)
    hidden = features @ params["w_skip"] + mixed @ params["w_attn"]
    alpha = mask * _softplus(hidden)
    phase = dphi[:, None] - (2.0 * np.pi * freq[:, None] * LAGS_SEC[None, :])
    basis = np.cos(phase)
    score = (alpha * skin) @ basis
    cache = {
        "mixed": mixed,
        "query": query,
        "key": key,
        "value": value,
        "weights": weights,
        "hidden": hidden,
        "basis": basis,
    }
    return score, alpha, cache


def parabolic_delay_ms(score):
    """投票曲线的峰。不用整窗 softmax 的期望，避免对称窗把读数拉向 0。"""
    if score is None or score.size == 0 or not np.any(np.isfinite(score)):
        return None
    peak = int(np.argmax(score))
    delay = float(LAGS_MS[peak])
    if 0 < peak < score.size - 1:
        left, center, right = float(score[peak - 1]), float(score[peak]), float(score[peak + 1])
        denom = left - 2.0 * center + right
        if abs(denom) > 1e-12:
            delta = float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
            delay = float(LAGS_MS[peak] + delta)
    return delay


def delay_distribution_loss(score, target_ms, scale):
    """交叉熵把票压到预先放入的时延附近。目标分布的中心是这个时延，不是 0。

    scale 用皮肤幅度的和，不随投票权重变，避免损失把峰拉向时延窗的中心 0。
    """
    logits = score / scale / SOFTMAX_TEMP
    pred = _softmax(logits)
    sigma = 4.0
    target = _softmax(-0.5 * ((LAGS_MS - float(target_ms)) / sigma) ** 2)
    loss = float(-np.sum(target * np.log(pred + 1e-12)))
    grad_score = (pred - target) / (scale * SOFTMAX_TEMP)
    return loss, grad_score, parabolic_delay_ms(score)


def _zero_grads(params):
    return {key: np.zeros_like(value) for key, value in params.items()}


def _stack(token_groups):
    parts = [group for group in token_groups if group is not None]
    if not parts:
        return None
    return {
        "features": np.concatenate([part["features"] for part in parts], axis=0),
        "skin": np.concatenate([part["skin"] for part in parts], axis=0),
        "dphi": np.concatenate([part["dphi"] for part in parts], axis=0),
        "freq": np.concatenate([part["freq"] for part in parts], axis=0),
        "mask": np.concatenate([part["mask"] for part in parts], axis=0),
        "parts": parts,
    }


def vote_delay(token_groups, params):
    stacked = _stack(token_groups)
    if stacked is None or float(np.sum(stacked["mask"])) < 1.0:
        return {"delay_ms": None, "score": None, "alphas": [], "parts": [] if stacked is None else stacked["parts"], "rejected": True}
    score, alpha, _ = _scores(
        stacked["features"], stacked["skin"], stacked["dphi"], stacked["freq"], stacked["mask"], params
    )
    alphas = []
    offset = 0
    for part in stacked["parts"]:
        count = part["mask"].size
        alphas.append(alpha[offset : offset + count])
        offset += count
    return {
        "delay_ms": parabolic_delay_ms(score),
        "score": score,
        "alphas": alphas,
        "parts": stacked["parts"],
        "rejected": False,
    }


def loss_and_grad(token_groups, params, target_ms):
    grads = _zero_grads(params)
    stacked = _stack(token_groups)
    if stacked is None:
        return 100.0, grads, None
    if target_ms is None:
        return float(np.sum(stacked["mask"])), grads, None
    if float(np.sum(stacked["mask"])) < 1.0:
        return 100.0, grads, None
    score, _, cache = _scores(
        stacked["features"], stacked["skin"], stacked["dphi"], stacked["freq"], stacked["mask"], params
    )
    scale = float(np.sum(stacked["skin"] * stacked["mask"])) + 1e-6
    loss, grad_score, delay_ms = delay_distribution_loss(score, target_ms, scale)
    skin = stacked["skin"]
    weighted_grad = cache["basis"] @ grad_score
    cache_for_back = dict(cache)
    # 手工把 skin 乘进 grad，再走 backward 里「grad_alpha = weighted」。
    # 这里改用专用路径，避免和 backward 的假设分叉。
    grad_alpha = weighted_grad * skin
    grad_hidden = grad_alpha * stacked["mask"] * _sigmoid(cache["hidden"])
    grads["w_skip"] += stacked["features"].T @ grad_hidden
    grads["w_attn"] += cache["mixed"].T @ grad_hidden
    grad_mixed = grad_hidden[:, None] * params["w_attn"]
    grad_value = cache["weights"].T @ grad_mixed
    grad_weights = grad_mixed @ cache["value"].T
    grad_logits = np.empty_like(grad_weights)
    mask = stacked["mask"]
    for index in range(grad_weights.shape[0]):
        row = cache["weights"][index]
        upstream = grad_weights[index]
        grad_logits[index] = row * (upstream - np.sum(upstream * row))
    if np.any(mask <= 0.5):
        grad_logits[:, mask <= 0.5] = 0.0
    scale = np.sqrt(HEAD_DIM)
    grad_query = (grad_logits @ cache["key"]) / scale
    grad_key = (grad_logits.T @ cache["query"]) / scale
    grads["Wv"] += stacked["features"].T @ grad_value
    grads["Wq"] += stacked["features"].T @ grad_query
    grads["Wk"] += stacked["features"].T @ grad_key
    return loss, grads, delay_ms


def reconstruct(series, token, alpha):
    values = np.asarray(series, dtype=np.float64)
    values = values - np.mean(values)
    spec = np.fft.rfft(values)
    gate = np.zeros(spec.shape, dtype=np.float64)
    if token is not None and alpha is not None:
        for bin_index, weight in zip(token["index"], alpha):
            gate[int(bin_index)] = float(weight)
    return np.fft.irfft(spec * gate, n=values.size)


def vetoed_frequencies(token):
    if token is None:
        return []
    return [
        round(float(freq), 4)
        for freq, mask, skin in zip(token["freq"], token["mask"], token["skin"])
        if mask <= 0.5 and skin > 0.0
    ]
