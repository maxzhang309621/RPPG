"""现稿主干，只开 RGB。

16 个二维旋转合成 32 维状态。转移只用上一帧已经写在状态里的频率，
不读当前帧。注意力在转移之后：查询是预测状态，键和值才看图像。
近红外这一路不建参数、不接收输入。雷达不出现。
"""

import math

import torch
from torch import nn
import torch.nn.functional as F


WIDTH = 32
HEADS = 4
HEAD_DIM = 8
BLOCKS = 16
TOKENS = 64
FS = 30.0
OMEGA_MIN = 0.75
OMEGA_MAX = 3.0
RHO_MIN = 0.995
DOM_CLIP = 0.002


def initial_omega(device=None, dtype=None):
    """0.75–3 Hz 上 16 个均匀初值。k 从 0 计。"""
    k = torch.arange(BLOCKS, device=device, dtype=dtype)
    return OMEGA_MIN + (OMEGA_MAX - OMEGA_MIN) * (k + 0.5) / BLOCKS


def background_activity(luminance):
    """脸框外亮度已经除以 255，形状 (B, T)。

    一阶差分、绝对值、核长 9 的因果滑动平均，再除以本序列最老 64 帧
    绝对差分的中位数。中位数低于 1e-3 时按 1e-3。
    """
    diff = torch.zeros_like(luminance)
    diff[:, 1:] = luminance[:, 1:] - luminance[:, :-1]
    absolute = diff.abs()
    kernel = torch.ones(1, 1, 9, device=luminance.device, dtype=luminance.dtype) / 9.0
    smooth = F.conv1d(F.pad(absolute.unsqueeze(1), (8, 0)), kernel).squeeze(1)
    oldest = absolute[:, : min(64, absolute.shape[1])]
    ordered = oldest.sort(dim=1).values
    count = ordered.shape[1]
    if count % 2 == 1:
        median = ordered[:, count // 2]
    else:
        median = 0.5 * (ordered[:, count // 2 - 1] + ordered[:, count // 2])
    median = median.clamp_min(1e-3)
    return smooth / median.unsqueeze(1)


def _linear(in_dim, out_dim):
    layer = nn.Linear(in_dim, out_dim, bias=False)
    nn.init.xavier_uniform_(layer.weight)
    return layer


def _heads(tensor):
    shape = tensor.shape[:-1] + (HEADS, HEAD_DIM)
    return tensor.reshape(shape)


class SpatialStem(nn.Module):
    """逐帧 64×64，3→16→32→32，步长都是 2。32 维是第三层卷积的通道。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, stride=2, padding=1)

    def forward(self, frames):
        batch, time, channels, height, width = frames.shape
        flat = frames.reshape(batch * time, channels, height, width)
        hidden = F.gelu(self.conv1(flat))
        hidden = F.gelu(self.conv2(hidden))
        tokens = self.conv3(hidden)
        tokens = tokens.reshape(batch, time, WIDTH, TOKENS).permute(0, 1, 3, 2)
        return tokens.contiguous()


class SpatialAttention(nn.Module):
    """一个查询，64 个块做键和值。不加原始块的残差。"""

    def __init__(self):
        super().__init__()
        self.wq = _linear(WIDTH, WIDTH)
        self.wk = _linear(WIDTH, WIDTH)
        self.wv = _linear(WIDTH, WIDTH)
        self.wo = _linear(WIDTH, WIDTH)

    def project_tokens(self, tokens):
        return _heads(self.wk(tokens)), _heads(self.wv(tokens))

    def forward(self, z_pred, keys, values):
        query = _heads(self.wq(z_pred))
        scores = torch.einsum("bhd,bnhd->bhn", query, keys) / math.sqrt(HEAD_DIM)
        prob = torch.softmax(scores, dim=-1)
        mixed = torch.einsum("bhn,bnhd->bhd", prob, values)
        return self.wo(mixed.reshape(mixed.shape[0], WIDTH))


class TemporalAttention(nn.Module):
    """查询仍是预测状态。只看过去帧，背景跳动从分数里减去。"""

    def __init__(self):
        super().__init__()
        self.wq = _linear(WIDTH, WIDTH)
        self.wk = _linear(WIDTH, WIDTH)
        self.wv = _linear(WIDTH, WIDTH)
        self.wo = _linear(WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.fc1 = _linear(WIDTH, WIDTH * 2)
        self.fc2 = _linear(WIDTH * 2, WIDTH)
        self.lam = nn.Parameter(torch.zeros(()))

    def forward(self, z_pred, past, activity):
        query = _heads(self.wq(z_pred))
        keys = _heads(self.wk(past))
        values = _heads(self.wv(past))
        scores = torch.einsum("bhd,bnhd->bhn", query, keys) / math.sqrt(HEAD_DIM)
        scores = scores - F.softplus(self.lam) * activity.unsqueeze(1)
        prob = torch.softmax(scores, dim=-1)
        mixed = torch.einsum("bhn,bnhd->bhd", prob, values)
        summary = self.wo(mixed.reshape(mixed.shape[0], WIDTH))
        updated = summary + self.fc2(F.gelu(self.fc1(self.norm(summary))))
        return updated, prob.mean(dim=1)


class Correction(nn.Module):
    """去掉与上一帧光照方向平行的新息，再写入校正。没有近红外支路。

    limit 为 None 时就是现稿：模长只由 alpha 和写入矩阵决定。
    设了 limit 时，在这条公式之后把校正缩到该模长以内，方向不变。
    """

    def __init__(self, limit=None):
        super().__init__()
        self.map = _linear(WIDTH, WIDTH)
        self.write = _linear(WIDTH, WIDTH)
        nn.init.eye_(self.map.weight)
        nn.init.eye_(self.write.weight)
        self.w1 = nn.Parameter(torch.zeros(()))
        self.w2 = nn.Parameter(torch.zeros(()))
        self.w0 = nn.Parameter(torch.zeros(()))
        self.limit = limit

    def forward(self, z_pred, attended, light, activity):
        predicted = self.map(z_pred)
        innovation = attended - predicted
        numerator = (light * innovation).sum(dim=-1, keepdim=True)
        denominator = light.square().sum(dim=-1, keepdim=True) + 1e-3
        removed = innovation - numerator / denominator * light
        absorb = torch.sigmoid(activity.unsqueeze(-1) - 1.0)
        light_next = 0.9 * light + 0.1 * absorb * innovation
        ratio = removed.norm(dim=-1) / (predicted.norm(dim=-1) + 1e-3)
        alpha = torch.sigmoid(self.w1 * (1.0 - activity) + self.w2 * (1.0 - ratio) + self.w0)
        correction = alpha.unsqueeze(-1) * self.write(removed)
        if self.limit is not None:
            norm = correction.norm(dim=-1, keepdim=True).clamp_min(1e-3)
            correction = correction * (self.limit / norm).clamp(max=1.0)
        return correction, light_next, alpha


class RGBRotation(nn.Module):
    """按现稿的顺序走完每一帧。状态在序列开头为 0，频率用设计初值。"""

    def __init__(self, correction_limit=None):
        super().__init__()
        self.stem = SpatialStem()
        self.spatial = SpatialAttention()
        self.temporal = TemporalAttention()
        self.correction = Correction(limit=correction_limit)
        self.readout = _linear(WIDTH, 1)
        nn.init.normal_(self.readout.weight, std=0.01)
        self.phi = nn.Parameter(torch.zeros(BLOCKS))
        self.eta = nn.Parameter(torch.full((BLOCKS,), 0.01))
        self.register_buffer("omega0", initial_omega(), persistent=False)

    def rho(self):
        return RHO_MIN + (1.0 - RHO_MIN) * torch.sigmoid(self.phi)

    def rotate(self, state, omega):
        theta = (2.0 * math.pi) * omega / FS
        cosine = torch.cos(theta)
        sine = torch.sin(theta)
        scale = self.rho()
        horizontal = state[..., 0]
        vertical = state[..., 1]
        turned_h = scale * (cosine * horizontal - sine * vertical)
        turned_v = scale * (sine * horizontal + cosine * vertical)
        return torch.stack((turned_h, turned_v), dim=-1)

    def step_frequency(self, omega, previous, correction):
        delta = correction.view(correction.shape[0], BLOCKS, 2)
        horizontal = previous[..., 0]
        vertical = previous[..., 1]
        tangent = (-vertical) * delta[..., 0] + horizontal * delta[..., 1]
        denominator = horizontal.square() + vertical.square() + 1e-3
        raw = self.eta * tangent / denominator
        clipped = raw.clamp(-DOM_CLIP, DOM_CLIP)
        updated = (omega + clipped).clamp(OMEGA_MIN, OMEGA_MAX)
        return updated, raw

    def forward(self, frames, luminance, face_ok, store_attention=False):
        tokens = self.stem(frames)
        activity = background_activity(luminance)
        keys, values = self.spatial.project_tokens(tokens)
        batch, time, _, _ = tokens.shape
        state = frames.new_zeros(batch, BLOCKS, 2)
        omega = self.omega0.to(dtype=frames.dtype).expand(batch, -1)
        light = frames.new_zeros(batch, WIDTH)
        waves = []
        predictions = []
        corrections = []
        states = []
        alphas = []
        frequencies = []
        attentions = []
        seen = []
        bank = None
        use_buffer = not torch.is_grad_enabled()
        clip_hits = frames.new_zeros(())
        raw_abs = frames.new_zeros(())
        for index in range(time):
            predicted = self.rotate(state, omega)
            flat_pred = predicted.reshape(batch, WIDTH)
            spatial = self.spatial(flat_pred, keys[:, index], values[:, index])
            if use_buffer:
                if bank is None:
                    bank = spatial.new_zeros(batch, time, WIDTH)
                bank[:, index] = spatial
                past = bank[:, : index + 1]
            else:
                seen.append(spatial.unsqueeze(1))
                past = seen[0] if index == 0 else torch.cat(seen, dim=1)
            attended, probs = self.temporal(flat_pred, past, activity[:, : index + 1])
            correction, light, alpha = self.correction(
                flat_pred, attended, light, activity[:, index]
            )
            correction = correction * face_ok[:, index].unsqueeze(-1).to(correction.dtype)
            new_omega, raw = self.step_frequency(omega, state, correction)
            state = predicted + correction.view(batch, BLOCKS, 2)
            omega = new_omega
            waves.append(self.readout(state.reshape(batch, WIDTH)).squeeze(-1))
            predictions.append(flat_pred)
            corrections.append(correction)
            states.append(state.reshape(batch, WIDTH))
            alphas.append(alpha)
            frequencies.append(omega.detach())
            if store_attention:
                attentions.append(probs)
            detached = raw.detach()
            clip_hits = clip_hits + (detached.abs() > DOM_CLIP).to(detached.dtype).sum()
            raw_abs = raw_abs + detached.abs().sum()
        output = {
            "wave": torch.stack(waves, dim=1),
            "predicted": torch.stack(predictions, dim=1),
            "correction": torch.stack(corrections, dim=1),
            "state": torch.stack(states, dim=1),
            "alpha": torch.stack(alphas, dim=1),
            "activity": activity,
            "omega": torch.stack(frequencies, dim=1),
            "clip_hits": clip_hits,
            "raw_abs": raw_abs,
            "frequency_count": batch * time * BLOCKS,
        }
        if store_attention:
            rows = [F.pad(probs, (0, time - probs.shape[-1])) for probs in attentions]
            output["attention"] = torch.stack(rows, dim=1)
        return output
