"""前额、脸颊两条因果卷积。时延分布给两条脉搏加权，融成一条波形。

各位置先各自卷积，交叉谱在平均之前就写成时延分布。
分布 p(τ) 给前额的每个候选时移加权，再和脸颊相加。τ 不换算成 bpm。
背景是软增益，带内没有一格被打成 0。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LAGS_MS = np.arange(-40.0, 41.0, 1.0)
TEMP = 0.35
BAND = (0.7, 3.0)
EDGE_MS = 35.0
FS = 30.0
GAIN_FLOOR = 0.05


class CausalRegion(nn.Module):
    """一条因果卷积。输入是该区某个位置自己的原始 RGB。"""

    def __init__(self):
        super().__init__()
        self.kernel = 7
        self.dilation = 2
        self.conv = nn.Conv1d(3, 1, self.kernel, dilation=self.dilation)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, rgb):
        """rgb 是 (N, 3, T)。输出 (N, T)。卷积初值是 0，残差是三通道不加权平均。"""
        residual = rgb.mean(dim=1, keepdim=True)
        pad = (self.kernel - 1) * self.dilation
        delta = self.conv(F.pad(rgb, (pad, 0)))
        return (residual + delta).squeeze(1)


class DelayNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.forehead = CausalRegion()
        self.cheek = CausalRegion()

    def waveforms(self, fore_rgb, cheek_rgb):
        """fore_rgb、cheek_rgb 是 (B, P, T, 3)。各位置分开过自己那条卷积。"""
        return self._run_region(self.forehead, fore_rgb), self._run_region(self.cheek, cheek_rgb)

    def _run_region(self, layer, rgb):
        batch, positions, length, _channels = rgb.shape
        flat = self._norm(rgb).reshape(batch * positions, length, 3).permute(0, 2, 1)
        return layer(flat).reshape(batch, positions, length)

    def fuse(self, fore_rgb, cheek_rgb, background, valid_fore, valid_cheek, valid_bg):
        """返回融合波形 (T,)、时延分数 (L,)、时延分布 (L,)。分布留在融合里。"""
        fore, cheek = self.waveforms(fore_rgb, cheek_rgb)
        return fuse_positions(fore[0], cheek[0], background, valid_fore, valid_cheek, valid_bg)

    @staticmethod
    def _norm(rgb):
        centered = rgb - rgb.mean(dim=2, keepdim=True)
        scale = centered.std(dim=2, keepdim=True).clamp_min(1e-3)
        return centered / scale


def background_gain(power_b, power_skin, freqs):
    """带内软增益 1/(1+(背景/皮肤)^6)，最低 0.05，再保证最强一格至少 0.35。不把格子打成 0。"""
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    ratio = power_b / power_skin.clamp_min(1e-6)
    soft = 1.0 / (1.0 + ratio.clamp_min(0.0).pow(6))
    soft = soft.clamp(GAIN_FLOOR, 1.0)
    in_band = torch.where(band, soft, torch.zeros_like(soft))
    peak = torch.amax(in_band)
    scale = torch.where(peak < 0.35, 0.35 / peak.clamp_min(1e-6), torch.ones_like(peak))
    softened = soft * scale
    return torch.where(band, softened, torch.zeros_like(softened))


def lag_score(fore, cheek, background, valid_fore, valid_cheek, valid_bg):
    """位置对的交叉谱加到候选毫秒上。调用时前额和脸颊还没有被平均。"""
    length = fore.shape[-1]
    fore = fore - fore.mean(dim=-1, keepdim=True)
    cheek = cheek - cheek.mean(dim=-1, keepdim=True)
    background = background - background.mean(dim=-1, keepdim=True)
    spec_f = torch.fft.rfft(fore, dim=-1)
    spec_c = torch.fft.rfft(cheek, dim=-1)
    spec_b = torch.fft.rfft(background, dim=-1)
    freqs = torch.fft.rfftfreq(length, d=1.0 / FS).to(fore.device)
    skin_f = spec_f.abs().masked_fill(valid_fore.view(-1, 1) < 0.5, 0.0)
    skin_c = spec_c.abs().masked_fill(valid_cheek.view(-1, 1) < 0.5, 0.0)
    bg_power = spec_b.abs().masked_fill(valid_bg.view(-1, 1) < 0.5, 0.0).amax(dim=0)
    counted_f = valid_fore.sum().clamp_min(1.0)
    counted_c = valid_cheek.sum().clamp_min(1.0)
    power_skin = torch.minimum(skin_f.sum(dim=0) / counted_f, skin_c.sum(dim=0) / counted_c)
    gain = background_gain(bg_power, power_skin, freqs)
    cross = spec_c[:, None, :] * torch.conj(spec_f[None, :, :])
    pair = (valid_cheek.view(-1, 1) * valid_fore.view(1, -1)).unsqueeze(-1)
    cross = cross * pair * gain.view(1, 1, -1)
    lags = torch.as_tensor(LAGS_MS, dtype=fore.dtype, device=fore.device) / 1000.0
    phase = -2.0 * np.pi * freqs.view(-1, 1) * lags.view(1, -1)
    score = torch.real(cross[:, :, :, None] * torch.exp(1j * phase).view(1, 1, -1, phase.shape[-1]))
    return score.sum(dim=(0, 1, 2))


def delay_weights(score):
    """和交叉熵用的是同一个分布。它就是融合时的权重。"""
    flat = score - score.mean()
    scale = flat.detach().std().clamp_min(1e-6)
    return torch.softmax((flat / scale) / TEMP, dim=0)


def delay_distribution_loss(score, target_ms):
    """交叉熵的中心是这段自己的窗内时延，不是 0。"""
    pred = delay_weights(score)
    lags = torch.as_tensor(LAGS_MS, dtype=score.dtype, device=score.device)
    center = -0.5 * ((lags - float(target_ms)) / 4.0) ** 2
    target = torch.softmax(center, dim=0)
    return -(target * torch.log(pred + 1e-12)).sum()


def soft_align(wave, weights):
    """wave 是 (P, T)。weights 是 p(τ)。正的 τ 表示前额更晚，向前取样把它拉回脸颊。"""
    positions, length = wave.shape
    lags = torch.as_tensor(LAGS_MS, dtype=wave.dtype, device=wave.device) * (FS / 1000.0)
    time = torch.arange(length, device=wave.device, dtype=wave.dtype)
    pos = (time.unsqueeze(0) + lags.unsqueeze(1)).clamp(0, length - 1)
    left = pos.floor().long()
    right = (left + 1).clamp(max=length - 1)
    frac = (pos - left.to(wave.dtype)).unsqueeze(0)
    base = wave.unsqueeze(1).expand(-1, lags.shape[0], -1)
    left_i = left.unsqueeze(0).expand(positions, -1, -1)
    right_i = right.unsqueeze(0).expand(positions, -1, -1)
    sampled = torch.gather(base, 2, left_i) * (1.0 - frac) + torch.gather(base, 2, right_i) * frac
    return (sampled * weights.view(1, -1, 1)).sum(dim=1)


def _masked_mean(wave, valid):
    mask = (valid > 0.5).to(dtype=wave.dtype).view(-1, 1)
    return (wave * mask).sum(dim=0) / mask.sum().clamp_min(1.0)


def _unit(wave):
    centered = wave - wave.mean()
    return centered / centered.std().clamp_min(1e-3)


def fuse_positions(fore, cheek, background, valid_fore, valid_cheek, valid_bg):
    """p(τ) 加权前额的各个时移，再和脸颊相加。分布不从这条波形里拿掉。"""
    score = lag_score(fore, cheek, background, valid_fore, valid_cheek, valid_bg)
    weights = delay_weights(score)
    aligned = soft_align(fore - fore.mean(dim=-1, keepdim=True), weights)
    fused = _unit(_masked_mean(aligned, valid_fore)) + _unit(_masked_mean(cheek, valid_cheek))
    return fused, score, weights


def parabolic_delay_ms(score):
    """延迟曲线的峰。整段一样高，或峰在 ±40 ms 端点上，都不报数。"""
    values = np.asarray(score, dtype=np.float64).reshape(-1)
    if values.size != LAGS_MS.size or not np.any(np.isfinite(values)):
        return None
    if float(np.nanmax(values) - np.nanmin(values)) <= 1e-12:
        return None
    peak = int(np.nanargmax(values))
    if peak <= 0 or peak >= values.size - 1:
        return None
    left, center, right = float(values[peak - 1]), float(values[peak]), float(values[peak + 1])
    delay = float(LAGS_MS[peak])
    denom = left - 2.0 * center + right
    if abs(denom) > 1e-12:
        delta = float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
        delay = float(LAGS_MS[peak] + delta)
    if abs(abs(delay) - 40.0) <= 1e-6:
        return None
    return delay


def delay_ok(delay_ms):
    if delay_ms is None or not np.isfinite(delay_ms):
        return False
    value = float(delay_ms)
    return abs(value) >= 2.0 and abs(value) < EDGE_MS


def read_delay_ms(score):
    delay = parabolic_delay_ms(score)
    if not delay_ok(delay):
        return None
    return float(delay)
