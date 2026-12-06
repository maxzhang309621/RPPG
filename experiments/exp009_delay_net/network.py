"""前额一条因果卷积，脸颊另一条。两条不共享参数，波形不做平均。

多条位置轨迹只用来形成延迟曲线，后面不接一致性损失。
背景只做否决：带内同样强的周期不写进峰时刻。
读出是前额峰相对脸颊峰的毫秒数，不拉向 0，也不换算成心率。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LAGS_MS = np.arange(-40.0, 41.0, 1.0)
TEMP = 0.35
BAND = (0.7, 3.0)
EDGE_MS = 35.0


class CausalRegion(nn.Module):
    """一条因果卷积。输入是该区某个位置自己的原始 RGB，不是整脸色度。"""

    def __init__(self):
        super().__init__()
        self.kernel = 7
        self.dilation = 2
        self.conv = nn.Conv1d(3, 1, self.kernel, dilation=self.dilation)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, rgb):
        """rgb 是 (N, 3, T)。输出 (N, T)。

        残差是三通道的不加权平均。卷积初值是 0，一开始读到的就是这条原始轨迹的时延。
        权重为 0 时梯度进得去，训练只改这条卷积，不把时延拉向 0。
        """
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
        fore = self._run_region(self.forehead, fore_rgb)
        cheek = self._run_region(self.cheek, cheek_rgb)
        return fore, cheek

    def _run_region(self, layer, rgb):
        batch, positions, length, _channels = rgb.shape
        flat = self._norm(rgb).reshape(batch * positions, length, 3).permute(0, 2, 1)
        wave = layer(flat)
        return wave.reshape(batch, positions, length)

    @staticmethod
    def _norm(rgb):
        centered = rgb - rgb.mean(dim=2, keepdim=True)
        scale = centered.std(dim=2, keepdim=True).clamp_min(1e-3)
        return centered / scale


def _veto_keep(power_b, power_skin, freqs):
    """背景带内最强的一格若又尖又不少于皮肤，这一格不进入延迟曲线。"""
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    keep = band.clone()
    indexes = torch.where(band)[0]
    if indexes.numel() == 0:
        return keep
    local = power_b[indexes]
    peak_at = indexes[int(torch.argmax(local))]
    median = torch.median(local)
    strong = power_b[peak_at] >= 4.0 * median
    as_strong_as_skin = power_b[peak_at] >= power_skin[peak_at]
    if bool(strong and as_strong_as_skin):
        step = freqs[1] - freqs[0] if freqs.numel() > 1 else torch.tensor(1.0, device=freqs.device)
        neighbors = (freqs - freqs[peak_at]).abs() <= step + 1e-6
        keep = keep & ~neighbors
    return keep


def lag_score(fore, cheek, background, valid_fore, valid_cheek, valid_bg):
    """位置对的交叉谱加到候选毫秒上。不把前额和脸颊的波形平均，也不要求各位置一致。

    fore、cheek、background 都是 (P, T)。valid_* 是 (P,) 的 0/1。
    """
    length = fore.shape[-1]
    fore = fore - fore.mean(dim=-1, keepdim=True)
    cheek = cheek - cheek.mean(dim=-1, keepdim=True)
    background = background - background.mean(dim=-1, keepdim=True)
    spec_f = torch.fft.rfft(fore, dim=-1)
    spec_c = torch.fft.rfft(cheek, dim=-1)
    spec_b = torch.fft.rfft(background, dim=-1)
    freqs = torch.fft.rfftfreq(length, d=1.0 / 30.0).to(fore.device)
    skin_f = spec_f.abs().masked_fill(valid_fore.view(-1, 1) < 0.5, 0.0)
    skin_c = spec_c.abs().masked_fill(valid_cheek.view(-1, 1) < 0.5, 0.0)
    bg_power = spec_b.abs().masked_fill(valid_bg.view(-1, 1) < 0.5, 0.0).amax(dim=0)
    counted_f = valid_fore.sum().clamp_min(1.0)
    counted_c = valid_cheek.sum().clamp_min(1.0)
    power_skin = torch.minimum(skin_f.sum(dim=0) / counted_f, skin_c.sum(dim=0) / counted_c)
    keep = _veto_keep(bg_power, power_skin, freqs)
    cross = spec_c[:, None, :] * torch.conj(spec_f[None, :, :])
    pair = (valid_cheek.view(-1, 1) * valid_fore.view(1, -1)).unsqueeze(-1)
    cross = cross * pair * keep.view(1, 1, -1)
    lags = torch.as_tensor(LAGS_MS, dtype=fore.dtype, device=fore.device) / 1000.0
    phase = -2.0 * np.pi * freqs.view(-1, 1) * lags.view(1, -1)
    score = torch.real(cross[:, :, :, None] * torch.exp(1j * phase).view(1, 1, -1, phase.shape[-1]))
    return score.sum(dim=(0, 1, 2))


def delay_distribution_loss(score, target_ms):
    """交叉熵的中心是这段自己的窗内时延，不是 0。"""
    flat = score - score.mean()
    scale = flat.detach().std().clamp_min(1e-6)
    pred = torch.softmax((flat / scale) / TEMP, dim=0)
    lags = torch.as_tensor(LAGS_MS, dtype=score.dtype, device=score.device)
    center = -0.5 * ((lags - float(target_ms)) / 4.0) ** 2
    target = torch.softmax(center, dim=0)
    return -(target * torch.log(pred + 1e-12)).sum()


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
