"""现稿的损失。近红外互补项不存在，因为这一路没有输入。"""

import torch


EMIT = 32


def zscore(values):
    centered = values - values.mean()
    scale = torch.sqrt((centered * centered).mean()).clamp_min(1e-3)
    return centered / scale


def mix_terms(named_rho):
    """lambda = (1/rho) / sum(1/rho)。named_rho 是 (名字, rho) 列表。"""
    total = sum(1.0 / rho for _name, rho in named_rho)
    return [(name, (1.0 / rho) / total) for name, rho in named_rho]


def attention_term(prob, activity, emit=EMIT):
    """4 个头已经平均过。突变帧少看自己，平稳帧少看突变帧。"""
    length = prob.shape[0]
    begin = max(0, length - emit)
    index = torch.arange(begin, length, device=prob.device)
    query_activity = activity[index]
    hot = query_activity > 1
    calm = ~hot
    penalty = prob.new_zeros(())
    if bool(hot.any()):
        chosen = index[hot]
        penalty = penalty + prob[chosen, chosen].mean()
    if bool(calm.any()):
        jump = (activity > 1).to(prob.dtype)
        if float(jump.sum()) > 0:
            penalty = penalty + (prob[index[calm]] * jump.unsqueeze(0)).sum(dim=-1).mean()
    return penalty


def hop_loss(output, pulse, face, emit=EMIT):
    """每一跳单独加权，再对 batch 取平均。不足 8 帧的项去掉。"""
    wave = output["wave"][:, -emit:]
    correction = output["correction"][:, -emit:]
    state = output["state"][:, -emit:]
    activity = output["activity"]
    face = face[:, -emit:]
    pulse = pulse[:, -emit:]
    attention = output["attention"]
    batch = wave.shape[0]
    total = wave.new_zeros(())
    logs = {"pulse": 0.0, "hold": 0.0, "dark": 0.0, "attn": 0.0}
    counts = {"pulse": 0, "hold": 0, "dark": 0, "attn": 0}
    for item in range(batch):
        parts = []
        visible = face[item] > 0.5
        n_visible = int(visible.sum().item())
        if n_visible >= 8:
            error = zscore(wave[item][visible]) - zscore(pulse[item][visible])
            parts.append(("pulse", error.square().mean(), n_visible / EMIT))
        hidden = ~visible
        n_hidden = int(hidden.sum().item())
        if n_hidden >= 8:
            error = zscore(wave[item][hidden]) - zscore(pulse[item][hidden])
            parts.append(("dark", error.square().mean(), n_hidden / EMIT))
        jumping = visible & (activity[item, -emit:] > 1)
        n_jump = int(jumping.sum().item())
        if n_jump >= 8:
            denominator = state[item].square().sum(dim=-1).mean() + 1e-3
            numerator = correction[item][jumping].square().sum(dim=-1).mean()
            parts.append(("hold", numerator / denominator, n_jump / EMIT))
        parts.append(("attn", attention_term(attention[item], activity[item], emit), 1.0))
        weights = {name: weight for name, weight in mix_terms([(name, rho) for name, _value, rho in parts])}
        mixed = wave.new_zeros(())
        for name, value, _rho in parts:
            mixed = mixed + weights[name] * value
            logs[name] += float(value.detach())
            counts[name] += 1
        total = total + mixed
    scale = max(batch, 1)
    logged = {name: logs[name] / scale for name in logs}
    logged["batches"] = counts
    return total / scale, logged
