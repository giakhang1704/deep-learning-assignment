"""Classification losses (all take raw logits).

ce     cross-entropy
wce    class-balanced CE, effective number of samples (Cui et al., 2019)
focal  focal loss (Lin et al., 2017)
ldam   LDAM with deferred re-weighting (Cao et al., 2019), used with a cosine head
bs     balanced softmax (Ren et al., 2020)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def cb_weights(counts, beta: float = 0.9999) -> torch.Tensor:
    counts = torch.as_tensor(counts, dtype=torch.float)
    eff = (1.0 - torch.pow(beta, counts)) / (1.0 - beta)
    w = 1.0 / eff
    return w / w.sum() * len(counts)


class CE(nn.Module):
    def forward(self, logits, y, **_):
        return F.cross_entropy(logits, y)


class WeightedCE(nn.Module):
    def __init__(self, counts, beta=0.9999):
        super().__init__()
        self.register_buffer("w", cb_weights(counts, beta))

    def forward(self, logits, y, **_):
        return F.cross_entropy(logits, y, weight=self.w.to(logits.dtype))


class Focal(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, y, **_):
        logp = F.log_softmax(logits.float(), 1).gather(1, y[:, None]).squeeze(1)
        return (-(1 - logp.exp()) ** self.gamma * logp).mean()


class BalancedSoftmax(nn.Module):
    def __init__(self, counts):
        super().__init__()
        self.register_buffer("log_prior", torch.log(torch.as_tensor(counts, dtype=torch.float).clamp_min(1)))

    def forward(self, logits, y, **_):
        return F.cross_entropy(logits.float() + self.log_prior, y)


class LDAM(nn.Module):
    """LDAM; from drw_epoch on, class-balanced weights (beta = 0.9999) are applied."""

    def __init__(self, counts, max_m: float = 0.5, s: float = 30.0, drw_epoch: int | None = None, beta=0.9999):
        super().__init__()
        m = 1.0 / np.sqrt(np.sqrt(np.asarray(counts, float).clip(min=1)))
        m = m * (max_m / m.max())
        self.register_buffer("m", torch.tensor(m, dtype=torch.float))
        self.register_buffer("w", cb_weights(counts, beta))
        self.s, self.drw_epoch = s, drw_epoch

    def forward(self, logits, y, epoch: int | None = None, **_):
        logits = logits.float()
        margin = torch.zeros_like(logits).scatter_(1, y[:, None], self.m[y][:, None])
        w = self.w if (self.drw_epoch is not None and epoch is not None and epoch >= self.drw_epoch) else None
        return F.cross_entropy(self.s * (logits - margin), y, weight=w)


def build_cls_loss(cfg: dict, counts) -> nn.Module:
    lc = cfg["loss"]
    name = lc.get("cls", "ce")
    if name == "ce":
        return CE()
    if name == "wce":
        return WeightedCE(counts, lc.get("cb_beta", 0.9999))
    if name == "focal":
        return Focal(lc.get("focal_gamma", 2.0))
    if name == "bs":
        return BalancedSoftmax(counts)
    if name == "ldam":
        epochs = cfg["train"]["epochs"]
        drw = lc.get("drw_frac", 0.8)
        return LDAM(counts, lc.get("ldam_max_m", 0.5), lc.get("ldam_s", 30.0),
                    drw_epoch=int(round(drw * epochs)) if drw is not None else None)
    raise ValueError(f"unknown loss.cls {name}")
