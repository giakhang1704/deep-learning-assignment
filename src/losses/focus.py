"""Rarity-weighted focus loss.

L = w_y * sum_p A_p (1 - M_p), the attention mass outside the dilated lesion mask, with
    w_c = n_c^-gamma / ((1/N) sum_k n_k n_k^-gamma)
so the mean weight over training images is 1. gamma = 0 gives uniform weights (Yan et al., 2019).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def rarity_weights(counts, gamma: float) -> torch.Tensor:
    n = torch.as_tensor(counts, dtype=torch.float).clamp_min(1)
    w = n.pow(-gamma)
    return w / ((n * w).sum() / n.sum())


def prepare_mask(mask: torch.Tensor, out_hw, dilate_cells: float = 1.0, mode: str = "nearest") -> torch.Tensor:
    """Dilate a B x 1 x H x W mask by `dilate_cells` attention cells and resize it to the attention grid.
    mode='nearest' keeps it binary, 'area' gives a soft mask.
    """
    H, W = mask.shape[-2:]
    h, w = out_hw
    cell = max(H / h, W / w)
    r = int(math.ceil(dilate_cells * cell))
    if r > 0:
        mask = F.max_pool2d(mask, kernel_size=2 * r + 1, stride=1, padding=r)
    if mode == "nearest":
        return F.interpolate(mask, size=(h, w), mode="nearest")
    if mode == "area":
        return F.adaptive_avg_pool2d(mask, (h, w))
    raise ValueError(mode)


def focus_loss(att: torch.Tensor, mask_small: torch.Tensor, y: torch.Tensor, w: torch.Tensor,
               valid: torch.Tensor | None = None) -> torch.Tensor:
    """att, mask_small: B x 1 x h x w; valid: B bool. Weighted mean over valid samples (0 if none)."""
    outside = (att * (1 - mask_small)).flatten(1).sum(1)
    per = w.to(att.device)[y] * outside
    if valid is not None:
        valid = valid.to(att.device).float()
        return (per * valid).sum() / valid.sum().clamp_min(1.0)
    return per.mean()


def energy_in_mask(saliency: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Share of a non-negative saliency map inside the mask."""
    if saliency.shape[-2:] != mask.shape[-2:]:
        saliency = F.interpolate(saliency, size=mask.shape[-2:], mode="bilinear", align_corners=False)
    saliency = saliency.clamp_min(0)
    tot = saliency.flatten(1).sum(1).clamp_min(1e-12)
    return (saliency * mask).flatten(1).sum(1) / tot
