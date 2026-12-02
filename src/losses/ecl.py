"""ECL losses, adapted from https://github.com/zylbuaa/ECL (models/loss.py), MIT License,
Copyright (c) 2023 zylbuaa. Changes are listed in third_party/ECL/PATCHES.md.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CEWeight(nn.Module):
    """Balanced-weight CE in three stages (e is 1-based):
    e <= E1       plain CE
    E1 < e <= E2  inverse-frequency weights ** ((e - E1) / (E2 - E1))
    e > E2        inverse val-F1 weights ** ((e - E2) / (E - E2))
    """

    def __init__(self, cls_num_list, E1: int, E2: int, E: int):
        super().__init__()
        n = torch.as_tensor(cls_num_list, dtype=torch.float).clamp_min(1)
        w = 1.0 / n
        self.register_buffer("w_freq", w / w.sum() * len(n))
        self.K, self.E1, self.E2, self.E = len(n), E1, E2, E

    def forward(self, x, target, e: int, f1_score=None):
        if e <= self.E1:
            return F.cross_entropy(x, target)
        if e <= self.E2:
            p = (e - self.E1) / max(1, self.E2 - self.E1)
            return F.cross_entropy(x, target, weight=self.w_freq.to(x.device).pow(p).to(x.dtype))
        f1 = torch.as_tensor(f1_score if f1_score is not None else [1.0] * self.K, dtype=torch.float,
                             device=x.device).clamp_min(1e-3)  # clamp: avoid inf when a class has F1=0
        w = 1.0 / f1
        w = w / w.sum() * self.K
        p = (e - self.E2) / max(1, self.E - self.E2)
        return F.cross_entropy(x, target, weight=w.pow(p).to(x.dtype))


class BHP(nn.Module):
    """Balanced hybrid proxy contrastive loss."""

    def __init__(self, cls_num_list, proxy_num_list, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.cls_num_list = list(cls_num_list)
        self.proxy_num_list = list(proxy_num_list)

    def forward(self, proxy, features, targets):
        device = features.device
        batch_size = features.shape[0]
        n_proxy = int(np.array(self.proxy_num_list).sum())
        targets = targets.contiguous().view(-1, 1)
        targets_proxy = torch.cat([torch.full([num, 1], i, dtype=torch.int64)
                                   for i, num in enumerate(self.proxy_num_list)], 0).to(device)
        targets = torch.cat([targets.repeat(2, 1), targets_proxy], dim=0)
        batch_cls_count = torch.eye(len(self.cls_num_list), device=device)[targets].sum(dim=0).squeeze()

        mask = torch.eq(targets, targets.T).float()
        logits_mask = torch.scatter(torch.ones_like(mask), 1,
                                    torch.arange(batch_size * 2 + n_proxy, device=device).view(-1, 1), 0)
        mask = mask * logits_mask

        features = torch.cat(torch.unbind(features, dim=1), dim=0)
        features = torch.cat([features, proxy], dim=0).float()
        logits = features.mm(features.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()

        exp_logits = torch.exp(logits) * logits_mask
        per_ins_weight = batch_cls_count[targets.squeeze(1)].view(1, -1).expand(
            2 * batch_size + n_proxy, 2 * batch_size + n_proxy) - mask
        exp_logits_sum = exp_logits.div(per_ins_weight).sum(dim=1, keepdim=True)
        log_prob = logits - torch.log(exp_logits_sum)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1).clamp_min(1)
        return -mean_log_prob_pos.mean()
