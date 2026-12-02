"""Attention baselines for the architecture ablation.

CBAMPoolClassifier: CBAM (Woo et al., 2018) on the same stage-3/4 features as LAP, then GAP.
ARLClassifier: attention residual learning (Zhang et al., IEEE TMI 2019) in every ConvNeXt block,
    y = x + F(x) + alpha * softmax_HW(F(x)) * x
with a spatial softmax per channel (Eq. 4) and one learnable alpha per block initialised to 0.001.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.gap import GAPClassifier
from src.models.lap import LAPClassifier


class CBAM(nn.Module):
    def __init__(self, c: int, reduction: int = 16, kernel: int = 7):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(c, c // reduction, 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(c // reduction, c, 1))
        self.spatial = nn.Conv2d(2, 1, kernel, padding=kernel // 2)

    def forward(self, x):
        ca = torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return x * sa, sa


class CBAMPoolClassifier(LAPClassifier):
    """LAP features, CBAM + GAP instead of attention pooling."""

    def __init__(self, backbone="convnext_tiny.fb_in1k", num_classes=8, pretrained=True, use_stage3=True,
                 reduction=16, drop=0.0, drop_path=0.0):
        super().__init__(backbone, num_classes, pretrained, hidden=8, use_stage3=use_stage3, drop=drop,
                         drop_path=drop_path)
        del self.att
        self.cbam = CBAM(self.feat_dim, reduction)

    def forward(self, x):
        f, sa = self.cbam(self.features(x))
        pooled = f.mean((2, 3))
        b, _, h, w = sa.shape
        att = sa.flatten(1)
        att = att / att.sum(1, keepdim=True).clamp_min(1e-8)  # normalised spatial map (analysis only)
        return {"logits": self.fc(self.drop(pooled)), "att": att.view(b, 1, h, w), "feat": pooled}

    def head_parameters(self):
        return list(self.cbam.parameters()) + list(self.fc.parameters())


class ARLWrap(nn.Module):
    """Adds the ARL attention term to a residual block."""

    def __init__(self, block: nn.Module, alpha: float, learnable: bool = True):
        super().__init__()
        self.block = block
        a = torch.tensor(float(alpha))
        if learnable:
            self.alpha = nn.Parameter(a)
        else:
            self.register_buffer("alpha", a)

    def forward(self, x):
        out = self.block(x)
        if out.shape != x.shape:  # not an identity-shortcut block: leave unchanged
            return out
        f = out - x                                                   # residual mapping F(x)
        att = torch.softmax(f.flatten(2).float(), dim=-1).view_as(f)  # spatial softmax per channel (Eq. 4)
        return out + self.alpha * att.to(x.dtype) * x


class ARLClassifier(GAPClassifier):
    def __init__(self, backbone="convnext_tiny.fb_in1k", num_classes=8, pretrained=True, alpha=0.001,
                 learnable_alpha=True, stages=(0, 1, 2, 3), drop=0.0, drop_path=0.0):
        super().__init__(backbone, num_classes, pretrained, drop=drop, drop_path=drop_path)
        n = 0
        for s in stages:
            blocks = self.backbone.stages[s].blocks
            for i in range(len(blocks)):
                blocks[i] = ARLWrap(blocks[i], alpha, learnable_alpha)
                n += 1
        self.n_arl_blocks = n

    def alphas(self):
        return [float(m.alpha) for m in self.modules() if isinstance(m, ARLWrap)]
