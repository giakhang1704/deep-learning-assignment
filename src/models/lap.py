"""Lesion-attentive pooling (LAP).

Stage-3 features and upsampled stage-4 features are concatenated; a 1x1-conv head scores each location
and a softmax over locations gives the attention map A. The classifier sees sum_p A_p F_p, so A is the
map supervised by the focus loss.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class LAPClassifier(nn.Module):
    def __init__(self, backbone: str = "convnext_tiny.fb_in1k", num_classes: int = 8, pretrained: bool = True,
                 hidden: int = 128, use_stage3: bool = True, drop: float = 0.0, drop_path: float = 0.0):
        super().__init__()
        idx = (2, 3) if use_stage3 else (3,)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=idx,
                                          drop_path_rate=drop_path)
        ch = self.backbone.feature_info.channels()
        self.use_stage3 = use_stage3
        c = sum(ch)
        self.att = nn.Sequential(nn.Conv2d(c, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 1, 1))
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(c, num_classes)
        self.feat_dim = c

    def features(self, x):
        feats = self.backbone(x)
        if self.use_stage3:
            f3, f4 = feats
            f4 = F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
            return torch.cat([f3, f4], 1)
        return feats[0]

    def forward(self, x):
        f = self.features(x)                                   # B x C x h x w
        b, c, h, w = f.shape
        a = self.att(f).flatten(1).softmax(1)                  # B x hw, sums to 1
        pooled = torch.einsum("bp,bcp->bc", a, f.flatten(2))   # attention-weighted sum, replaces GAP
        logits = self.fc(self.drop(pooled))
        return {"logits": logits, "att": a.view(b, 1, h, w), "feat": pooled}

    def head_parameters(self):
        return list(self.att.parameters()) + list(self.fc.parameters())

    def cam_layer(self):
        """Last backbone stage, for Grad-CAM."""
        mods = dict(self.backbone.named_children())
        for name in ["stages_3", "stages.3", "layer4"]:
            if name in mods:
                return mods[name]
        return list(self.backbone.children())[-1]
