"""Backbone + global average pooling + linear (or cosine) classifier."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class NormedLinear(nn.Module):
    """Cosine classifier for LDAM."""

    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(nn.init.xavier_uniform_(torch.empty(in_f, out_f)))

    def forward(self, x):
        return F.normalize(x, dim=1).mm(F.normalize(self.weight, dim=0))


class GAPClassifier(nn.Module):
    def __init__(self, backbone: str = "convnext_tiny.fb_in1k", num_classes: int = 8, pretrained: bool = True,
                 normed_head: bool = False, drop: float = 0.0, drop_path: float = 0.0):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0,  # pooled features
                                          drop_path_rate=drop_path)
        d = self.backbone.num_features
        self.drop = nn.Dropout(drop)
        self.fc = NormedLinear(d, num_classes) if normed_head else nn.Linear(d, num_classes)
        self.feat_dim = d

    def forward(self, x):
        feat = self.backbone(x)
        return {"logits": self.fc(self.drop(feat)), "feat": feat}

    def head_parameters(self):
        return list(self.fc.parameters())

    def cam_layer(self):
        bb = self.backbone
        if hasattr(bb, "stages"):
            return bb.stages[-1]
        if hasattr(bb, "layer4"):
            return bb.layer4
        return list(bb.children())[-2]
