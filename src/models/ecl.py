"""ECL model (Zhang et al., MICCAI 2023, https://github.com/zylbuaa/ECL, MIT License) on a timm backbone.
Changes are listed in third_party/ECL/PATCHES.md.
"""
from __future__ import annotations

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_proxies_num(cls_num_list) -> list[int]:
    """Number of proxies per class, as in ECL (more proxies for rarer classes)."""
    ratios = [max(np.array(cls_num_list)) / num for num in cls_num_list]
    out = []
    for r in ratios:
        out.append(1 if r == 1 else int(r // 10) + 2)
    return out


class BalancedProxies(nn.Module):
    def __init__(self, dim: int, proxy_num: int):
        super().__init__()
        self.proxies = nn.Parameter(nn.init.xavier_uniform_(torch.empty(proxy_num, dim), gain=1))

    def forward(self):
        return F.normalize(self.proxies, dim=-1)


class ECLClassifier(nn.Module):
    def __init__(self, backbone: str = "convnext_tiny.fb_in1k", num_classes: int = 8, pretrained: bool = True,
                 feat_dim: int = 128, cls_num_list=None, drop_path: float = 0.0):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path)
        d = self.backbone.num_features
        self.head = nn.Sequential(nn.Linear(d, feat_dim), nn.BatchNorm1d(feat_dim), nn.ReLU(inplace=True),
                                  nn.Linear(feat_dim, feat_dim))
        self.fc = nn.Linear(d, num_classes)
        self.proxy_num_list = get_proxies_num(cls_num_list if cls_num_list is not None else [1] * num_classes)
        self.proxies = BalancedProxies(feat_dim, sum(self.proxy_num_list))
        self.feat_dim = d

    def forward(self, x, x2=None):
        f1 = self.backbone(x)
        out = {"logits": self.fc(f1), "feat": f1}
        if x2 is not None:
            f2 = self.backbone(x2)
            out["z"] = torch.stack([F.normalize(self.head(f1), dim=1), F.normalize(self.head(f2), dim=1)], 1)
        return out

    def head_parameters(self):
        return list(self.head.parameters()) + list(self.fc.parameters())

    def cam_layer(self):
        bb = self.backbone
        return bb.stages[-1] if hasattr(bb, "stages") else bb.layer4
