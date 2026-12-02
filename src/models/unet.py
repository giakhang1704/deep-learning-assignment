"""U-Net with a timm ResNet-18 encoder, used to predict lesion pseudo-masks."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNet(nn.Module):
    def __init__(self, encoder: str = "resnet18.a1_in1k", pretrained: bool = True):
        super().__init__()
        self.enc = timm.create_model(encoder, pretrained=pretrained, features_only=True)
        ch = self.enc.feature_info.channels()  # strides 2,4,8,16,32
        dec = [256, 128, 64, 32]
        self.ups = nn.ModuleList()
        cin = ch[-1]
        for skip, cout in zip(reversed(ch[:-1]), dec):
            self.ups.append(_Up(cin, skip, cout))
            cin = cout
        self.head = nn.Conv2d(cin, 1, 1)

    def forward(self, x):
        feats = self.enc(x)
        y = feats[-1]
        for up, skip in zip(self.ups, reversed(feats[:-1])):
            y = up(y, skip)
        return F.interpolate(self.head(y), size=x.shape[-2:], mode="bilinear", align_corners=False)


def dice_loss(logits, target, eps=1.0):
    p = logits.sigmoid()
    num = 2 * (p * target).sum((1, 2, 3)) + eps
    den = p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps
    return (1 - num / den).mean()


def dice_score(pred_bin, target, eps=1e-6):
    inter = (pred_bin * target).sum((1, 2, 3))
    return ((2 * inter + eps) / (pred_bin.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps))
