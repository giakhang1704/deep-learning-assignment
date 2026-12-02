"""Joint image/mask transforms (torchvision v2, nearest interpolation for masks).

Rotations are multiples of 90 degrees: arbitrary angles leave black corners that look like vignetting.
"""
from __future__ import annotations

import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomRot90(torch.nn.Module):
    def forward(self, *inputs):
        k = int(torch.randint(0, 4, (1,)))
        if k == 0:
            return inputs if len(inputs) > 1 else inputs[0]
        outs = tuple(v2.functional.rotate(x, 90 * k, expand=True) for x in inputs)
        return outs if len(outs) > 1 else outs[0]


def geometric_train(img_size: int = 224, scale=(0.6, 1.0)):
    return v2.Compose([
        RandomRot90(),
        v2.RandomResizedCrop(img_size, scale=tuple(scale), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
    ])


def geometric_eval(img_size: int = 224, resize: int = 256):
    return v2.Compose([v2.Resize(resize, antialias=True), v2.CenterCrop(img_size)])


def photometric(strength: float = 0.1):
    return v2.ColorJitter(brightness=strength, contrast=strength, saturation=strength)


def strong_view(img_size: int = 224):
    """Strong second view used by ECL (larger colour jitter, random grayscale)."""
    return v2.Compose([
        RandomRot90(),
        v2.RandomResizedCrop(img_size, scale=(0.8, 1.0), antialias=True),
        v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
        v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        v2.RandomGrayscale(p=0.2),
    ])


normalize = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def to_image(t) -> tv_tensors.Image:
    return tv_tensors.Image(t)


def to_mask(t) -> tv_tensors.Mask:
    return tv_tensors.Mask(t)
