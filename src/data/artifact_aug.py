"""Synthetic artifacts (ruler, ink, vignetting, hair) drawn outside the dilated lesion mask.

Inputs are uint8 RGB arrays (H x W x 3); mask is H x W in {0, 1} or None.
"""
from __future__ import annotations

import cv2
import numpy as np


def allowed_region(mask: np.ndarray | None, shape, dilate_px: int = 15) -> np.ndarray:
    """Pixels where artifacts may be drawn. Without a mask, only a border band outside a central ellipse."""
    h, w = shape[:2]
    if mask is not None and mask.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        return (cv2.dilate(mask.astype(np.uint8), k) == 0).astype(np.uint8)
    band = np.ones((h, w), np.uint8)
    cv2.ellipse(band, (w // 2, h // 2), (int(w * 0.33), int(h * 0.33)), 0, 0, 360, 0, -1)
    return band


def _ruler(img, rng):
    h, w = img.shape[:2]
    layer, alpha = img.copy(), np.zeros((h, w), np.float32)
    color = (0, 0, 0) if rng.random() < 0.6 else (235, 235, 235)
    thick = int(rng.integers(1, 3))
    side = rng.integers(4)
    margin = int(rng.integers(3, max(4, int(0.12 * min(h, w)))))
    length = int(rng.uniform(0.3, 0.8) * (w if side < 2 else h))
    start = int(rng.integers(0, max(1, (w if side < 2 else h) - length)))
    step = int(rng.integers(4, 9))
    tick = int(rng.integers(4, 10))
    for s in range(start, start + length, step):
        long = tick * (2 if (s - start) // step % 5 == 0 else 1)
        if side == 0:      # top
            p1, p2 = (s, margin), (s, margin + long)
        elif side == 1:    # bottom
            p1, p2 = (s, h - margin), (s, h - margin - long)
        elif side == 2:    # left
            p1, p2 = (margin, s), (margin + long, s)
        else:              # right
            p1, p2 = (w - margin, s), (w - margin - long, s)
        cv2.line(layer, p1, p2, color, thick)
        cv2.line(alpha, p1, p2, 1.0, thick)
    if side < 2:
        y = margin if side == 0 else h - margin
        cv2.line(layer, (start, y), (start + length, y), color, thick)
        cv2.line(alpha, (start, y), (start + length, y), 1.0, thick)
    else:
        x = margin if side == 2 else w - margin
        cv2.line(layer, (x, start), (x, start + length), color, thick)
        cv2.line(alpha, (x, start), (x, start + length), 1.0, thick)
    return layer, alpha * rng.uniform(0.7, 1.0)


def _ink(img, rng):
    h, w = img.shape[:2]
    layer, alpha = img.copy(), np.zeros((h, w), np.float32)
    color = [(110, 40, 150), (60, 60, 170), (40, 120, 60), (20, 20, 20)][rng.integers(4)]  # purple/blue/green/black
    thick = int(rng.integers(2, 6))
    if rng.random() < 0.5:  # ring / arc around the centre
        c = (int(w * rng.uniform(0.4, 0.6)), int(h * rng.uniform(0.4, 0.6)))
        ax = (int(w * rng.uniform(0.38, 0.48)), int(h * rng.uniform(0.38, 0.48)))
        a0 = int(rng.integers(0, 360))
        cv2.ellipse(layer, c, ax, 0, a0, a0 + int(rng.integers(90, 360)), color, thick)
        cv2.ellipse(alpha, c, ax, 0, a0, a0 + int(rng.integers(90, 360)), 1.0, thick)
    else:  # dots / short dashes
        for _ in range(int(rng.integers(3, 9))):
            p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            q = (p[0] + int(rng.integers(-15, 16)), p[1] + int(rng.integers(-15, 16)))
            cv2.line(layer, p, q, color, thick)
            cv2.line(alpha, p, q, 1.0, thick)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    return layer, alpha * rng.uniform(0.5, 0.9)


def _vignette(img, rng):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2 + rng.uniform(-0.05, 0.05) * w, h / 2 + rng.uniform(-0.05, 0.05) * h
    r = np.sqrt(((xx - cx) / (w / 2)) ** 2 + ((yy - cy) / (h / 2)) ** 2)
    r0 = rng.uniform(0.8, 1.15)
    soft = rng.uniform(0.03, 0.2)
    alpha = np.clip((r - r0) / soft, 0, 1).astype(np.float32)
    layer = np.zeros_like(img)
    return layer, alpha * rng.uniform(0.8, 1.0)


def _hair(img, rng):
    h, w = img.shape[:2]
    layer, alpha = img.copy(), np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(3, 12))):
        p0 = np.array([rng.integers(0, w), rng.integers(0, h)], float)
        p3 = p0 + rng.uniform(-0.6, 0.6, 2) * [w, h]
        p1 = p0 + rng.uniform(-0.3, 0.3, 2) * [w, h]
        p2 = p3 + rng.uniform(-0.3, 0.3, 2) * [w, h]
        t = np.linspace(0, 1, 40)[:, None]
        pts = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3).astype(np.int32)
        shade = int(rng.integers(10, 70))
        cv2.polylines(layer, [pts], False, (shade, shade - 5 if shade > 5 else 0, 0), 1)
        cv2.polylines(alpha, [pts], False, 1.0, 1)
    return layer, alpha * rng.uniform(0.6, 1.0)


ARTIFACTS = {"ruler": _ruler, "ink": _ink, "vignette": _vignette, "hair": _hair}


def add_artifacts(img: np.ndarray, mask: np.ndarray | None, rng: np.random.Generator,
                  n_min: int = 1, n_max: int = 2, types=None, dilate_px: int = 15) -> np.ndarray:
    types = list(types or ARTIFACTS)
    allowed = allowed_region(mask, img.shape, dilate_px).astype(np.float32)
    out = img.astype(np.float32)
    k = int(rng.integers(n_min, n_max + 1))
    for name in rng.choice(types, size=min(k, len(types)), replace=False):
        layer, alpha = ARTIFACTS[name](img, rng)
        a = (alpha * allowed)[..., None]
        out = out * (1 - a) + layer.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)
