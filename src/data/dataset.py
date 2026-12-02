"""Dataset over a split CSV (columns: image, label).

Each item is a dict with image, label, idx and, depending on the options, mask / has_mask (lesion mask
with the same geometric transform as the image), image_art (copy with synthetic artifacts) and view2
(second view for ECL).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from src.data import transforms as T
from src.data.artifact_aug import add_artifacts


class ISICDataset(Dataset):
    def __init__(self, csv: str | pd.DataFrame, img_dir: str | None, train: bool, img_size: int = 224,
                 mask_dir: str | None = None, artifacts: bool = False, artifact_p: float = 0.5,
                 two_views: bool = False, scale=(0.6, 1.0), jitter: float = 0.1, limit: int | None = None,
                 occlude: bool = False, seed: int = 0):
        self.df = (pd.read_csv(csv) if not isinstance(csv, pd.DataFrame) else csv).reset_index(drop=True)
        if limit:
            self.df = self.df.groupby("label", group_keys=False).apply(
                lambda g: g.head(max(1, int(limit * len(g) / len(self.df)) + 1))).reset_index(drop=True)
        self.img_dir = Path(img_dir) if img_dir else None
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.train = train
        self.artifacts = artifacts
        self.artifact_p = artifact_p
        self.two_views = two_views
        self.occlude = occlude
        self.geo = T.geometric_train(img_size, scale) if train else T.geometric_eval(img_size)
        self.jitter = T.photometric(jitter) if (train and jitter > 0) else None
        self.view2_tf = T.strong_view(img_size) if two_views else None
        self.seed = seed
        self._rng = None

    def __len__(self):
        return len(self.df)

    @property
    def labels(self) -> np.ndarray:
        return self.df["label"].to_numpy()

    def _path(self, row) -> Path:
        if "path" in row and isinstance(row["path"], str):
            return Path(row["path"])
        return self.img_dir / f"{row['image']}.jpg"

    def _rng_get(self):
        if self._rng is None:
            wi = torch.utils.data.get_worker_info()
            self._rng = np.random.default_rng(self.seed + (wi.id + 1 if wi else 0) * 7919 + int(torch.initial_seed() % 100000))
        return self._rng

    def _load_mask(self, row, size_wh):
        if self.mask_dir is None:
            return None
        p = self.mask_dir / f"{row['image']}.png"
        if not p.exists():
            return None
        m = Image.open(p).convert("L")
        if m.size != size_wh:
            m = m.resize(size_wh, Image.NEAREST)
        return (np.asarray(m) > 127).astype(np.uint8)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        pil = Image.open(self._path(row)).convert("RGB")
        img = torch.from_numpy(np.asarray(pil).copy()).permute(2, 0, 1)  # uint8 3xHxW
        mask_np = self._load_mask(row, pil.size)
        has_mask = mask_np is not None and mask_np.any()
        mask = torch.from_numpy(mask_np if mask_np is not None else np.zeros(img.shape[1:], np.uint8))[None]

        if self.occlude and has_mask:  # occlusion: fill the lesion with the mean surrounding skin colour
            m = mask[0].bool()
            fill = img[:, ~m].float().mean(1) if (~m).any() else img.float().mean((1, 2))
            img = img.clone()
            img[:, m] = fill.round().to(torch.uint8)[:, None]

        img_t, mask_t = self.geo(T.to_image(img), T.to_mask(mask))
        out = {"label": int(row["label"]), "idx": i, "has_mask": bool(has_mask)}

        if self.artifacts:
            rng = self._rng_get()
            if rng.random() < self.artifact_p:
                art = add_artifacts(img_t.permute(1, 2, 0).numpy(), mask_t[0].numpy() if has_mask else None, rng)
                art_t = torch.from_numpy(art).permute(2, 0, 1)
            else:
                art_t = img_t.clone()
            pair = torch.stack([img_t, art_t])           # same colour jitter for x and x'
            if self.jitter is not None:
                pair = self.jitter(pair)
            out["image"], out["image_art"] = T.normalize(pair[0]), T.normalize(pair[1])
        else:
            x = self.jitter(img_t) if self.jitter is not None else img_t
            out["image"] = T.normalize(x)

        if self.mask_dir is not None:
            out["mask"] = mask_t.float()
        if self.two_views:
            out["view2"] = T.normalize(self.view2_tf(T.to_image(img)))
        return out


def class_counts(labels: np.ndarray, num_classes: int) -> np.ndarray:
    return np.bincount(labels, minlength=num_classes)
