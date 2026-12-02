"""Confirm pHash candidate pairs with ConvNeXt-T embeddings (cosine >= --cos-thr).

pHash alone over-merges dermoscopy images (a round lesion on skin), so a candidate pair counts as a
duplicate only if the embeddings agree as well.

    python -m src.prep.dedup_confirm --pairs data/meta/phash_pairs.csv --img-dir data/isic2019_256 \\
        --out data/meta/phash_pairs_confirmed.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.data.dataset import ISICDataset
from src.engine import get_device, make_loader


@torch.inference_mode()
def embed(ids, img_dir, backbone, batch_size, workers, device):
    model = timm.create_model(backbone, pretrained=True, num_classes=0).to(device).eval()
    ds = ISICDataset(pd.DataFrame({"image": ids, "label": 0}), img_dir, train=False)
    feats = []
    for b in tqdm(make_loader(ds, batch_size, False, workers), desc="embed"):
        feats.append(F.normalize(model(b["image"].to(device)).float(), dim=1).cpu())
    return dict(zip(ids, torch.cat(feats).numpy()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-hamming", type=int, default=6)
    ap.add_argument("--cos-thr", type=float, default=0.95)
    ap.add_argument("--backbone", default="convnext_tiny.fb_in1k")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    p = pd.read_csv(a.pairs)
    p = p[p["hamming"] <= a.max_hamming].copy()
    ids = sorted(set(p["image_a"]) | set(p["image_b"]))
    print(f"{len(p)} candidate pairs, {len(ids)} images to embed")
    E = embed(ids, a.img_dir, a.backbone, a.batch_size, a.workers, get_device())
    p["cosine"] = [float(np.dot(E[x], E[y])) for x, y in zip(p["image_a"], p["image_b"])]
    p["is_duplicate"] = p["cosine"] >= a.cos_thr
    p.to_csv(a.out, index=False)
    print(p.groupby("hamming")["cosine"].describe(percentiles=[.1, .5, .9]).round(3).to_string())
    print(f"confirmed duplicates (cos >= {a.cos_thr}): {int(p['is_duplicate'].sum())} -> {a.out}")


if __name__ == "__main__":
    main()
