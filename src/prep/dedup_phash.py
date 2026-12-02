"""Near-duplicate candidates from a 64-bit DCT perceptual hash.

Writes all pairs with Hamming distance <= --max-dist; pairs <= --dup-dist are marked as duplicates.

    python -m src.prep.dedup_phash --img-dir data/isic2019_256 --out data/meta/phash_pairs.csv
    python -m src.prep.dedup_phash --img-dir data/derm7pt_256 --ref-dir data/isic2019_256 --out data/meta/derm7pt_vs_isic.csv
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.common import ensure_dir, image_id

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash(path: str, hash_size: int = 8, highfreq: int = 4) -> np.ndarray:
    """Grayscale, 32x32, DCT, top-left 8x8 without DC, thresholded at the median."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"cannot read {path}")
    n = hash_size * highfreq
    img = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(img)[:hash_size, :hash_size]
    med = np.median(dct.flatten()[1:])
    bits = (dct > med).flatten()
    return np.packbits(bits)  # 8 bytes


def _hash_job(p):
    try:
        return image_id(p), phash(p)
    except Exception:
        return image_id(p), None


def hash_dir(img_dir: str, workers: int = 4) -> tuple[list[str], np.ndarray]:
    files = sorted(str(p) for p in Path(img_dir).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if workers > 1:
        with Pool(workers) as pool:
            res = list(tqdm(pool.imap(_hash_job, files, chunksize=64), total=len(files), desc=f"hash {img_dir}"))
    else:
        res = [_hash_job(f) for f in tqdm(files, desc=f"hash {img_dir}")]
    res = [r for r in res if r[1] is not None]
    ids = [r[0] for r in res]
    H = np.stack([r[1] for r in res]) if res else np.zeros((0, 8), np.uint8)
    return ids, H


def hamming_pairs(Ha: np.ndarray, Hb: np.ndarray, max_dist: int, same: bool, chunk: int = 512):
    """Yield (i, j, d) with Hamming distance d <= max_dist (i < j when comparing a set with itself)."""
    for s in range(0, len(Ha), chunk):
        block = Ha[s : s + chunk]
        x = np.bitwise_xor(block[:, None, :], Hb[None, :, :])  # (c, nb, 8)
        d = _POPCOUNT[x].sum(-1)
        ii, jj = np.nonzero(d <= max_dist)
        for i, j in zip(ii, jj):
            gi = s + i
            if same and j <= gi:
                continue
            yield gi, j, int(d[i, j])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--ref-dir", default=None, help="compare img-dir against ref-dir instead of itself")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-dist", type=int, default=10)
    ap.add_argument("--dup-dist", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    ids_a, Ha = hash_dir(args.img_dir, args.workers)
    if args.ref_dir:
        ids_b, Hb = hash_dir(args.ref_dir, args.workers)
        same = False
    else:
        ids_b, Hb, same = ids_a, Ha, True
    rows = [(ids_a[i], ids_b[j], d) for i, j, d in tqdm(hamming_pairs(Ha, Hb, args.max_dist, same), desc="pairs")]
    df = pd.DataFrame(rows, columns=["image_a", "image_b", "hamming"])
    df["is_duplicate"] = df["hamming"] <= args.dup_dist
    ensure_dir(Path(args.out).parent)
    df.sort_values("hamming").to_csv(args.out, index=False)
    print(f"{len(ids_a)} images hashed; {len(df)} pairs <= {args.max_dist}; "
          f"{int(df['is_duplicate'].sum())} duplicates (<= {args.dup_dist}) -> {args.out}")
    print(df["hamming"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
