"""Rename the resized ISIC 2018 Task 1 masks to ISIC 2019 ids (many are stored as '<id>_downsampled').

    python -m src.prep.match_ids --mask-dir data/isic2018_masks_256 --gt data/raw/ISIC_2019_Training_GroundTruth.csv
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask-dir", required=True)
    ap.add_argument("--gt", required=True, help="ISIC_2019_Training_GroundTruth.csv")
    a = ap.parse_args()
    ids = set(pd.read_csv(a.gt)["image"])
    d = Path(a.mask_dir)
    renamed = exact = missing = 0
    for p in sorted(d.glob("*.png")):
        iid = p.stem
        if iid in ids:
            exact += 1
        elif f"{iid}_downsampled" in ids:
            os.replace(p, d / f"{iid}_downsampled.png")
            renamed += 1
        else:
            missing += 1
            print("not in ISIC 2019:", iid)
    print(f"exact: {exact}, renamed to _downsampled: {renamed}, not in ISIC 2019: {missing}")


if __name__ == "__main__":
    main()
