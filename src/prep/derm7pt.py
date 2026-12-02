"""Derm7pt dermoscopic images as an external test set.

Labels: nevus -> NV, melanoma -> MEL, basal cell carcinoma -> BCC, seborrheic keratosis -> BKL,
dermatofibroma -> DF, vascular lesion -> VASC; other diagnoses are dropped. Near-duplicates of ISIC 2019
images are removed.

    python -m src.prep.derm7pt --root data/raw/release_v0 --isic-dir data/isic2019_256 --out data/external
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.common import CLASS_TO_IDX, ensure_dir, image_id
from src.prep.dedup_phash import hamming_pairs, hash_dir
from src.prep.resize import resize_one


def map_diagnosis(d: str) -> str | None:
    d = str(d).strip().lower()
    if "nevus" in d:
        return "NV"
    if d.startswith("melanoma"):
        return "MEL"
    return {"basal cell carcinoma": "BCC", "seborrheic keratosis": "BKL",
            "dermatofibroma": "DF", "vascular lesion": "VASC"}.get(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Derm7pt release folder containing meta/meta.csv and images/")
    ap.add_argument("--isic-dir", required=True, help="resized ISIC 2019 images (for duplicate removal)")
    ap.add_argument("--out", default="data/external")
    ap.add_argument("--dup-dist", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    root, out = Path(args.root), ensure_dir(args.out)
    meta = pd.read_csv(root / "meta" / "meta.csv")
    meta["label_name"] = meta["diagnosis"].map(map_diagnosis)
    print("diagnosis -> mapped:\n", meta.groupby(["diagnosis"])["label_name"].first().to_string())
    meta = meta[meta["label_name"].notna()].copy()

    img_dir = ensure_dir(out / "derm7pt_256")
    rows = []
    for rel, lab in zip(meta["derm"], meta["label_name"]):
        src = root / "images" / rel
        iid, w, h, err = resize_one((str(src), str(img_dir), 256, False, ""))
        if err:
            print("skip", rel, err)
            continue
        rows.append({"image": iid, "label_name": lab, "label": CLASS_TO_IDX[lab], "orig_w": w, "orig_h": h,
                     "derm_path": rel})
    df = pd.DataFrame(rows).drop_duplicates("image")

    ids_d, Hd = hash_dir(str(img_dir), args.workers)
    ids_i, Hi = hash_dir(args.isic_dir, args.workers)
    dup = {ids_d[i] for i, _, _ in hamming_pairs(Hd, Hi, args.dup_dist, same=False)}
    print(f"removing {len(dup)} Derm7pt images that duplicate ISIC 2019")
    df["dup_of_isic"] = df["image"].isin(dup)
    df.to_csv(out / "derm7pt_all.csv", index=False)
    df = df[~df["dup_of_isic"]]
    df.to_csv(out / "derm7pt.csv", index=False)
    print(df["label_name"].value_counts().to_string())
    print(f"-> {out/'derm7pt.csv'} (images in {img_dir})")


if __name__ == "__main__":
    main()
