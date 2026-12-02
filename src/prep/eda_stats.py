"""EDA tables and example grids for the dataset section.

    python -m src.prep.eda_stats --split-dir data/splits/lesion --img-dir data/isic2019_256 \\
        --pairs data/meta/phash_pairs.csv --out results/eda
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.common import CLASSES, GROUPS, ensure_dir


def grid(paths, out, n=8, size=128):
    ims = []
    for p in paths[:n]:
        try:
            ims.append(Image.open(p).convert("RGB").resize((size, size)))
        except Exception:
            pass
    if not ims:
        return
    canvas = Image.new("RGB", (size * len(ims), size), "white")
    for i, im in enumerate(ims):
        canvas.paste(im, (i * size, 0))
    canvas.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--out", default="results/eda")
    args = ap.parse_args()
    out = ensure_dir(args.out)
    df = pd.read_csv(Path(args.split_dir) / "all.csv")
    md = ["# EDA summary", ""]

    cc = df["label_name"].value_counts().reindex(CLASSES).rename("count").to_frame()
    cc["fraction"] = (cc["count"] / cc["count"].sum()).round(4)
    cc["group"] = [next(g for g, cs in GROUPS.items() if c in cs) for c in cc.index]
    cc["imbalance_vs_max"] = (cc["count"].max() / cc["count"]).round(2)
    cc.to_csv(out / "class_counts.csv")
    md += ["## Class counts", cc.to_string(), ""]

    cs = pd.crosstab(df["label_name"], df["source"]).reindex(CLASSES)
    cs.to_csv(out / "class_by_source.csv")
    csn = (cs / cs.sum(1).values[:, None]).round(3)
    md += ["## Class x source (row-normalised) - is a class tied to one source?", csn.to_string(), ""]

    sp = pd.crosstab(df["label_name"], df["split"]).reindex(CLASSES)
    sp.to_csv(out / "class_by_split.csv")
    md += ["## Class x split", sp.to_string(), ""]

    has = df["lesion_id"].notna()
    per_lesion = df[has].groupby("lesion_id").size()
    ls = pd.DataFrame({
        "images": [len(df)],
        "with_lesion_id": [int(has.sum())],
        "missing_lesion_id": [int((~has).sum())],
        "unique_lesions": [per_lesion.size],
        "images_per_lesion_mean": [round(per_lesion.mean(), 3) if len(per_lesion) else np.nan],
        "images_per_lesion_max": [int(per_lesion.max()) if len(per_lesion) else 0],
        "lesions_with_>1_image": [int((per_lesion > 1).sum())],
        "groups_after_dedup": [df["group_id"].nunique()],
    })
    ls.to_csv(out / "lesion_stats.csv", index=False)
    miss_src = df.assign(missing=~has).groupby("source")["missing"].agg(["sum", "count"])
    md += ["## Lesion ids", ls.T.to_string(), "", "missing lesion_id by source:", miss_src.to_string(), ""]

    if {"orig_w", "orig_h"} <= set(df.columns):
        df["orig_size"] = df["orig_w"].astype("Int64").astype(str) + "x" + df["orig_h"].astype("Int64").astype(str)
        sz = pd.crosstab(df["orig_size"], df["source"])
        sz = sz.loc[sz.sum(1).sort_values(ascending=False).index[:15]]
        sz.to_csv(out / "size_by_source.csv")
        md += ["## Top original sizes by source (size is a proxy for device/source)", sz.to_string(), ""]

    if args.pairs and Path(args.pairs).exists():
        pr = pd.read_csv(args.pairs)
        lab = dict(zip(df["image"], df["label_name"]))
        dup = pr[pr["is_duplicate"]]
        diff = dup[[lab.get(a) != lab.get(b) for a, b in zip(dup["image_a"], dup["image_b"])]]
        txt = (f"pairs <= max_dist: {len(pr)}\nduplicates: {len(dup)}\n"
               f"duplicates with DIFFERENT labels (label noise?): {len(diff)}\n")
        (out / "duplicates.txt").write_text(txt + diff.head(50).to_string())
        md += ["## Near-duplicates", txt, ""]

    if args.img_dir:
        for c in CLASSES:
            ims = df[df["label_name"] == c].sample(min(8, (df["label_name"] == c).sum()), random_state=0)["image"]
            grid([Path(args.img_dir) / f"{i}.jpg" for i in ims], out / f"examples_{c}.jpg")

    (out / "eda_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
