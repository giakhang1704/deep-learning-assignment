"""Train/val/test splits (70/15/15).

--by lesion: StratifiedGroupKFold with groups = lesion_id, merged through confirmed duplicate pairs
    (images without lesion_id form their own group).
--by image: plain stratified split, to measure the effect of leakage.
--lt-ratio r: subsample the train part to imbalance ratio r; val/test unchanged.

    python -m src.prep.make_splits --gt data/raw/ISIC_2019_Training_GroundTruth.csv \\
        --meta data/raw/ISIC_2019_Training_Metadata.csv --pairs data/meta/phash_pairs_confirmed.csv \\
        --sizes data/meta/isic2019_sizes.csv --out data/splits/lesion
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.common import CLASSES, ensure_dir

N_FOLDS = 20  # 20 folds: 3 test, 3 val, 14 train


def load_labels(gt_csv: str, meta_csv: str | None, sizes_csv: str | None = None) -> pd.DataFrame:
    gt = pd.read_csv(gt_csv)
    if "image" not in gt.columns:
        raise ValueError("GroundTruth CSV must have an 'image' column")
    missing = [c for c in CLASSES if c not in gt.columns]
    if missing:
        raise ValueError(f"GroundTruth CSV missing class columns {missing}")
    onehot = gt[CLASSES].to_numpy()
    keep = onehot.sum(1) > 0  # drops UNK-only rows if any
    gt = gt[keep].reset_index(drop=True)
    df = pd.DataFrame({"image": gt["image"], "label": gt[CLASSES].to_numpy().argmax(1)})
    df["label_name"] = [CLASSES[i] for i in df["label"]]
    if meta_csv:
        meta = pd.read_csv(meta_csv)
        cols = [c for c in ["image", "lesion_id", "age_approx", "sex", "anatom_site_general"] if c in meta.columns]
        df = df.merge(meta[cols], on="image", how="left")
    if "lesion_id" not in df.columns:
        df["lesion_id"] = np.nan
    df["source"] = df["lesion_id"].map(infer_source)
    df["downsampled"] = df["image"].str.contains("_downsampled")
    if sizes_csv and Path(sizes_csv).exists():
        df = df.merge(pd.read_csv(sizes_csv), on="image", how="left")
    return df


def infer_source(lesion_id) -> str:
    """Source dataset from the lesion_id prefix (HAM_, BCN_, MSK4_, ...)."""
    if not isinstance(lesion_id, str) or not lesion_id:
        return "unknown"
    m = re.match(r"([A-Za-z]+)", lesion_id)
    return m.group(1).upper() if m else "unknown"


class UnionFind:
    def __init__(self, items):
        self.p = {x: x for x in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_groups(df: pd.DataFrame, pairs: pd.DataFrame | None) -> pd.Series:
    """Group id per image: lesion_id (or the image id) merged through duplicate pairs."""
    base = df["lesion_id"].where(df["lesion_id"].notna() & (df["lesion_id"].astype(str) != ""), df["image"])
    base = base.astype(str)
    uf = UnionFind(base.unique())
    if pairs is not None and len(pairs):
        img2g = dict(zip(df["image"], base))
        dup = pairs[pairs["is_duplicate"]] if "is_duplicate" in pairs.columns else pairs
        for a, b in zip(dup["image_a"], dup["image_b"]):
            if a in img2g and b in img2g:
                uf.union(img2g[a], img2g[b])
    return base.map(uf.find)


def assign_folds(df: pd.DataFrame, by: str, seed: int) -> np.ndarray:
    fold = np.full(len(df), -1)
    y = df["label"].to_numpy()
    if by == "lesion":
        splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        it = splitter.split(np.zeros(len(df)), y, groups=df["group_id"].to_numpy())
    elif by == "image":
        splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        it = splitter.split(np.zeros(len(df)), y)
    else:
        raise ValueError(by)
    for k, (_, idx) in enumerate(it):
        fold[idx] = k
    assert (fold >= 0).all()
    return fold


def fold_to_split(fold: np.ndarray) -> np.ndarray:
    return np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))


def make_long_tailed(train: pd.DataFrame, ratio: float, seed: int) -> pd.DataFrame:
    counts = train["label"].value_counts().sort_values(ascending=False)
    n_max, K = counts.iloc[0], len(counts)
    rng = np.random.default_rng(seed)
    parts = []
    for rank, (c, n_c) in enumerate(counts.items()):
        target = int(round(n_max * ratio ** (-rank / (K - 1))))
        target = max(1, min(target, n_c))
        idx = rng.choice(train.index[train["label"] == c].to_numpy(), size=target, replace=False)
        parts.append(train.loc[idx])
    return pd.concat(parts).sort_values("image")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_splits(df: pd.DataFrame, out: Path, note: str) -> None:
    ensure_dir(out)
    cols = [c for c in ["image", "label", "label_name", "lesion_id", "group_id", "source", "downsampled",
                        "orig_w", "orig_h", "age_approx", "sex", "anatom_site_general", "split"] if c in df.columns]
    files = []
    for s in ["train", "val", "test"]:
        p = out / f"{s}.csv"
        df.loc[df["split"] == s, cols].sort_values("image").to_csv(p, index=False)
        files.append(p)
    p = out / "all.csv"
    df[cols].sort_values("image").to_csv(p, index=False)
    files.append(p)
    with open(out / "SHA256SUMS", "w") as f:
        for p in files:
            f.write(f"{sha256(p)}  {p.name}\n")
    tab = pd.crosstab(df["label_name"], df["split"]).reindex(CLASSES)
    tab["total"] = tab.sum(1)
    frac = df["split"].value_counts(normalize=True).round(4).to_dict()
    with open(out / "summary.txt", "w", encoding="utf-8") as f:
        f.write(note + "\n\n" + tab.to_string() + f"\n\nfractions: {frac}\n")
    print(tab.to_string())
    print("fractions:", frac)


def check_no_leak(df: pd.DataFrame) -> None:
    g = df.groupby("group_id")["split"].nunique()
    bad = g[g > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} groups cross splits, e.g. {list(bad.index[:5])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--pairs", default=None, help="CSV from dedup_phash (optional but recommended)")
    ap.add_argument("--sizes", default=None, help="CSV from resize --sizes-out (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--by", choices=["lesion", "image"], default="lesion")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lt-ratio", type=float, default=None, help="subsample the train split to this imbalance ratio")
    ap.add_argument("--base-split", default=None, help="with --lt-ratio: reuse val/test from this split dir")
    args = ap.parse_args()

    df = load_labels(args.gt, args.meta, args.sizes)
    pairs = pd.read_csv(args.pairs) if args.pairs and Path(args.pairs).exists() else None
    df["group_id"] = build_groups(df, pairs)

    if args.lt_ratio:
        if not args.base_split:
            raise SystemExit("--lt-ratio requires --base-split (an existing lesion split)")
        base = pd.concat([pd.read_csv(Path(args.base_split) / f"{s}.csv").assign(split=s) for s in ["train", "val", "test"]])
        tr = make_long_tailed(base[base["split"] == "train"].reset_index(drop=True), args.lt_ratio, args.seed)
        df = pd.concat([tr, base[base["split"] != "train"]]).reset_index(drop=True)
        note = f"long-tailed train, ratio={args.lt_ratio}, seed={args.seed}, val/test from {args.base_split}"
    else:
        df["split"] = fold_to_split(assign_folds(df, args.by, args.seed))
        note = (f"split by {args.by}, seed={args.seed}, {N_FOLDS} folds (3 test/3 val/14 train); "
                f"duplicate pairs merged: {pairs is not None}")
        if args.by == "lesion":
            check_no_leak(df)
    print(f"images: {len(df)}; groups: {df['group_id'].nunique()}; "
          f"missing lesion_id: {int(df['lesion_id'].isna().sum())}")
    print("source counts:", df["source"].value_counts().to_dict())
    write_splits(df, Path(args.out), note)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
