"""Per-image artifact labels from the ISIC 2019 artifact masks of Wegley et al.
(Scholars' Mine, DOI 10.71674/man1-qa33, CC BY-NC 4.0).

Mask types: mvig (vignetting), hairmask (hair and ruler), inkmark (ink). An image is flagged when its
mask exists and covers at least --min-area of the image.

    python -m src.prep.artifact_labels --inputs data/raw/artifacts/*.zip \\
        --images data/splits/lesion/all.csv --out data/artifact_labels
"""
from __future__ import annotations

import argparse
import glob
import re
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.common import ARTIFACT_TYPES, ensure_dir

PATTERN = re.compile(r"(ISIC_\d+(?:_downsampled)?).*?_(mvig|hairmask|inkmark)\.tiff?$", re.IGNORECASE)


def list_entries(inputs: list[str]):
    """Yield (zip path or '', member name) for every mask file."""
    for inp in inputs:
        for path in glob.glob(inp) or [inp]:
            p = Path(path)
            if p.suffix.lower() == ".zip":
                with zipfile.ZipFile(p) as z:
                    for n in z.namelist():
                        if PATTERN.search(Path(n).name):
                            yield str(p), n
            elif p.is_dir():
                for f in p.rglob("*"):
                    if PATTERN.search(f.name):
                        yield "", str(f)
            elif PATTERN.search(p.name):
                yield "", str(p)


_ZIPS: dict[str, zipfile.ZipFile] = {}


def _area(job):
    container, name = job
    m = PATTERN.search(Path(name).name)
    img_id, typ = m.group(1), m.group(2).lower()
    try:
        if container:
            z = _ZIPS.get(container) or _ZIPS.setdefault(container, zipfile.ZipFile(container))
            buf = np.frombuffer(z.read(name), np.uint8)
            arr = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        else:
            arr = cv2.imread(name, cv2.IMREAD_GRAYSCALE)
        if arr is None:
            raise IOError("decode failed")
        return img_id, typ, float((arr > 127).mean()), None
    except Exception as e:
        return img_id, typ, np.nan, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="zip files and/or folders with the artifact masks")
    ap.add_argument("--images", required=True, help="CSV with an 'image' column (e.g. splits/lesion/all.csv)")
    ap.add_argument("--out", default="data/artifact_labels")
    ap.add_argument("--min-area", type=float, default=0.005)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = ensure_dir(args.out)

    jobs = list(list_entries(args.inputs))
    print(f"{len(jobs)} mask files found")
    if args.workers > 1:
        with Pool(args.workers) as pool:
            res = list(tqdm(pool.imap_unordered(_area, jobs, chunksize=16), total=len(jobs)))
    else:
        res = [_area(j) for j in tqdm(jobs)]
    imgs = pd.read_csv(args.images)[["image"]].drop_duplicates()
    df = imgs.copy()
    # Suffixes in the mask file names are inconsistent, so match on the 7-digit ISIC number.
    # Shorter numbers come from truncated names and are dropped.
    by_num = {int(re.search(r"ISIC_(\d+)", i).group(1)): i for i in df["image"]}
    mapped, n_renamed, dropped = [], 0, []
    for r in res:
        digits = re.search(r"ISIC_(\d+)", r[0]).group(1)
        if len(digits) != 7:
            dropped.append(f"{r[0]}[{r[1]}]")
            continue
        new = by_num.get(int(digits), r[0])
        n_renamed += new != r[0]
        mapped.append((new,) + tuple(r[1:]))
    res = mapped

    errs = [r for r in res if r[3]]
    areas = pd.DataFrame([r[:3] for r in res if not r[3]], columns=["image", "type", "area"])
    areas = areas.groupby(["image", "type"], as_index=False)["area"].max()
    report = [f"mask files: {len(jobs)}, undecodable: {len(errs)} (AVIF data with a .tif extension in the release; "
              f"label set to UNKNOWN/NaN), ids normalised: {n_renamed}, truncated names dropped: {len(dropped)}",
              f"min-area threshold: {args.min_area}", ""]
    for t in ARTIFACT_TYPES:
        a = areas[areas["type"] == t].set_index("image")["area"]
        df[f"has_file_{t}"] = df["image"].isin(a.index).astype(int)
        df[f"area_{t}"] = df["image"].map(a).fillna(0.0)
        df[f"flag_{t}"] = ((df[f"has_file_{t}"] == 1) & (df[f"area_{t}"] >= args.min_area)).astype(int)
        n_files = int((areas["type"] == t).sum())
        matched = int(df[f"has_file_{t}"].sum())
        report += [
            f"[{t}] files: {n_files} | matched to our images: {matched}/{len(df)} "
            f"({matched/len(df):.1%}) | flagged (area>=thr): {int(df[f'flag_{t}'].sum())}",
            f"    area quantiles among files: {a.quantile([0, .1, .5, .9, 1]).round(4).to_dict() if len(a) else {}}",
            f"    empty masks (area==0): {int((a == 0).sum())}",
        ]
    # Undecodable masks (AVIF data with a .tif extension) are NaN, not 0: some do show the artifact.
    for img, typ, _, _ in errs:
        df.loc[df["image"] == img, [f"area_{typ}", f"flag_{typ}"]] = np.nan
    df["flag_any"] = df[[f"flag_{t}" for t in ARTIFACT_TYPES]].max(1)
    hm = df["has_file_hairmask"].mean()
    report += ["", f"hairmask present for {hm:.1%} of images -> "
               + ("looks generated for (almost) all images: rely on the area threshold"
                  if hm > 0.9 else "only for some images: 'no file' = no hair/ruler")]
    unmatched = set(areas["image"]) - set(df["image"])
    report.append(f"mask ids not in our image list: {len(unmatched)} (e.g. {sorted(unmatched)[:3]})")
    report.append("undecodable files: " + ", ".join(f"{e[0]}[{e[1]}]" for e in errs))
    report.append("dropped truncated names: " + ", ".join(dropped))
    df.to_csv(out / "artifacts_all.csv", index=False)
    (out / "README.txt").write_text(
        "Source: Wegley et al., Scholars' Mine DOI 10.71674/man1-qa33, CC BY-NC 4.0.\n"
        "Used for evaluation and analysis only, not for training.\n\n"
        + "\n".join(report), encoding="utf-8")
    print("\n".join(report))
    for e in errs[:10]:
        print("ERROR", e)
    print(f"-> {out/'artifacts_all.csv'}")


if __name__ == "__main__":
    main()
