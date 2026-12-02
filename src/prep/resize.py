"""Resize images (shorter side 256, JPEG q95) and record the original sizes. --src can be a folder
or a .zip.

    python -m src.prep.resize --src data/raw/ISIC_2019_Training_Input.zip --dst data/isic2019_256 \\
        --sizes-out data/meta/isic2019_sizes.csv
    python -m src.prep.resize --src <mask_dir> --dst <out> --mask
"""
from __future__ import annotations

import argparse
import io
import zipfile
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.common import ensure_dir, image_id

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


_ZIPS: dict[str, zipfile.ZipFile] = {}


def _open(src: str):
    """Open a file or a zip member given as '<archive.zip>::<member>'."""
    if "::" in src:
        zpath, member = src.split("::", 1)
        z = _ZIPS.get(zpath) or _ZIPS.setdefault(zpath, zipfile.ZipFile(zpath))
        return Image.open(io.BytesIO(z.read(member))), Path(member).name
    return Image.open(src), Path(src).name


def list_sources(src: str) -> list[str]:
    if src.lower().endswith(".zip"):
        with zipfile.ZipFile(src) as z:
            return [f"{src}::{n}" for n in z.namelist()
                    if Path(n).suffix.lower() in IMG_EXT and "__MACOSX" not in n and not Path(n).name.startswith("._")]
    return sorted(str(p) for p in Path(src).rglob("*") if p.suffix.lower() in IMG_EXT)


def resize_one(args):
    src, dst_dir, short, is_mask, suffix_strip = args
    name0 = Path(src.split("::")[-1]).name
    try:
        im, name0 = _open(str(src))
        with im:
            w, h = im.size
            s = short / min(w, h)
            nw, nh = max(1, round(w * s)), max(1, round(h * s))
            if not is_mask and im.format == "JPEG":
                im.draft("RGB", (2 * nw, 2 * nh))  # fast DCT-domain downscale for huge JPEGs (quality kept: >=2x target)
            src = Path(name0)
            if is_mask:
                im = im.convert("L").resize((nw, nh), Image.NEAREST)
                name = image_id(src.name)
                if suffix_strip and name.endswith(suffix_strip):
                    name = name[: -len(suffix_strip)]
                out = Path(dst_dir) / f"{name}.png"
                im.point(lambda v: 255 if v >= 128 else 0).save(out)
            else:
                im = im.convert("RGB").resize((nw, nh), Image.BICUBIC)
                out = Path(dst_dir) / f"{image_id(src.name)}.jpg"
                im.save(out, quality=95)
        return image_id(src.name), w, h, None
    except Exception as e:  # keep going, report at the end
        return image_id(name0), None, None, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--short", type=int, default=256)
    ap.add_argument("--mask", action="store_true", help="binary masks: nearest-neighbour, saved as PNG {0,255}")
    ap.add_argument("--suffix-strip", default="", help="e.g. '_segmentation' for ISIC 2018 masks")
    ap.add_argument("--sizes-out", default=None, help="CSV with original width/height per image")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    dst = ensure_dir(args.dst)
    files = list_sources(args.src)  # folder, or a .zip read directly without extracting
    if args.skip_existing:
        ext = ".png" if args.mask else ".jpg"

        def out_name(f):
            n = image_id(Path(f.split("::")[-1]).name)
            return n[: -len(args.suffix_strip)] if args.suffix_strip and n.endswith(args.suffix_strip) else n
        files = [f for f in files if not (dst / f"{out_name(f)}{ext}").exists()]
    print(f"{len(files)} files to process")
    jobs = [(f, str(dst), args.short, args.mask, args.suffix_strip) for f in files]
    rows, errors = [], []
    if args.workers > 1:
        with Pool(args.workers) as pool:
            it = pool.imap_unordered(resize_one, jobs, chunksize=32)
            for r in tqdm(it, total=len(jobs)):
                (errors if r[3] else rows).append(r)
    else:
        for j in tqdm(jobs):
            r = resize_one(j)
            (errors if r[3] else rows).append(r)
    if args.sizes_out:
        ensure_dir(Path(args.sizes_out).parent)
        df = pd.DataFrame([r[:3] for r in rows], columns=["image", "orig_w", "orig_h"]).sort_values("image")
        if Path(args.sizes_out).exists() and args.skip_existing:
            old = pd.read_csv(args.sizes_out)
            df = pd.concat([old, df]).drop_duplicates("image", keep="last").sort_values("image")
        df.to_csv(args.sizes_out, index=False)
        print(f"sizes -> {args.sizes_out}")
    print(f"done: {len(rows)} ok, {len(errors)} errors")
    for e in errors[:20]:
        print("ERROR", e[0], e[3])


if __name__ == "__main__":
    main()
