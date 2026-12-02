"""Grid of random images per class.

    python tools/gallery.py --split-dir data/splits/lesion --img-dir data/isic2019_256 --per-class 13 \\
        --out results/eda/gallery.jpg [--artifacts data/artifact_labels/artifacts_all.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import CLASSES, GROUPS  # noqa: E402

ABBR = {"mvig": "V", "hairmask": "H", "inkmark": "I"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=13)
    ap.add_argument("--tile", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--artifacts", default=None)
    a = ap.parse_args()
    df = pd.read_csv(Path(a.split_dir) / "all.csv")
    if a.artifacts and Path(a.artifacts).exists():
        df = df.merge(pd.read_csv(a.artifacts), on="image", how="left")
    T, lab_w, cap = a.tile, 120, 16
    W, H = lab_w + a.per_class * T, len(CLASSES) * (T + cap)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
        big = ImageFont.truetype("arialbd.ttf", 18)
    except OSError:
        font = big = ImageFont.load_default()
    grp = {c: g for g, cs in GROUPS.items() for c in cs}
    for r, c in enumerate(CLASSES):
        sub = df[df["label_name"] == c]
        y0 = r * (T + cap)
        d.text((8, y0 + T // 2 - 20), c, fill="black", font=big)
        d.text((8, y0 + T // 2 + 4), f"{grp[c]}\nn={len(sub)}", fill="gray", font=font)
        for k, (_, row) in enumerate(sub.sample(min(a.per_class, len(sub)), random_state=a.seed).iterrows()):
            im = Image.open(Path(a.img_dir) / f"{row['image']}.jpg").convert("RGB")
            w, h = im.size
            s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((T - 4, T - 4))
            x = lab_w + k * T
            sheet.paste(im, (x + 2, y0 + 2))
            tag = str(row.get("source", ""))[:3]
            if "flag_mvig" in row:
                fl = "".join(ABBR[t] for t in ABBR if row.get(f"flag_{t}", 0) == 1)
                tag += f" {fl}" if fl else ""
            d.text((x + 4, y0 + T), tag, fill="black", font=font)
    sheet.save(a.out, quality=90)
    print(f"{sum(min(a.per_class, (df['label_name'] == c).sum()) for c in CLASSES)} images -> {a.out}")


if __name__ == "__main__":
    main()
