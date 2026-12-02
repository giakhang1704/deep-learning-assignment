"""Predict a lesion mask (<out>/<image>.png, values 0/255) for every image.

    python -m src.seg.predict_masks --ckpt runs/unet/unet.pt --images data/splits/lesion/all.csv \\
        --img-dir data/isic2019_256 --out data/masks_isic2019 [--ellipse]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from src.common import ensure_dir, save_json
from src.data import transforms as T
from src.engine import get_device
from src.models.unet import UNet


def postprocess(prob: np.ndarray, thr: float = 0.5, ellipse: bool = False) -> np.ndarray:
    m = (prob > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:  # keep the largest component
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == k).astype(np.uint8)
    if ellipse and m.sum() > 20:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        if len(c) >= 5:
            e = np.zeros_like(m)
            cv2.ellipse(e, cv2.fitEllipse(c), 1, -1)
            m = e
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", required=True, help="CSV with 'image' column")
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--ellipse", action="store_true", help="fallback if U-Net Dice < 0.85")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    out = ensure_dir(args.out)
    device = get_device()
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = UNet(ck["encoder"], pretrained=False).to(device).eval()
    model.load_state_dict(ck["model"])
    size = ck.get("size", 256)
    ids = pd.read_csv(args.images)["image"].tolist()
    areas, empty = [], 0
    for s in tqdm(range(0, len(ids), args.batch_size)):
        batch = ids[s : s + args.batch_size]
        ims = [Image.open(Path(args.img_dir) / f"{i}.jpg").convert("RGB") for i in batch]
        x = torch.stack([T.normalize(F.interpolate(
            torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float(), size=(size, size),
            mode="bilinear", align_corners=False)[0].round().clamp(0, 255).to(torch.uint8)) for im in ims]).to(device)
        with torch.inference_mode():
            prob = model(x).sigmoid().float()
        for i, im, p in zip(batch, ims, prob):
            p = F.interpolate(p[None], size=(im.size[1], im.size[0]), mode="bilinear", align_corners=False)[0, 0]
            m = postprocess(p.cpu().numpy(), args.thr, args.ellipse)
            empty += int(m.sum() == 0)
            areas.append(float(m.mean()))
            Image.fromarray(m * 255).save(out / f"{i}.png")
    stats = {"n": len(ids), "empty_masks": empty, "area_mean": float(np.mean(areas)),
             "area_quantiles": np.quantile(areas, [0.05, 0.25, 0.5, 0.75, 0.95]).round(4).tolist(),
             "ellipse": args.ellipse, "thr": args.thr}
    save_json(stats, out / "_stats.json")
    print(stats)


if __name__ == "__main__":
    main()
