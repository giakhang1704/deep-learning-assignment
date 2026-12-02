"""Share of the saliency map that falls inside the lesion.

gradcam_energy is computed for every model; att_energy only for LAP models (attention map). Reference
masks are the ISIC 2018 ground truth when available, otherwise the U-Net pseudo-masks.

    python -m src.analysis.energy_in_mask --run runs/a5_full/seed0 --csv data/splits/lesion/test.csv \\
        --img-dir data/isic2019_256 --mask-dir data/masks_isic2019 --gt-mask-dir data/isic2018_masks_256
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.common import CLASS_TO_IDX, CLASSES, GROUPS, ensure_dir, save_json
from src.data.dataset import ISICDataset
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from src.engine import get_device
from src.explain import GradCAM
from src.losses.focus import energy_in_mask
from src.predict import load_run_model

CONFUSIONS = [("MEL", "NV"), ("NV", "MEL"), ("BKL", "AK"), ("AK", "BKL")]


def denorm(x):
    m, s = torch.tensor(IMAGENET_MEAN)[:, None, None], torch.tensor(IMAGENET_STD)[:, None, None]
    return (x.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--mask-dir", required=True)
    ap.add_argument("--gt-mask-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--examples", type=int, default=6, help="examples per (true,pred) pair in the figure")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run = Path(args.run)
    out = ensure_dir(run / "e9")
    device = get_device()
    model, cfg = load_run_model(run, device)
    is_lap = cfg["model"].get("type") == "lap"

    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit)
    src = []
    gt_dir = Path(args.gt_mask_dir) if args.gt_mask_dir else None
    for iid in df["image"]:
        src.append("gt_isic2018" if gt_dir and (gt_dir / f"{iid}.png").exists() else "pseudo_unet")
    df["mask_source"] = src
    # mixed mask directory: GT where available, pseudo otherwise
    mix = ensure_dir(out / "_masks")
    for iid, s in zip(df["image"], df["mask_source"]):
        p = (gt_dir if s == "gt_isic2018" else Path(args.mask_dir)) / f"{iid}.png"
        if p.exists() and not (mix / f"{iid}.png").exists():
            Image.open(p).save(mix / f"{iid}.png")
    ds = ISICDataset(df, args.img_dir, train=False, mask_dir=str(mix))
    cam = GradCAM(model)
    rows, store = [], {}
    for s in range(0, len(ds), args.batch_size):
        items = [ds[i] for i in range(s, min(s + args.batch_size, len(ds)))]
        x = torch.stack([it["image"] for it in items]).to(device)
        y = torch.tensor([it["label"] for it in items], device=device)
        m = torch.stack([it["mask"] for it in items]).to(device)
        c, out_d = cam(x, y)
        pred = out_d["logits"].argmax(1)
        ge = energy_in_mask(c, m)
        ae = energy_in_mask(out_d["att"], m) if is_lap else torch.full_like(ge, float("nan"))
        for j, it in enumerate(items):
            iid = ds.df.iloc[it["idx"]]["image"]
            rows.append({"image": iid, "label": int(y[j]), "pred": int(pred[j]), "has_mask": it["has_mask"],
                         "gradcam_energy": float(ge[j]), "att_energy": float(ae[j]),
                         "mask_area": float(m[j].mean())})
            key = (CLASSES[int(y[j])], CLASSES[int(pred[j])])
            if key in CONFUSIONS or key[0] == key[1]:
                lst = store.setdefault(key, [])
                if len(lst) < args.examples:
                    sal = out_d["att"][j] if is_lap else c[j]
                    lst.append((iid, x[j].detach().cpu(), m[j].cpu(), sal.detach().cpu()))
    cam.remove()
    res = pd.DataFrame(rows).merge(df[["image", "mask_source"]], on="image")
    res = res[res["has_mask"]]
    res["group"] = res["label"].map({CLASS_TO_IDX[c]: g for g, cs in GROUPS.items() for c in cs})
    res["correct"] = res["label"] == res["pred"]
    res.to_csv(out / "energy_per_image.csv", index=False)
    summ = res.groupby(["group", "correct"])[["gradcam_energy", "att_energy"]].mean().round(4)
    by_g = res.groupby("group")[["gradcam_energy", "att_energy"]].agg(["mean", "count"]).round(4)
    save_json({"by_group": {g: res[res["group"] == g][["gradcam_energy", "att_energy"]].mean().to_dict()
                            for g in GROUPS}, "n": len(res),
               "mask_source_counts": res["mask_source"].value_counts().to_dict()}, out / "energy_summary.json")
    (out / "energy_summary.txt").write_text(by_g.to_string() + "\n\n" + summ.to_string(), encoding="utf-8")
    print(by_g.to_string())

    # qualitative figure: correct examples + key confusions
    keys = [k for k in [("MEL", "MEL"), ("NV", "NV"), ("AK", "AK"), ("DF", "DF")] + CONFUSIONS if k in store]
    if keys:
        ncol = max(len(store[k]) for k in keys)
        fig, axes = plt.subplots(len(keys), ncol, figsize=(2.2 * ncol, 2.3 * len(keys)), squeeze=False)
        for r, k in enumerate(keys):
            for cidx in range(ncol):
                ax = axes[r, cidx]
                ax.axis("off")
                if cidx >= len(store[k]):
                    continue
                iid, xi, mi, si = store[k][cidx]
                img = denorm(xi)
                sal = F.interpolate(si[None].float(), size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0]
                sal = (sal / sal.max().clamp_min(1e-12)).numpy()
                ax.imshow(img)
                ax.imshow(sal, cmap="jet", alpha=0.4)
                ax.contour(mi[0].numpy(), levels=[0.5], colors="white", linewidths=0.8)
                ax.set_title(f"{k[0]}->{k[1]}", fontsize=8)
        fig.suptitle(("LAP attention A" if is_lap else "Grad-CAM") + " (white = lesion mask)")
        fig.tight_layout()
        fig.savefig(out / "examples.png", dpi=150)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
