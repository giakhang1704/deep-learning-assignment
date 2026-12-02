"""Qualitative comparison of two runs on the localization sample: image + mask, Grad-CAM of run A,
Grad-CAM and LAP attention of run B. Rows are picked by a fixed rule (first tail-class image by name in each case):
both correct, only B correct, only A correct, both wrong.

    python -m src.analysis.attention_examples --run-a runs/b3_bs/seed0 --run-b runs/a5_full/seed0 \\
        --img-dir data/isic2019_256 --mask-dir data/masks_isic2019 --out results/figures/attention_examples.pdf
Needs localize_test.csv in both runs (python -m src.analysis.localize).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.common import CLASSES
from src.data.dataset import ISICDataset
from src.engine import get_device
from src.explain import GradCAM
from src.predict import load_run_model

TAIL = {"AK", "SCC", "VASC", "DF"}
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def pick(a: pd.DataFrame, b: pd.DataFrame, na: str = "A", nb: str = "B") -> list[tuple[str, str]]:
    m = a.merge(b, on=["image", "label", "label_name"], suffixes=("_a", "_b"))
    m = m[(m["area_a"] >= 0.02) & (m["area_a"] <= 0.9)].sort_values("image")
    ok_a, ok_b = m["pred_a"] == m["label"], m["pred_b"] == m["label"]
    tail = m["label_name"].isin(TAIL)
    cases = [("both correct", ok_a & ok_b & tail), (f"only {nb} correct", ~ok_a & ok_b & tail),
             (f"only {na} correct", ok_a & ~ok_b & tail), ("both wrong", ~ok_a & ~ok_b & tail)]
    return [(name, m[sel].iloc[0]["image"]) for name, sel in cases if sel.any()]


def maps(model, x, y):
    cam = GradCAM(model)
    c, out = cam(x, y)
    cam.remove()
    c = F.interpolate(c, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    att = out.get("att")
    if att is not None:
        att = F.interpolate(att.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return c, att, out["logits"].softmax(1)[0]


def norm(t):
    t = t.cpu().numpy()
    return (t - t.min()) / (t.max() - t.min() + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b", required=True)
    ap.add_argument("--name-a", default="B3")
    ap.add_argument("--name-b", default="A5")
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--mask-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = get_device()
    ra, rb = Path(args.run_a), Path(args.run_b)
    rows = pick(pd.read_csv(ra / "localize_test.csv"), pd.read_csv(rb / "localize_test.csv"), args.name_a, args.name_b)
    ma, cfg = load_run_model(ra, device)
    mb, _ = load_run_model(rb, device)
    df = pd.DataFrame({"image": [r[1] for r in rows]})
    df["label"] = 0
    ds = ISICDataset(df, args.img_dir, train=False, img_size=cfg["data"].get("img_size", 224), mask_dir=args.mask_dir)
    lab = pd.read_csv(ra / "localize_test.csv").drop_duplicates("image").set_index("image")["label"]

    fig, axes = plt.subplots(len(rows), 4, figsize=(7.2, 1.9 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (case, image) in enumerate(rows):
        item = ds[r]
        y = int(lab[image])
        x = item["image"][None].to(device)
        t = torch.tensor([y], device=device)
        ca, _, pa = maps(ma, x, t)
        cb, att, pb = maps(mb, x, t)
        img = (item["image"] * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
        mask = item["mask"][0].numpy()
        panels = [(None, f"{case}\ntrue {CLASSES[y]}"),
                  (ca, f"{args.name_a} Grad-CAM\npred {CLASSES[int(pa.argmax())]} ({float(pa.max()):.2f})"),
                  (cb, f"{args.name_b} Grad-CAM\npred {CLASSES[int(pb.argmax())]} ({float(pb.max()):.2f})"),
                  (att, f"{args.name_b} attention $A$")]
        for c, (heat, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img)
            if heat is None:
                ax.contour(mask, levels=[0.5], colors="lime", linewidths=1)
            else:
                ax.imshow(norm(heat), cmap="jet", alpha=0.45)
                ax.contour(mask, levels=[0.5], colors="white", linewidths=0.6)
            ax.set_title(title, fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print("->", args.out, [r[1] for r in rows])


if __name__ == "__main__":
    main()
