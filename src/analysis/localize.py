"""Where a model looks: share of its saliency inside the lesion mask (Sect. "Where the Models Look").

    python -m src.analysis.localize --run runs/a5_full/seed0 --csv data/splits/lesion/test.csv \\
        --img-dir data/isic2019_256 --mask-dir data/masks_isic2019 --per-class 50

Per image: energy = share of the Grad-CAM mass inside the mask, lift = energy / mask area (1 = no
preference), pointing = whether the Grad-CAM peak lies in the mask. Grad-CAM is for the true class, taken
at model.cam_layer() (--layer last) or at the feature map the classifier pools (--layer pooled; stage 3 +
upsampled stage 4 for LAP/CBAM, the last stage otherwise). Models with an attention map ("att", i.e. LAP)
also get att_energy / att_lift / att_pointing.

The sample is class-stratified (--per-class images per class, 0 = all images). With --gt-mask-dir the
ISIC 2018 ground-truth mask is used where it exists and the U-Net pseudo-mask otherwise; the source of
each mask is stored in the column mask_source. Images whose mask covers less than --min-area or more than
--max-area of the image are left out of the summary.

Writes <run>/localize_<tag>.csv and <run>/metrics_localize_<tag>.json.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.common import save_json
from src.data.dataset import ISICDataset
from src.engine import get_device, make_loader
from src.explain import GradCAM
from src.losses.focus import energy_in_mask
from src.predict import load_run_model

TAIL = {"AK", "DF", "VASC", "SCC"}


class PooledCAM:
    """Grad-CAM on the tensor returned by model.features (the map the classifier pools)."""

    def __init__(self, model):
        self.model, self.store, self.orig = model, {}, model.features

        def features(x):
            f = self.orig(x)
            self.store["a"] = f
            f.register_hook(lambda g: self.store.__setitem__("g", g))
            return f
        model.features = features

    def __call__(self, x, target):
        out = self.model(x)
        self.model.zero_grad(set_to_none=True)
        out["logits"].gather(1, target[:, None]).sum().backward()
        a, g = self.store["a"].detach(), self.store["g"].detach()
        cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        return cam, {k: v.detach() for k, v in out.items()}

    def remove(self):
        self.model.features = self.orig


def mask_scores(c, m):
    """c: B x 1 x h x w non-negative map, m: B x 1 x H x W binary mask -> energy, peak-in-mask, all-zero flag."""
    energy = energy_in_mask(c, m)
    c = F.interpolate(c, size=m.shape[-2:], mode="bilinear", align_corners=False).flatten(1)
    return energy, m.flatten(1).gather(1, c.argmax(1, keepdim=True))[:, 0], c.sum(1) <= 0


def subset(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    if per_class <= 0:
        return df.reset_index(drop=True)
    return (df.groupby("label", group_keys=False)
              .apply(lambda g: g.sample(min(per_class, len(g)), random_state=seed))
              .reset_index(drop=True))


def mixed_masks(df: pd.DataFrame, mask_dir: Path, gt_dir: Path | None, tmp: Path) -> tuple[pd.DataFrame, Path]:
    """Ground-truth mask where available, pseudo-mask otherwise, gathered in one directory."""
    if gt_dir is None:
        return df.assign(mask_source="pseudo_unet"), mask_dir
    src = []
    for iid in df["image"]:
        use_gt = (gt_dir / f"{iid}.png").exists()
        src.append("gt_isic2018" if use_gt else "pseudo_unet")
        Image.open((gt_dir if use_gt else mask_dir) / f"{iid}.png").save(tmp / f"{iid}.png")
    return df.assign(mask_source=src), tmp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--mask-dir", required=True, help="U-Net pseudo-masks")
    ap.add_argument("--gt-mask-dir", default=None, help="optional ISIC 2018 ground-truth masks")
    ap.add_argument("--per-class", type=int, default=50, help="images per class, 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-area", type=float, default=0.02)
    ap.add_argument("--max-area", type=float, default=0.9)
    ap.add_argument("--layer", choices=["last", "pooled"], default="last")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()
    run, mask_dir = Path(args.run), Path(args.mask_dir)
    tag = args.tag or ("test" if args.layer == "last" else "test_pooled")
    device = get_device()
    model, cfg = load_run_model(run, device)

    df = pd.read_csv(args.csv)
    df = subset(df[[(mask_dir / f"{i}.png").exists() for i in df["image"]]], args.per_class, args.seed)
    with tempfile.TemporaryDirectory() as tmp:
        df, mdir = mixed_masks(df, mask_dir, Path(args.gt_mask_dir) if args.gt_mask_dir else None, Path(tmp))
        ds = ISICDataset(df, args.img_dir, train=False, img_size=cfg["data"].get("img_size", 224),
                         mask_dir=str(mdir))
        cam = PooledCAM(model) if args.layer == "pooled" and hasattr(model, "features") else GradCAM(model)
        rows = []
        for b in make_loader(ds, args.batch_size, False, args.num_workers):
            x, y, m = b["image"].to(device), torch.as_tensor(b["label"]).to(device), b["mask"].to(device)
            c, out = cam(x, y)
            m = (m > 0.5).float()
            area = m.flatten(1).mean(1)
            energy, point, zero = mask_scores(c, m)
            att = mask_scores(out["att"].float().clamp_min(0), m) if "att" in out else None
            pred = out["logits"].argmax(1)
            for i in range(len(y)):
                row = {"idx": int(b["idx"][i]), "label": int(y[i]), "pred": int(pred[i]), "area": float(area[i]),
                       "energy": float(energy[i]), "pointing": float(point[i]), "cam_zero": bool(zero[i])}
                if att is not None:
                    row.update(att_energy=float(att[0][i]), att_pointing=float(att[1][i]))
                rows.append(row)
        cam.remove()

    r = pd.DataFrame(rows)
    for col in ["image", "label_name", "mask_source"]:
        r[col] = ds.df.loc[r["idx"], col].values
    r["lift"] = r["energy"] / r["area"].clip(lower=1e-6)
    if "att_energy" in r:
        r["att_lift"] = r["att_energy"] / r["area"].clip(lower=1e-6)
    r.to_csv(run / f"localize_{tag}.csv", index=False)

    ok = r[(r["area"] >= args.min_area) & (r["area"] <= args.max_area) & ~r["cam_zero"]]
    cols = [k for k in ["energy", "lift", "pointing", "att_energy", "att_lift", "att_pointing"] if k in r]
    agg = lambda d: {"n": len(d), **{k: float(d[k].mean()) for k in cols}}
    res = {"all": agg(ok), "correct": agg(ok[ok["label"] == ok["pred"]]),
           "wrong": agg(ok[ok["label"] != ok["pred"]]), "tail": agg(ok[ok["label_name"].isin(TAIL)]),
           "non_tail": agg(ok[~ok["label_name"].isin(TAIL)]),
           "per_class": {k: agg(g) for k, g in ok.groupby("label_name")},
           "mask_source_counts": {k: int(v) for k, v in ok["mask_source"].value_counts().items()},
           "n_total": len(r), "n_cam_zero": int(r["cam_zero"].sum()), "per_class_cap": args.per_class,
           "layer": args.layer}
    save_json(res, run / f"metrics_localize_{tag}.json")
    a = res["all"]
    print(f"[localize {tag}] n={a['n']} energy={a['energy']:.3f} lift={a['lift']:.2f} "
          f"pointing={a['pointing']:.3f} att_energy={a.get('att_energy', float('nan')):.3f} -> {run}")


if __name__ == "__main__":
    main()
