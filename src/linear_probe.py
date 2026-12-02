"""Linear probe: frozen ImageNet ConvNeXt-T features + class-balanced logistic regression (C chosen on val).

    python -m src.linear_probe --split-dir data/splits/lesion --img-dir data/isic2019_256 --out runs/b_lp/seed0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.common import CLASSES, NUM_CLASSES, ensure_dir, env_report, save_json, seed_everything
from src.data.dataset import ISICDataset
from src.engine import get_device, make_loader
from src.metrics import compute_metrics


@torch.inference_mode()
def extract(model, loader, device):
    feats, ys, idxs = [], [], []
    for b in loader:
        feats.append(model(b["image"].to(device)).float().cpu())
        ys.append(torch.as_tensor(b["label"]))
        idxs.append(torch.as_tensor(b["idx"]))
    return torch.cat(feats).numpy(), torch.cat(ys).numpy(), torch.cat(idxs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out", default="runs/b_lp/seed0")
    ap.add_argument("--backbone", default="convnext_tiny.fb_in1k")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    seed_everything(args.seed)
    out = ensure_dir(args.out)
    (out / "env.txt").write_text(env_report(), encoding="utf-8")
    device = get_device()
    model = timm.create_model(args.backbone, pretrained=not args.no_pretrained, num_classes=0).to(device).eval()
    data = {}
    for s in ["train", "val", "test"]:
        ds = ISICDataset(Path(args.split_dir) / f"{s}.csv", args.img_dir, train=False, limit=args.limit)
        X, y, idx = extract(model, make_loader(ds, 64, False, args.num_workers), device)
        data[s] = (X, y, ds.df.iloc[idx]["image"].to_numpy())
        np.savez_compressed(out / f"feats_{s}.npz", X=X, y=y)
    sc = StandardScaler().fit(data["train"][0])
    Xs = {s: sc.transform(v[0]) for s, v in data.items()}
    best, best_f1 = None, -1
    for C in [0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        clf.fit(Xs["train"], data["train"][1])
        p = np.zeros((len(Xs["val"]), NUM_CLASSES)); p[:, clf.classes_] = clf.predict_proba(Xs["val"])
        f1 = compute_metrics(data["val"][1], p, full=False)["macro_f1"]
        print(f"C={C}: val macro-F1={f1:.4f}")
        if f1 > best_f1:
            best, best_f1 = clf, f1
    for s in ["val", "test"]:
        p = np.zeros((len(Xs[s]), NUM_CLASSES)); p[:, best.classes_] = best.predict_proba(Xs[s])
        df = pd.DataFrame({"image": data[s][2], "label": data[s][1]})
        for i, c in enumerate(CLASSES):
            df[f"prob_{c}"] = p[:, i]
        for i, c in enumerate(CLASSES):
            df[f"logit_{c}"] = np.log(np.clip(p[:, i], 1e-12, 1))
        df["pred"] = p.argmax(1)
        df.sort_values("image").to_csv(out / f"preds_{s}.csv", index=False)
        m = compute_metrics(data[s][1], p)
        m.update(C=best.C)
        save_json(m, out / f"metrics_{s}.json")
    print(f"best C={best.C}, val macro-F1={best_f1:.4f} -> {out}")


if __name__ == "__main__":
    main()
