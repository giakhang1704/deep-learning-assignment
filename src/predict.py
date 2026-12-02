"""Run a trained checkpoint on an image list (test split, Derm7pt, occluded test).

    python -m src.predict --run runs/a5_full/seed0 --csv data/external/derm7pt.csv \\
        --img-dir data/external/derm7pt_256 --tag derm7pt
    python -m src.predict --run runs/a5_full/seed0 --csv data/splits/lesion/test.csv \\
        --img-dir data/isic2019_256 --mask-dir data/masks_isic2019 --occlude --tag occluded

Writes <run>/preds_<tag>.csv and <run>/metrics_<tag>.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.common import save_json
from src.data.dataset import ISICDataset
from src.engine import get_device, make_loader, predict_logits, preds_frame, softmax_np
from src.metrics import compute_metrics
from src.models import build_model


def load_run_model(run: Path, device):
    ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    cfg["model"]["pretrained"] = False
    model = build_model(cfg, cls_num_list=[1] * 8)
    sd = ck["model"]
    if cfg["model"].get("type") == "ecl":
        # proxies are a training-only loss term; their count depends on the train class counts
        sd = {k: v for k, v in sd.items() if not k.startswith("proxies.")}
    model.load_state_dict(sd, strict=cfg["model"].get("type") != "ecl")
    return model.to(device).eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run seed folder with best.pt")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--mask-dir", default=None)
    ap.add_argument("--occlude", action="store_true")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    run = Path(args.run)
    device = get_device()
    model, cfg = load_run_model(run, device)
    if args.occlude and not args.mask_dir:
        raise SystemExit("--occlude needs --mask-dir")
    ds = ISICDataset(args.csv, args.img_dir, train=False, img_size=cfg["data"].get("img_size", 224),
                     mask_dir=args.mask_dir if args.occlude else None, occlude=args.occlude)
    logits, y, idx = predict_logits(model, make_loader(ds, args.batch_size, False, args.num_workers), device,
                                    amp=device.type == "cuda")
    df = preds_frame(ds.df, logits, y, idx)
    df.to_csv(run / f"preds_{args.tag}.csv", index=False)
    m = compute_metrics(y, softmax_np(logits))
    m["n_with_mask"] = int(sum(ds[i]["has_mask"] for i in range(len(ds)))) if args.occlude else None
    save_json(m, run / f"metrics_{args.tag}.json")
    print(f"[{args.tag}] macro_f1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} tail={m['recall_tail']:.4f} -> {run}")


if __name__ == "__main__":
    main()
