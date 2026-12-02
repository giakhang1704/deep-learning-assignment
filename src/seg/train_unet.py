"""Train the pseudo-mask U-Net on the ISIC 2018 Task 1 masks.

Images whose id is in our val/test split are excluded. If val Dice < 0.85, use --ellipse in predict_masks.

    python -m src.seg.train_unet --img-dir data/isic2019_256 --mask-dir data/isic2018_masks_256 \\
        --exclude data/splits/lesion/val.csv data/splits/lesion/test.csv --out runs/unet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from src.common import ensure_dir, env_report, image_id, save_json, seed_everything
from src.data import transforms as T
from src.engine import autocast, get_device
from src.models.unet import UNet, dice_loss, dice_score


class SegDS(Dataset):
    def __init__(self, ids, img_dir, mask_dir, train, size=256):
        self.ids, self.img_dir, self.mask_dir = list(ids), Path(img_dir), Path(mask_dir)
        geo = [v2.Resize((size, size), antialias=True)]
        if train:
            geo += [T.RandomRot90(), v2.RandomHorizontalFlip(), v2.RandomVerticalFlip()]
        self.geo = v2.Compose(geo)
        self.jit = T.photometric(0.1) if train else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        iid = self.ids[i]
        img = torch.from_numpy(np.asarray(Image.open(self.img_dir / f"{iid}.jpg").convert("RGB")).copy()).permute(2, 0, 1)
        m = torch.from_numpy((np.asarray(Image.open(self.mask_dir / f"{iid}.png").convert("L")) > 127).astype(np.uint8))[None]
        img, m = self.geo(T.to_image(img), T.to_mask(m))
        if self.jit is not None:
            img = self.jit(img)
        return T.normalize(img), m.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--mask-dir", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="split CSVs whose images are excluded (val/test)")
    ap.add_argument("--out", default="runs/unet")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--encoder", default="resnet18.a1_in1k")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    seed_everything(args.seed)
    out = ensure_dir(args.out)
    (out / "env.txt").write_text(env_report(), encoding="utf-8")
    device = get_device()

    ids = sorted(image_id(p.name) for p in Path(args.mask_dir).glob("*.png")
                 if (Path(args.img_dir) / f"{image_id(p.name)}.jpg").exists())
    excl = set()
    for c in args.exclude:
        excl |= set(pd.read_csv(c)["image"])
    kept = [i for i in ids if i not in excl]
    print(f"ISIC2018 masks: {len(ids)}; excluded (in our val/test): {len(ids) - len(kept)}; kept: {len(kept)}")
    rng = np.random.default_rng(args.seed)
    kept = list(rng.permutation(kept))
    if args.limit:
        kept = kept[: args.limit]
    n_val = max(1, int(0.15 * len(kept)))
    val_ids, tr_ids = kept[:n_val], kept[n_val:]
    pd.DataFrame({"image": tr_ids}).to_csv(out / "unet_train_ids.csv", index=False)
    pd.DataFrame({"image": val_ids}).to_csv(out / "unet_val_ids.csv", index=False)

    tl = DataLoader(SegDS(tr_ids, args.img_dir, args.mask_dir, True, args.size), args.batch_size, shuffle=True,
                    num_workers=args.num_workers, drop_last=len(tr_ids) > args.batch_size)
    vl = DataLoader(SegDS(val_ids, args.img_dir, args.mask_dir, False, args.size), args.batch_size,
                    num_workers=args.num_workers)
    model = UNet(args.encoder, pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * max(1, len(tl)))
    bce = torch.nn.BCEWithLogitsLoss()
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, hist = -1, []
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, m in tl:
            x, m = x.to(device), m.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(device, amp):
                lg = model(x)
            loss = bce(lg.float(), m) + dice_loss(lg.float(), m)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss) * len(x)
        model.eval()
        ds = []
        with torch.inference_mode():
            for x, m in vl:
                lg = model(x.to(device)).float()
                ds.append(dice_score((lg.sigmoid() > 0.5).float(), m.to(device)).cpu())
        dice = float(torch.cat(ds).mean())
        hist.append({"epoch": ep, "train_loss": tot / max(1, len(tl.dataset)), "val_dice": dice})
        print(hist[-1], flush=True)
        if dice > best:
            best = dice
            torch.save({"model": model.state_dict(), "encoder": args.encoder, "size": args.size}, out / "unet.pt")
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    save_json({"best_val_dice": best, "passes_0.85_gate": best >= 0.85, "n_train": len(tr_ids),
               "n_val": len(val_ids), "n_excluded": len(ids) - len(set(ids) - excl)}, out / "dice.json")
    print(f"best val Dice = {best:.4f} ({'OK' if best >= 0.85 else 'BELOW 0.85 -> use --ellipse'}) -> {out}")


if __name__ == "__main__":
    main()
