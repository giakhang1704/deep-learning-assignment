"""Train one config with one seed.

    python -m src.train --config configs/a5_full.yaml --seed 0 --out runs
    python -m src.train --config configs/a3_rarity.yaml --seed 0 --no-test --set loss.focus.gamma=0.5

Output in <out>/<name>/seed<k>/: config.yaml, env.txt, history.csv, best.pt, last.pt,
metrics_{val,test}.json, preds_{val,test}.csv. Each run completes the configured epoch budget;
test is evaluated at the end with the checkpoint chosen on val macro-F1.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common import CLASSES, NUM_CLASSES, ensure_dir, env_report, load_config, save_json, save_yaml, seed_everything
from src.data.dataset import ISICDataset, class_counts
from src.engine import autocast, get_device, make_loader, predict_logits, preds_frame, softmax_np, warmup_cosine
from src.losses import build_cls_loss, focus_loss, js_consistency, prepare_mask, rarity_weights
from src.losses.ecl import BHP, CEWeight
from src.metrics import compute_metrics


def param_groups(model, cfg):
    head_ids = {id(p) for p in model.head_parameters()}
    proxy_ids = {id(p) for p in getattr(model, "proxies", torch.nn.Module()).parameters()}
    head = [p for p in model.parameters() if id(p) in head_ids]
    bb = [p for p in model.parameters() if id(p) not in head_ids and id(p) not in proxy_ids]
    o = cfg["optim"]
    return [{"params": bb, "lr": o["lr_backbone"]}, {"params": head, "lr": o["lr_head"]}]


def build_data(cfg, seed):
    d = cfg["data"]
    split = Path(d["split_dir"])
    lc = cfg["loss"]
    need_mask = lc.get("focus", {}).get("lambda", 0) > 0 or use_artifact_view(lc)
    if need_mask and not d.get("mask_dir"):
        raise SystemExit("focus/consistency need data.mask_dir (pseudo-masks from src.seg.predict_masks)")
    if need_mask and not next(Path(d["mask_dir"]).glob("*.png"), None):
        raise SystemExit(f"no mask files in {d['mask_dir']}")
    common = dict(img_dir=d["img_dir"], img_size=d.get("img_size", 224), limit=d.get("limit"))
    tr = ISICDataset(split / "train.csv", train=True, mask_dir=d.get("mask_dir") if need_mask else None,
                     artifacts=use_artifact_view(lc),
                     artifact_p=lc.get("consistency", {}).get("p", 0.5),
                     two_views=cfg["model"].get("type") == "ecl", scale=d.get("crop_scale", [0.6, 1.0]),
                     jitter=d.get("jitter", 0.1), seed=seed, **common)
    va = ISICDataset(split / "val.csv", train=False, **common)
    te = ISICDataset(split / "test.csv", train=False, **common)
    return tr, va, te


def use_artifact_view(loss_cfg: dict) -> bool:
    """The artifact view x' is built when the consistency loss is on, or when consistency.view is set
    (ablation: x' enters the classification loss, lambda_2 = 0 switches the JS term off)."""
    c = loss_cfg.get("consistency", {})
    return c.get("lambda", 0) > 0 or bool(c.get("view", False))


def evaluate_split(model, loader, ds, device, amp):
    logits, y, idx = predict_logits(model, loader, device, amp)
    prob = softmax_np(logits)
    return compute_metrics(y, prob), preds_frame(ds.df, logits, y, idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--name", default=None, help="run name (default: config file stem)")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.epochs=1 loss.focus.gamma=0.5")
    ap.add_argument("--no-test", action="store_true", help="do not touch the test set (hyper-parameter search)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    cfg["train"]["seed"] = args.seed
    name = args.name or cfg.get("name") or Path(args.config).stem
    run = ensure_dir(Path(args.out) / name / f"seed{args.seed}")
    save_yaml(cfg, run / "config.yaml")
    (run / "env.txt").write_text(env_report(), encoding="utf-8")
    seed_everything(args.seed)
    device = get_device(args.device)
    tcfg, lcfg = cfg["train"], cfg["loss"]
    amp = tcfg.get("amp", True) and device.type == "cuda"

    tr, va, te = build_data(cfg, args.seed)
    counts = class_counts(tr.labels, NUM_CLASSES)  # train split only
    print(f"[{name} seed{args.seed}] train/val/test = {len(tr)}/{len(va)}/{len(te)}; counts={counts.tolist()}; device={device}")
    nw = cfg["data"].get("num_workers", 4)
    bs = tcfg.get("batch_size", 32)
    tl = make_loader(tr, bs, True, nw, seed=args.seed)
    vl = make_loader(va, tcfg.get("eval_batch_size", 64), False, nw)
    tel = make_loader(te, tcfg.get("eval_batch_size", 64), False, nw)

    from src.models import build_model
    model = build_model(cfg, cls_num_list=counts.tolist()).to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg["optim"].get("weight_decay", 0.05))
    epochs = tcfg["epochs"]
    spe = len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, warmup_cosine(epochs * spe, int(cfg["optim"].get("warmup_epochs", 2) * spe)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    is_ecl = cfg["model"].get("type") == "ecl"
    cls_loss = build_cls_loss(cfg, counts).to(device)
    fcfg, ccfg = lcfg.get("focus", {}), lcfg.get("consistency", {})
    lam1, lam2 = fcfg.get("lambda", 0.0), ccfg.get("lambda", 0.0)
    art_view = use_artifact_view(lcfg)
    w_rarity = rarity_weights(counts, fcfg.get("gamma", 0.0)).to(device)
    if lam1 > 0:
        print("rarity weights:", np.round(w_rarity.cpu().numpy(), 3).tolist())
    if is_ecl:
        ec = lcfg.get("ecl", {})
        E1, E2 = int(round(ec.get("e1_frac", 0.2) * epochs)), int(round(ec.get("e2_frac", 0.5) * epochs))
        ce_w = CEWeight(counts, E1, E2, epochs).to(device)
        bhp = BHP(counts, model.proxy_num_list, ec.get("temperature", 0.1))
        opt_proxy = torch.optim.SGD(model.proxies.parameters(), lr=ec.get("proxy_lr", 0.002), momentum=0.9,
                                    weight_decay=ec.get("proxy_wd", 1e-4))
        f1_val = [1.0] * NUM_CLASSES

    start_epoch, best, best_epoch, hist = 0, -1.0, -1, []
    sel = tcfg.get("select_metric", "macro_f1")
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, best_epoch, hist = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["hist"]
        if is_ecl:
            opt_proxy.load_state_dict(ck["opt_proxy"]); f1_val = ck["f1_val"]
        print(f"resumed at epoch {start_epoch}")

    for epoch in range(start_epoch, epochs):
        model.train()
        t0, sums, n_seen = time.time(), {"loss": 0.0, "cls": 0.0, "focus": 0.0, "cons": 0.0}, 0
        if is_ecl:
            opt_proxy.zero_grad(set_to_none=True)  # ECL: proxy grads accumulate over the epoch, stepped once
        for b in tl:
            x = b["image"].to(device, non_blocking=True)
            y = torch.as_tensor(b["label"]).to(device)
            B = x.shape[0]
            opt.zero_grad(set_to_none=True)
            with autocast(device, amp):
                parts = {}
                if is_ecl:
                    out = model(x, b["view2"].to(device, non_blocking=True))
                    ec = lcfg.get("ecl", {})
                    parts["cls"] = ec.get("alpha", 2.0) * ce_w(out["logits"].float(), y, epoch + 1, f1_val)
                    parts["cons"] = ec.get("beta", 1.0) * bhp(model.proxies(), out["z"].float(), y)
                    loss = parts["cls"] + parts["cons"]
                else:
                    if art_view:
                        xa = b["image_art"].to(device, non_blocking=True)
                        out = model(torch.cat([x, xa]))
                        lg, lga = out["logits"][:B], out["logits"][B:]
                        parts["cls"] = 0.5 * (cls_loss(lg, y, epoch=epoch) + cls_loss(lga, y, epoch=epoch))
                        parts["cons"] = js_consistency(lg, lga)
                    else:
                        out = model(x)
                        parts["cls"] = cls_loss(out["logits"], y, epoch=epoch)
                    loss = parts["cls"] + lam2 * parts.get("cons", 0.0)
                    if lam1 > 0:
                        att = out["att"][:B].float()
                        m_small = prepare_mask(b["mask"].to(device), att.shape[-2:], fcfg.get("dilate_cells", 1.0),
                                               fcfg.get("resize", "nearest"))
                        parts["focus"] = focus_loss(att, m_small, y, w_rarity, torch.as_tensor(b["has_mask"]))
                        loss = loss + lam1 * parts["focus"]
            scaler.scale(loss).backward()
            if tcfg.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()  # per optimizer step
            n_seen += B
            sums["loss"] += float(loss.detach()) * B
            for k, v in parts.items():
                sums[k] += float(torch.as_tensor(v).detach()) * B
        if is_ecl:
            opt_proxy.step()

        vm, _ = evaluate_split(model, vl, va, device, amp)
        if is_ecl:  # per-class val F1 for BWCE stage 3; absent classes get 1
            f1_val = [1.0 if np.isnan(vm[f"f1_{c}"]) else vm[f"f1_{c}"] for c in CLASSES]
        row = {"epoch": epoch, "lr_backbone": opt.param_groups[0]["lr"], "time_s": round(time.time() - t0, 1),
               **{f"train_{k}": v / max(1, n_seen) for k, v in sums.items()},
               **{f"val_{k}": vm[k] for k in ["macro_f1", "balanced_acc", "recall_tail", "recall_head", "accuracy"]}}
        hist.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if vm[sel] > best:
            best, best_epoch = vm[sel], epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "cfg": cfg}, run / "best.pt")
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
              "hist": hist}
        if is_ecl:
            ck.update(opt_proxy=opt_proxy.state_dict(), f1_val=f1_val)
        torch.save(ck, run / "last.pt")
        pd.DataFrame(hist).to_csv(run / "history.csv", index=False)

    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=False)["model"])
    vm, vp = evaluate_split(model, vl, va, device, amp)
    vm.update(best_epoch=best_epoch, select_metric=sel)
    save_json(vm, run / "metrics_val.json")
    vp.to_csv(run / "preds_val.csv", index=False)
    if not args.no_test:
        tm, tp = evaluate_split(model, tel, te, device, amp)
        tm.update(best_epoch=best_epoch)
        save_json(tm, run / "metrics_test.json")
        tp.to_csv(run / "preds_test.csv", index=False)
        print(f"TEST macro_f1={tm['macro_f1']:.4f} bal_acc={tm['balanced_acc']:.4f} tail={tm['recall_tail']:.4f}")
    if not tcfg.get("keep_last", False) and (run / "last.pt").exists():
        (run / "last.pt").unlink()
    print(f"done -> {run}")


if __name__ == "__main__":
    main()
