"""Parameter count, GMACs and inference latency (batch 1, 224 px, 10 warm-up + 100 timed runs).

    python -m src.analysis.latency --configs configs/b3_bs.yaml configs/b5_ecl.yaml configs/a5_full.yaml
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from src.common import ensure_dir, load_config
from src.engine import get_device
from src.models import build_model


@torch.inference_mode()
def bench(model, device, n_warm=10, n_run=100, size=224):
    x = torch.randn(1, 3, size, size, device=device)
    for _ in range(n_warm):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(n_run):
        t = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    return float(pd.Series(ts).mean()), float(pd.Series(ts).std())


@torch.inference_mode()
def gmacs(model, size=224):
    """Multiply-accumulates for one image, counted with the PyTorch FLOP counter (FLOPs / 2)."""
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.randn(1, 3, size, size, device=next(model.parameters()).device)
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 2e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--out", default="results/tables/latency.csv")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--n-run", type=int, default=100)
    args = ap.parse_args()
    device = get_device()
    rows = []
    for c in args.configs:
        cfg = load_config(c, args.set + ["model.pretrained=false"])
        model = build_model(cfg, cls_num_list=[1] * 8).to(device).eval()
        n_inf = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("head.", "proxies.")))
        mean, std = bench(model, device, n_run=args.n_run)
        rows.append({"config": Path(c).stem, "params_inference_M": n_inf / 1e6,
                     "params_total_M": sum(p.numel() for p in model.parameters()) / 1e6,
                     "gmacs": gmacs(model), "latency_ms": mean, "latency_std": std,
                     "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"})
        print(rows[-1])
    ensure_dir(Path(args.out).parent)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("->", args.out)


if __name__ == "__main__":
    main()
