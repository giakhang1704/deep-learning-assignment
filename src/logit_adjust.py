"""Post-hoc logit adjustment (Menon et al., 2021): logits - tau * log(prior), tau chosen on val.

    python -m src.logit_adjust --run runs/b0_ce/seed0 --split-dir data/splits/lesion --out runs/b4_logit_adjust/seed0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import CLASSES, NUM_CLASSES, ensure_dir, save_json
from src.engine import softmax_np
from src.metrics import compute_metrics


def adjust(df: pd.DataFrame, log_prior: np.ndarray, tau: float) -> pd.DataFrame:
    z = df[[f"logit_{c}" for c in CLASSES]].to_numpy() - tau * log_prior
    p = softmax_np(z)
    out = df.copy()
    for i, c in enumerate(CLASSES):
        out[f"prob_{c}"] = p[:, i]
        out[f"logit_{c}"] = z[:, i]
    out["pred"] = p.argmax(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="trained B0 seed folder containing preds_val.csv / preds_test.csv")
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    args = ap.parse_args()
    run, out = Path(args.run), ensure_dir(args.out)
    counts = np.bincount(pd.read_csv(Path(args.split_dir) / "train.csv")["label"], minlength=NUM_CLASSES)
    log_prior = np.log(np.clip(counts, 1, None) / counts.sum())
    val = pd.read_csv(run / "preds_val.csv")
    scores = {t: compute_metrics(val["label"].to_numpy(), adjust(val, log_prior, t)[[f"prob_{c}" for c in CLASSES]]
                                 .to_numpy(), full=False)["macro_f1"] for t in args.taus}
    tau = max(scores, key=scores.get)
    print("val macro-F1 per tau:", {k: round(v, 4) for k, v in scores.items()}, "-> tau =", tau)
    for split in ["val", "test"]:
        p = run / f"preds_{split}.csv"
        if not p.exists():
            continue
        df = adjust(pd.read_csv(p), log_prior, tau)
        df.to_csv(out / f"preds_{split}.csv", index=False)
        m = compute_metrics(df["label"].to_numpy(), df[[f"prob_{c}" for c in CLASSES]].to_numpy())
        m.update(tau=tau, source_run=str(run), val_grid=scores)
        save_json(m, out / f"metrics_{split}.json")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
