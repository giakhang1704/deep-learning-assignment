"""Figures for the report, built from saved results.

    python -m src.analysis.figures groups --runs runs --exps b0_ce b3_bs b5_ecl b6_yan a5_full --out results/figures
    python -m src.analysis.figures gamma --runs runs --prefix e8_g --out results/figures
    python -m src.analysis.figures confusion --preds runs/a5_full/seed0/preds_test.csv --out results/figures
    python -m src.analysis.figures curves --run runs/a5_full/seed0 --out results/figures
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import CLASSES, ensure_dir, load_json
from src.engine import read_preds


def fig_groups(runs: Path, exps, out: Path, tag="test"):
    groups = ["recall_head", "recall_medium", "recall_tail", "macro_f1"]
    data = {}
    for e in exps:
        vals = [load_json(f) for f in (runs / e).glob(f"seed*/metrics_{tag}.json")]
        if vals:
            data[e] = {g: (np.mean([v[g] for v in vals]), np.std([v[g] for v in vals])) for g in groups}
    if not data:
        raise SystemExit("no runs found")
    fig, ax = plt.subplots(figsize=(1.6 * len(groups) * len(data) / 2 + 3, 3.4))
    w = 0.8 / len(data)
    x = np.arange(len(groups))
    for i, (e, d) in enumerate(data.items()):
        ax.bar(x + i * w, [d[g][0] for g in groups], w, yerr=[d[g][1] for g in groups], capsize=2, label=e)
    ax.set_xticks(x + w * (len(data) - 1) / 2)
    ax.set_xticklabels(["head recall", "medium recall", "tail recall", "macro-F1"])
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"Recall by frequency group ({tag}, mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(out / f"groups_{tag}.png", dpi=200)
    print("->", out / f"groups_{tag}.png")


def fig_gamma(runs: Path, prefix: str, out: Path):
    """Val metrics against gamma for runs named <prefix><gamma>_l<lambda> (best lambda per gamma)."""
    rows = []
    for f in runs.glob(f"{prefix}*/seed*/metrics_val.json"):
        m = re.match(re.escape(prefix) + r"(-?[\d.]+)(?:_l([\d.]+))?", f.parent.parent.name)
        if m:
            d = load_json(f)
            rows.append({"gamma": float(m.group(1)), "lambda": float(m.group(2) or 1), "macro_f1": d["macro_f1"],
                         "recall_tail": d["recall_tail"], "recall_head": d["recall_head"]})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no runs found with prefix {prefix}")
    df.to_csv(out / "gamma_sweep_val.csv", index=False)
    best = df.loc[df.groupby("gamma")["macro_f1"].idxmax()].sort_values("gamma")
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for k, lab in [("macro_f1", "macro-F1"), ("recall_tail", "tail recall"), ("recall_head", "head recall")]:
        ax.plot(best["gamma"], best[k], marker="o", label=lab)
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("γ (rarity exponent; 0 = Yan et al., <0 = control)")
    ax.set_ylabel("validation score")
    ax.legend(fontsize=8)
    ax.set_title("Effect of γ (best λ₁ per γ)")
    fig.tight_layout()
    fig.savefig(out / "gamma_sweep.png", dpi=200)
    print(best.to_string(index=False))
    print("->", out / "gamma_sweep.png")


def fig_confusion(preds: str, out: Path):
    df, y, prob = read_preds(preds)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, prob.argmax(1), labels=list(range(len(CLASSES))))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=6,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    name = Path(preds).parent.parent.name + "_" + Path(preds).parent.name
    fig.savefig(out / f"confusion_{name}.png", dpi=200)
    print("->", out / f"confusion_{name}.png")


def fig_curves(run: Path, out: Path):
    h = pd.read_csv(run / "history.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for k in [c for c in h.columns if c.startswith("train_") and h[c].abs().sum() > 0]:
        ax[0].plot(h["epoch"], h[k], label=k)
    ax[0].legend(fontsize=7); ax[0].set_title("training losses")
    for k in ["val_macro_f1", "val_recall_tail", "val_balanced_acc"]:
        ax[1].plot(h["epoch"], h[k], label=k)
    ax[1].legend(fontsize=7); ax[1].set_title("validation")
    fig.tight_layout()
    fig.savefig(out / f"curves_{run.parent.name}_{run.name}.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["groups", "gamma", "confusion", "curves"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--exps", nargs="*", default=["b0_ce", "b3_bs", "b5_ecl", "b6_yan", "a5_full"])
    ap.add_argument("--tag", default="test")
    ap.add_argument("--prefix", default="e8_g")
    ap.add_argument("--preds", default=None)
    ap.add_argument("--run", default=None)
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    out = ensure_dir(a.out)
    if a.kind == "groups":
        fig_groups(Path(a.runs), a.exps, out, a.tag)
    elif a.kind == "gamma":
        fig_gamma(Path(a.runs), a.prefix, out)
    elif a.kind == "confusion":
        fig_confusion(a.preds, out)
    else:
        fig_curves(Path(a.run), out)


if __name__ == "__main__":
    main()
