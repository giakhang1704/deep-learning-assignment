"""Collect run folders into summary tables (mean +- std over seeds).

    python -m src.analysis.aggregate --runs runs --tag test --out results/tables
    python -m src.analysis.aggregate --runs runs --tag val --out results/tables
    python -m src.analysis.aggregate --runs runs --tag derm7pt --out results/tables

Writes summary_<tag>.csv, .md and .tex.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import ensure_dir, load_json

COLS = ["macro_f1", "balanced_acc", "recall_head", "recall_medium", "recall_tail", "auc_macro_ovr", "ece", "accuracy"]
ORDER = ["b0_ce", "b1_wce", "b1b_focal", "b2_ldam", "b3_bs", "b4_logit_adjust", "b5_ecl", "b6_yan", "b_lp",
         "a1_lap", "a2_focus_g0", "a3neg_gamma_m05", "a3_rarity", "a4_cons", "a5_full", "a6_stage4"]


def collect(runs: Path, tag: str) -> pd.DataFrame:
    rows = []
    for f in runs.glob(f"*/seed*/metrics_{tag}.json"):
        m = load_json(f)
        rows.append({"exp": f.parent.parent.name, "seed": f.parent.name, **{k: m.get(k, np.nan) for k in COLS}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default="test")
    ap.add_argument("--out", default="results/tables")
    args = ap.parse_args()
    out = ensure_dir(args.out)
    df = collect(Path(args.runs), args.tag)
    if df.empty:
        raise SystemExit(f"no metrics_{args.tag}.json found under {args.runs}")
    df.to_csv(out / f"all_seeds_{args.tag}.csv", index=False)
    g = df.groupby("exp")[COLS]
    mean, std, n = g.mean(), g.std(ddof=1), g.size()
    order = [e for e in ORDER if e in mean.index] + sorted(set(mean.index) - set(ORDER))
    mean, std, n = mean.loc[order], std.loc[order], n.loc[order]
    mean.assign(n_seeds=n).to_csv(out / f"summary_{args.tag}_mean.csv")
    std.to_csv(out / f"summary_{args.tag}_std.csv")

    def fmt(m, s):
        return f"{100*m:.2f}" if np.isnan(s) else f"{100*m:.2f} ± {100*s:.2f}"

    show = ["macro_f1", "balanced_acc", "recall_head", "recall_medium", "recall_tail", "auc_macro_ovr", "ece"]
    tab = pd.DataFrame({c: [fmt(mean.loc[e, c], std.loc[e, c]) for e in order] for c in show}, index=order)
    tab.insert(0, "seeds", n.values)
    md = tab.to_string()
    (out / f"summary_{args.tag}.md").write_text(f"metrics x100, mean ± std over seeds ({args.tag})\n\n{md}\n",
                                                 encoding="utf-8")
    tex = ["% exp & " + " & ".join(show) + r" \\"]
    for e in order:
        best = {c: (mean[c].idxmin() if c == "ece" else mean[c].idxmax()) for c in show}
        cells = [(r"\textbf{" + fmt(mean.loc[e, c], std.loc[e, c]) + "}") if best[c] == e
                 else fmt(mean.loc[e, c], std.loc[e, c]) for c in show]
        tex.append(e.replace("_", r"\_") + " & " + " & ".join(c.replace("±", r"$\pm$") for c in cells) + r" \\")
    (out / f"summary_{args.tag}.tex").write_text("\n".join(tex), encoding="utf-8")
    print(md)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
