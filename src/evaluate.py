"""Evaluate saved predictions: bootstrap CIs, artifact gap, per-source metrics, paired comparison.

    python -m src.evaluate --preds runs/a5_full/seed0/preds_test.csv \\
        --artifacts data/artifact_labels/artifacts_all.csv --split-csv data/splits/lesion/test.csv
    python -m src.evaluate --preds runs/a3_rarity/seed0/preds_test.csv --compare runs/a2_focus_g0/seed0/preds_test.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import ARTIFACT_NAMES, ARTIFACT_TYPES, CLASSES, GROUP_IDX, save_json
from src.engine import read_preds
from src.metrics import bootstrap_ci, compute_metrics, paired_bootstrap


def artifact_gap(df: pd.DataFrame, art: pd.DataFrame, n_boot: int = 500, seed: int = 0) -> dict:
    """Macro-F1 without vs. with each artifact (gap = without - with), bootstrap CI, recall per frequency group."""
    d = df.merge(art, on="image", how="left")
    prob_cols = [f"prob_{c}" for c in CLASSES]
    rng = np.random.default_rng(seed)
    out = {}
    for t in ARTIFACT_TYPES:
        f = d[f"flag_{t}"].fillna(-1).astype(int).to_numpy()  # -1 = unknown, in neither subset
        y, p = d["label"].to_numpy(), d[prob_cols].to_numpy()
        w, wo = f == 1, f == 0
        if w.sum() < 10 or wo.sum() < 10:
            out[ARTIFACT_NAMES[t]] = {"n_with": int(w.sum()), "n_without": int(wo.sum()), "note": "too few images"}
            continue
        mw, mo = compute_metrics(y[w], p[w], False), compute_metrics(y[wo], p[wo], False)
        gaps = []
        iw, io = np.nonzero(w)[0], np.nonzero(wo)[0]
        for _ in range(n_boot):
            a = rng.choice(iw, len(iw)); b = rng.choice(io, len(io))
            gaps.append(compute_metrics(y[b], p[b], False)["macro_f1"] - compute_metrics(y[a], p[a], False)["macro_f1"])
        res = {"n_with": int(w.sum()), "n_without": int(wo.sum()),
               "macro_f1_with": mw["macro_f1"], "macro_f1_without": mo["macro_f1"],
               "gap_macro_f1": mo["macro_f1"] - mw["macro_f1"],
               "gap_ci95": [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))]}
        # class-matched gap: the "without" subset is restricted to the classes present "with" the artifact,
        # so both macro-F1 values average over the same classes
        present = np.unique(y[w])
        wo_m = wo & np.isin(y, present)
        mo_m = compute_metrics(y[wo_m], p[wo_m], False)["macro_f1"]
        im = np.nonzero(wo_m)[0]
        gaps_m = []
        for _ in range(n_boot):
            a = rng.choice(iw, len(iw)); b = rng.choice(im, len(im))
            gaps_m.append(compute_metrics(y[b], p[b], False)["macro_f1"] - compute_metrics(y[a], p[a], False)["macro_f1"])
        res.update({"classes_with": [CLASSES[k] for k in present], "macro_f1_without_matched": mo_m,
                    "gap_macro_f1_matched": mo_m - mw["macro_f1"],
                    "gap_matched_ci95": [float(np.percentile(gaps_m, 2.5)), float(np.percentile(gaps_m, 97.5))]})
        # accuracy gap per frequency group (macro-F1 inside a small group is unstable)
        for g, idx in GROUP_IDX.items():
            gm = np.isin(y, idx)
            if (gm & w).sum() >= 5 and (gm & wo).sum() >= 5:
                acc_w = float((p[gm & w].argmax(1) == y[gm & w]).mean())
                acc_o = float((p[gm & wo].argmax(1) == y[gm & wo]).mean())
                res[f"{g}_recall_with"], res[f"{g}_recall_without"] = acc_w, acc_o
                res[f"{g}_gap"] = acc_o - acc_w
                res[f"{g}_n_with"] = int((gm & w).sum())
        out[ARTIFACT_NAMES[t]] = res
    return out


def by_source(df: pd.DataFrame, split_csv: str, min_n: int = 30) -> dict:
    """Metrics per data source (HAM, BCN, MSK, ...)."""
    d = df.merge(pd.read_csv(split_csv)[["image", "source"]], on="image", how="left")
    prob_cols = [f"prob_{c}" for c in CLASSES]
    out = {}
    for s, sub in d.groupby("source"):
        if len(sub) < min_n:
            continue
        m = compute_metrics(sub["label"].to_numpy(), sub[prob_cols].to_numpy())
        out[s] = {"n": len(sub), **{k: m[k] for k in ["macro_f1", "balanced_acc", "recall_head", "recall_medium",
                                                       "recall_tail", "accuracy"]},
                  **{f"recall_{c}": m[f"recall_{c}"] for c in ["AK", "SCC", "VASC", "DF"]}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--artifacts", default=None)
    ap.add_argument("--split-csv", default=None, help="split CSV with a 'source' column, for per-source metrics")
    ap.add_argument("--compare", default=None, help="baseline preds CSV (A) for paired bootstrap; --preds is B")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default=None, help="output JSON (default: next to --preds)")
    args = ap.parse_args()
    df, y, prob = read_preds(args.preds)
    res = {"metrics": compute_metrics(y, prob), "ci95": bootstrap_ci(y, prob, args.n_boot)}
    if args.artifacts:
        res["artifact_gap"] = artifact_gap(df, pd.read_csv(args.artifacts), n_boot=min(500, args.n_boot))
    if args.split_csv:
        res["by_source"] = by_source(df, args.split_csv)
    if args.compare:
        dfa, _, _ = read_preds(args.compare)
        m = df[["image"]].merge(dfa, on="image", how="inner")
        if len(m) != len(df):
            raise SystemExit(f"prediction files cover different images ({len(m)} vs {len(df)})")
        pa = m[[f"prob_{c}" for c in CLASSES]].to_numpy()
        res["paired_vs"] = {"baseline": args.compare,
                            **paired_bootstrap(y, pa, prob, args.n_boot,
                                               keys=("macro_f1", "recall_tail", "balanced_acc"))}
    out = Path(args.out) if args.out else Path(args.preds).with_name(Path(args.preds).stem.replace("preds", "eval") + ".json")
    save_json(res, out)
    m = res["metrics"]
    print(f"macro_f1={m['macro_f1']:.4f} {res['ci95']['macro_f1']}  tail={m['recall_tail']:.4f} {res['ci95']['recall_tail']}")
    if "artifact_gap" in res:
        for k, v in res["artifact_gap"].items():
            print(f"  gap[{k}] = {v.get('gap_macro_f1', float('nan')):.4f} {v.get('gap_ci95')}  (n_with={v['n_with']})")
    for s, v in res.get("by_source", {}).items():
        print(f"  source {s:8s} n={v['n']:5d} macro_f1={v['macro_f1']:.4f} tail={v['recall_tail']:.4f}")
    if "paired_vs" in res:
        for k in ("macro_f1", "recall_tail", "balanced_acc"):
            v = res["paired_vs"][k]
            print(f"  {k}: B-A = {v['diff']:+.4f} CI {np.round(v['ci95'], 4).tolist()} p(B<=A)={v['p_b_not_better']:.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
