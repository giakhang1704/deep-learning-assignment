"""Summary tables behind the report, built from finished run folders.

    python -m src.analysis.summarize --runs runs --eval-dir results/eval --paired-dir results/paired \\
        --image-split data/splits/image --out results/summary

Inputs: runs/<exp>/seed<k>/ with metrics_{val,test,derm7pt,occluded}.json, history.csv,
metrics_localize_{test,test_pooled}.json and (for the leakage table) preds_test.csv;
<eval-dir>/<exp>_s<k>.json and <paired-dir>/<a>_vs_<b>_s<k>.json written by src.evaluate.
Runs whose name ends in "_imgsplit" were trained on the image-level split and only enter the leakage table.

Outputs (in --out): final_summary.csv, derm7pt_summary.csv, artifact_gap_summary.csv,
occlusion_summary.csv, localize_summary.csv, paired_summary.csv, leakage_summary.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import CLASSES, load_json
from src.metrics import compute_metrics

TAIL_COLS = ["AK", "SCC", "DF", "VASC", "MEL"]


def seeds(runs: Path, imgsplit: bool = False):
    for d in sorted(runs.glob("*/seed*")):
        if d.parent.name.endswith("_imgsplit") == imgsplit:
            yield d.parent.name, int(d.name[4:]), d


def mean_std(df: pd.DataFrame, by: str, cols: list[str]) -> pd.DataFrame:
    g = df.groupby(by)
    out = g[cols].mean().round(4)
    for c in cols:
        out[c + "_std"] = g[c].std().round(4)
    out.insert(0, "n", g.size())
    return out.reset_index()


def final_summary(runs: Path) -> pd.DataFrame:
    rows = []
    for name, s, d in seeds(runs):
        v, t = load_json(d / "metrics_val.json"), load_json(d / "metrics_test.json")
        h = pd.read_csv(d / "history.csv")
        rows.append(dict(run=name, seed=s, best_ep=v["best_epoch"], n_ep=len(h), v_f1=v["macro_f1"],
                         v_tail=v["recall_tail"], t_f1=t["macro_f1"], t_bacc=t["balanced_acc"],
                         t_tail=t["recall_tail"], t_head=t["recall_head"], t_auc=t["auc_macro_ovr"], t_ece=t["ece"],
                         **{f"t_{c}": t[f"recall_{c}"] for c in TAIL_COLS}, gpu_h=h["time_s"].sum() / 3600))
    return pd.DataFrame(rows)


def derm7pt_summary(runs: Path) -> pd.DataFrame:
    keys = ["macro_f1", "balanced_acc", "accuracy", "recall_tail", "ece"]
    rows = [dict(method=n, seed=s, **{k: load_json(d / "metrics_derm7pt.json").get(k) for k in keys})
            for n, s, d in seeds(runs) if (d / "metrics_derm7pt.json").exists()]
    return mean_std(pd.DataFrame(rows), "method", keys)


def artifact_gap_summary(eval_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(eval_dir.glob("*_s*.json")):
        run, s = f.stem.rsplit("_s", 1)
        d = load_json(f)
        r = dict(run=run, seed=int(s), macro_f1=d["metrics"]["macro_f1"])
        r.update({f"gap_{k}": v.get("gap_macro_f1") for k, v in d.get("artifact_gap", {}).items()})
        r.update({f"gapm_{k}": v.get("gap_macro_f1_matched") for k, v in d.get("artifact_gap", {}).items()})
        r.update({f"f1_{k}": v["macro_f1"] for k, v in d.get("by_source", {}).items()})
        rows.append(r)
    return pd.DataFrame(rows)


def occlusion_summary(runs: Path) -> pd.DataFrame:
    rows = []
    for n, s, d in seeds(runs):
        if not (d / "metrics_occluded.json").exists():
            continue
        o, t = load_json(d / "metrics_occluded.json"), load_json(d / "metrics_test.json")
        rows.append(dict(method=n, seed=s, occ_macro_f1=o["macro_f1"], occ_bacc=o["balanced_acc"],
                         occ_tail=o["recall_tail"], occ_acc=o["accuracy"],
                         retained_frac=o["macro_f1"] / t["macro_f1"]))
    return mean_std(pd.DataFrame(rows), "method", ["occ_macro_f1", "occ_bacc", "occ_tail", "occ_acc", "retained_frac"])


def localize_summary(runs: Path) -> pd.DataFrame:
    rows = []
    for n, s, d in seeds(runs):
        r = dict(method=n, seed=s)
        for tag, pre in [("test", "last"), ("test_pooled", "pooled")]:
            f = d / f"metrics_localize_{tag}.json"
            if not f.exists():
                continue
            m = load_json(f)
            for g in ["all", "tail", "correct", "wrong"]:
                for k, v in m[g].items():
                    if k != "n" and not (pre == "last" and k.startswith("att")):
                        r[f"{pre}_{g}_{k}"] = v
        if len(r) > 2:
            rows.append(r)
    df = pd.DataFrame(rows)
    return mean_std(df, "method", [c for c in df.columns if c not in ("method", "seed")])


def paired_summary(paired_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(paired_dir.glob("*_vs_*_s*.json")):
        comp, s = f.stem.rsplit("_s", 1)
        p = load_json(f)["paired_vs"]
        for k in ("macro_f1", "recall_tail", "balanced_acc"):
            v = p[k]
            rows.append(dict(comparison=comp, seed=int(s), metric=k, a=v["a"], b=v["b"], diff_b_minus_a=v["diff"],
                             ci_lo=v["ci95"][0], ci_hi=v["ci95"][1], p_b_not_better=v["p_b_not_better"]))
    return pd.DataFrame(rows).round(4)


def leakage_summary(runs: Path, image_split: Path) -> pd.DataFrame:
    """Lesion-level vs image-level split (seed 0); image-split test images grouped by whether their lesion
    group also has images in the image-split training set."""
    train_groups = set(pd.read_csv(image_split / "train.csv")["group_id"])
    test = pd.read_csv(image_split / "test.csv")[["image", "group_id"]]
    rows = []
    for n, s, d in seeds(runs, imgsplit=True):
        if s != 0:
            continue
        base = n[: -len("_imgsplit")]
        lesion = runs / base / "seed0"
        p = pd.read_csv(d / "preds_test.csv").merge(test, on="image")
        seen = p["group_id"].isin(train_groups).to_numpy()
        y, prob = p["label"].to_numpy(), p[[f"prob_{c}" for c in CLASSES]].to_numpy()
        f1 = lambda mask: compute_metrics(y[mask], prob[mask])["macro_f1"]
        rows.append(dict(method=base, split="lesion", test_macro_f1=load_json(lesion / "metrics_test.json")["macro_f1"],
                         derm7pt_macro_f1=load_json(lesion / "metrics_derm7pt.json")["macro_f1"]))
        rows.append(dict(method=base, split="image", test_macro_f1=load_json(d / "metrics_test.json")["macro_f1"],
                         test_seen_lesion=f1(seen), test_unseen_lesion=f1(~seen), share_seen=float(seen.mean()),
                         derm7pt_macro_f1=load_json(d / "metrics_derm7pt.json")["macro_f1"]))
    return pd.DataFrame(rows).round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--eval-dir", default=None)
    ap.add_argument("--paired-dir", default=None)
    ap.add_argument("--image-split", default=None, help="image-level split dir (for the leakage table)")
    ap.add_argument("--out", default="results/summary")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"final_summary": final_summary(runs), "derm7pt_summary": derm7pt_summary(runs),
              "occlusion_summary": occlusion_summary(runs), "localize_summary": localize_summary(runs)}
    if a.eval_dir:
        tables["artifact_gap_summary"] = artifact_gap_summary(Path(a.eval_dir))
    if a.paired_dir:
        tables["paired_summary"] = paired_summary(Path(a.paired_dir))
    if a.image_split:
        tables["leakage_summary"] = leakage_summary(runs, Path(a.image_split))
    for k, df in tables.items():
        df.to_csv(out / f"{k}.csv", index=False)
        print(f"-> {out / k}.csv ({len(df)} rows)")
    f = tables["final_summary"].groupby("run")[["t_f1", "t_tail"]].agg(["mean", "std", "size"]).round(3)
    print(f.sort_values(("t_f1", "mean"), ascending=False).to_string())


if __name__ == "__main__":
    main()
