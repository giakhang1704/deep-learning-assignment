"""Shortcut probe: a random forest that never sees the lesion, only the artifact flags/areas and the
original image size (a proxy for the source). Hyper-parameters are chosen on val; test results come
with bootstrap CIs.

    python -m src.analysis.g0b_shortcut_probe --split-dir data/splits/lesion \\
        --artifacts data/artifact_labels/artifacts_all.csv --out results/g0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier

from src.common import ARTIFACT_TYPES, NUM_CLASSES, ensure_dir, save_json
from src.metrics import bootstrap_ci, compute_metrics

ART_FEATS = [f"flag_{t}" for t in ARTIFACT_TYPES] + [f"area_{t}" for t in ARTIFACT_TYPES]
SIZE_FEATS = ["orig_w", "orig_h", "aspect"]
VARIANTS = {"artifacts+size": ART_FEATS + SIZE_FEATS, "artifacts_only": ART_FEATS, "size_only": SIZE_FEATS}


def full_proba(clf, X) -> np.ndarray:
    p = np.zeros((len(X), NUM_CLASSES))
    p[:, clf.classes_] = clf.predict_proba(X)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", default="results/g0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = ensure_dir(args.out)

    art = pd.read_csv(args.artifacts)
    parts = {s: pd.read_csv(Path(args.split_dir) / f"{s}.csv").merge(art, on="image", how="left")
             for s in ["train", "val", "test"]}
    for s, d in parts.items():
        for c in ART_FEATS:
            d[c] = d[c].fillna(0)
        if {"orig_w", "orig_h"} <= set(d.columns):
            d["aspect"] = d["orig_w"] / d["orig_h"]
        else:
            d["orig_w"] = d["orig_h"] = d["aspect"] = 0.0
    y = {s: d["label"].to_numpy() for s, d in parts.items()}

    results = {}
    rows = []
    for vname, feats in VARIANTS.items():
        X = {s: parts[s][feats].fillna(0).to_numpy(float) for s in parts}
        best, best_f1 = None, -1
        for depth in [4, 8, 16, None]:
            for leaf in [1, 5, 20]:
                clf = RandomForestClassifier(n_estimators=300, max_depth=depth, min_samples_leaf=leaf,
                                             class_weight="balanced_subsample", n_jobs=-1, random_state=args.seed)
                clf.fit(X["train"], y["train"])
                f1 = compute_metrics(y["val"], full_proba(clf, X["val"]), full=False)["macro_f1"]
                if f1 > best_f1:
                    best, best_f1 = (depth, leaf, clf), f1
        depth, leaf, clf = best
        prob = full_proba(clf, X["test"])
        m = compute_metrics(y["test"], prob)
        m["ci95"] = bootstrap_ci(y["test"], prob, n_boot=500, seed=args.seed)
        m["params"] = {"max_depth": depth, "min_samples_leaf": leaf, "val_macro_f1": best_f1}
        m["feature_importance"] = dict(zip(feats, clf.feature_importances_.round(4).tolist()))
        results[vname] = m
        rows.append({"probe": vname, **{k: m[k] for k in ["macro_f1", "balanced_acc", "recall_head",
                                                            "recall_medium", "recall_tail"]},
                     "macro_f1_ci": m["ci95"]["macro_f1"]})

    # chance levels: prior-stratified random guessing (mean over 20 draws) and uniform guessing
    for strat in ["stratified", "uniform"]:
        ms = []
        for s in range(20):
            d = DummyClassifier(strategy=strat, random_state=s).fit(np.zeros((len(y["train"]), 1)), y["train"])
            ms.append(compute_metrics(y["test"], full_proba(d, np.zeros((len(y["test"]), 1))), full=False))
        avg = {k: float(np.nanmean([mm[k] for mm in ms])) for k in ["macro_f1", "balanced_acc", "recall_head",
                                                                    "recall_medium", "recall_tail"]}
        results[f"chance_{strat}"] = avg
        rows.append({"probe": f"chance_{strat}", **avg, "macro_f1_ci": None})

    save_json(results, out / "g0b_probe.json")
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "g0b_probe.csv", index=False)
    txt = ("# G0b: shortcut probe (no lesion information)\n\n" + tab.round(4).to_string(index=False)
           + "\n\nInterpretation: compare macro-F1 / tail recall of the probes with chance. "
             "'artifacts_only' isolates artifacts; 'size_only' isolates source/device.\n")
    (out / "g0b_report.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
