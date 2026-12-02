"""Artifact prevalence per class (Wilson 95% CI), per frequency group and per source, plus a
chi-square test of class vs. flag.

Decision: SKEW if, for at least one artifact type, the head and tail CIs do not overlap.

    python -m src.analysis.g0_artifact_by_class --split-dir data/splits/lesion \\
        --artifacts data/artifact_labels/artifacts_all.csv --out results/g0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from src.common import ARTIFACT_NAMES, ARTIFACT_TYPES, CLASSES, GROUPS, ensure_dir
from src.metrics import wilson_ci


def rate_table(df: pd.DataFrame, by: str, order=None) -> pd.DataFrame:
    rows = []
    for key, sub in df.groupby(by):
        for t in ARTIFACT_TYPES:
            f = sub[f"flag_{t}"].dropna()  # NaN (undecodable mask) is skipped
            k, n = int(f.sum()), len(f)
            lo, hi = wilson_ci(k, n)
            rows.append({by: key, "artifact": ARTIFACT_NAMES[t], "k": k, "n": n,
                         "rate": k / n if n else np.nan, "ci_lo": lo, "ci_hi": hi})
    out = pd.DataFrame(rows)
    if order is not None:
        out[by] = pd.Categorical(out[by], order, ordered=True)
        out = out.sort_values([by, "artifact"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", default="results/g0")
    ap.add_argument("--subset", choices=["all", "train"], default="all")
    args = ap.parse_args()
    out = ensure_dir(args.out)

    df = pd.read_csv(Path(args.split_dir) / "all.csv").merge(pd.read_csv(args.artifacts), on="image", how="left")
    if args.subset == "train":
        df = df[df["split"] == "train"]
    df["group"] = df["label_name"].map({c: g for g, cs in GROUPS.items() for c in cs})

    by_class = rate_table(df, "label_name", CLASSES)
    by_group = rate_table(df, "group", ["head", "medium", "tail"])
    by_source = rate_table(df, "source")
    by_class.to_csv(out / "g0_by_class.csv", index=False)
    by_group.to_csv(out / "g0_by_group.csv", index=False)
    by_source.to_csv(out / "g0_by_source.csv", index=False)

    tests, decision_hits = [], []
    for t in ARTIFACT_TYPES:
        tab = pd.crosstab(df["label_name"], df[f"flag_{t}"])
        if tab.shape[1] == 2:
            chi2, p, dof, _ = chi2_contingency(tab)
        else:
            chi2, p, dof = np.nan, np.nan, 0
        name = ARTIFACT_NAMES[t]
        h = by_group[(by_group["group"] == "head") & (by_group["artifact"] == name)].iloc[0]
        tl = by_group[(by_group["group"] == "tail") & (by_group["artifact"] == name)].iloc[0]
        overlap = not (tl["ci_lo"] > h["ci_hi"] or tl["ci_hi"] < h["ci_lo"])
        if not overlap:
            decision_hits.append(name)
        tests.append({"artifact": name, "chi2": chi2, "dof": dof, "p_value": p,
                      "head_rate": h["rate"], "tail_rate": tl["rate"], "head_tail_CI_overlap": overlap})
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "g0_tests.csv", index=False)
    decision = "SKEW" if decision_hits else "NO SKEW"

    # figure: rate per class with CI, one panel per artifact
    fig, axes = plt.subplots(1, len(ARTIFACT_TYPES), figsize=(4.2 * len(ARTIFACT_TYPES), 3.2), sharey=False)
    for ax, t in zip(np.atleast_1d(axes), ARTIFACT_TYPES):
        sub = by_class[by_class["artifact"] == ARTIFACT_NAMES[t]].set_index("label_name").reindex(CLASSES)
        colors = ["#3b6ea8" if c in GROUPS["head"] else "#8aa9cf" if c in GROUPS["medium"] else "#d9822b"
                  for c in CLASSES]
        ax.bar(CLASSES, sub["rate"], color=colors,
               yerr=[sub["rate"] - sub["ci_lo"], sub["ci_hi"] - sub["rate"]], capsize=2)
        ax.set_title(ARTIFACT_NAMES[t])
        ax.set_ylabel("fraction of images")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Artifact prevalence by class (95% Wilson CI); orange = tail")
    fig.tight_layout()
    fig.savefig(out / "g0_by_class.png", dpi=150)

    md = [f"# G0: artifact prevalence by class ({args.subset} images, n={len(df)})", "",
          f"**Decision: {decision}**" + (f" (non-overlapping head/tail CI for: {', '.join(decision_hits)})"
                                         if decision_hits else ""), "",
          "## Tests", tests.round(4).to_string(index=False), "",
          "## By frequency group", by_group.round(4).to_string(index=False), "",
          "## By class", by_class.round(4).to_string(index=False), "",
          "## By source", by_source.round(4).to_string(index=False)]
    (out / "g0_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
