"""Figures for the report.

    python -m src.analysis.report_figures data      --out ../report/figures
    python -m src.analysis.report_figures artifacts --out ../report/figures
    python -m src.analysis.report_figures perclass  --runs ../kaggle_out/merged/runs --out ../report/figures
    python -m src.analysis.report_figures losses    --runs ../kaggle_out/merged/runs --out ../report/figures
    python -m src.analysis.report_figures attention --ckpts A1=<run> A2=<run> A5=<run> --out ../report/figures

Example images are chosen by a fixed rule (first images by name that satisfy the stated condition),
not by hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.common import CLASSES

ORDER = ["NV", "MEL", "BCC", "BKL", "AK", "SCC", "VASC", "DF"]
TAIL = {"AK", "SCC", "VASC", "DF"}
# categorical slots 1-4 of the reference palette (validated: CVD and normal-vision separation pass)
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
WIDTH = 4.8  # LNCS text width in inches

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
})


def load_img(img_dir: Path, image: str, size: int = 160) -> np.ndarray:
    im = Image.open(img_dir / f"{image}.jpg").convert("RGB") if (img_dir / f"{image}.jpg").exists() \
        else Image.open(next(img_dir.glob(f"{image}.*"))).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size))
    return np.asarray(im)


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------------------------------- data
def fig_data(split_dir: Path, img_dir: Path, out: Path, per_class: int = 2):
    tr = pd.read_csv(split_dir / "train.csv")
    counts = tr["label_name"].value_counts()
    fig, axes = plt.subplots(per_class, len(ORDER), figsize=(WIDTH, WIDTH / len(ORDER) * per_class + 0.25))
    for j, c in enumerate(ORDER):
        names = sorted(tr.loc[tr["label_name"] == c, "image"])[:per_class]
        for i, n in enumerate(names):
            ax = axes[i, j]
            ax.imshow(load_img(img_dir, n))
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f"{c}\n$n$={counts[c]:,}", fontsize=6.5,
                             fontweight="bold" if c in TAIL else "normal")
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    fig.savefig(out / "data_examples.pdf")
    print("->", out / "data_examples.pdf")


# ------------------------------------------------------------------------------------------ artifacts
def fig_artifacts(split_dir: Path, img_dir: Path, art_csv: Path, out: Path):
    al = pd.read_csv(split_dir / "all.csv")
    art = pd.read_csv(art_csv)
    df = al.merge(art, on="image", how="inner")
    df = df[df["source"].isin(["BCN", "HAM", "MSK"])]
    kinds = [("flag_mvig", "Vignetting"), ("flag_inkmark", "Ink marking"), ("flag_hairmask", "Hair / ruler")]
    # visible example: artifact area in the upper part of its distribution
    rng = {"flag_mvig": (0.3, 0.5), "flag_inkmark": (0.1, 0.3), "flag_hairmask": (0.1, 0.3)}
    fig = plt.figure(figsize=(WIDTH, 2.25))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.28)
    left = gs[0].subgridspec(1, 3, wspace=0.04)
    area = {"flag_mvig": "area_mvig", "flag_inkmark": "area_inkmark", "flag_hairmask": "area_hairmask"}
    for k, (flag, name) in enumerate(kinds):
        cand = df[(df[flag] > 0) & (df[area[flag]].between(*rng[flag]))].sort_values("image")
        ax = fig.add_subplot(left[k])
        ax.imshow(load_img(img_dir, cand.iloc[0]["image"]))
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{name}\n({cand.iloc[0]['label_name']}, {cand.iloc[0]['source']})", fontsize=6.5)

    ax = fig.add_subplot(gs[1])
    srcs = ["BCN", "HAM", "MSK"]
    x = np.arange(len(srcs))
    w = 0.26
    colors = [C_BLUE, C_ORANGE, C_AQUA]
    for k, (flag, name) in enumerate(kinds):
        vals = [100 * (df.loc[df["source"] == s, flag] > 0).mean() for s in srcs]
        bars = ax.bar(x + (k - 1) * w, vals, w * 0.92, color=colors[k], label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=5.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n{(df['source'] == s).sum() / 1000:.1f}k" for s in srcs])
    ax.set_ylabel("Images with artifact (%)")
    ax.set_ylim(0, 105)
    ygrid(ax)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.02), handlelength=1)
    fig.savefig(out / "artifacts_by_source.pdf")
    print("->", out / "artifacts_by_source.pdf")


# ------------------------------------------------------------------------------------------- perclass
def fig_perclass(runs: Path, out: Path):
    methods = [("b0_ce", "B0 CE", C_BLUE), ("b3_bs", "B3 Balanced Softmax", C_ORANGE),
               ("b5_ecl", "B5 ECL", C_AQUA), ("a5_full", "A5 (ours)", C_YELLOW)]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.9))
    x = np.arange(len(ORDER))
    w = 0.2
    for k, (m, name, col) in enumerate(methods):
        rec = []
        for f in sorted((runs / m).glob("seed*/metrics_test.json")):
            d = json.load(open(f))
            rec.append([d[f"recall_{c}"] for c in ORDER])
        rec = np.array(rec)
        mu, sd = rec.mean(0), rec.std(0, ddof=1)
        ax.bar(x + (k - 1.5) * w, mu, w * 0.9, yerr=sd, color=col, label=name,
               error_kw=dict(elinewidth=0.6, capsize=1.2, ecolor=INK2))
    ax.set_xticks(x)
    ax.set_xticklabels([c for c in ORDER])
    for t in ax.get_xticklabels():
        if t.get_text() in TAIL:
            t.set_fontweight("bold")
    ax.axvspan(3.5, 7.5, color="#f4f4f4", zorder=0)
    ax.text(5.5, 1.02, "tail classes", ha="center", fontsize=6.5, color=INK2)
    ax.set_ylabel("Test recall")
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.5, 7.5)
    ygrid(ax)
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.06), handlelength=1)
    fig.savefig(out / "perclass_recall.pdf")
    print("->", out / "perclass_recall.pdf")


# --------------------------------------------------------------------------------------------- losses
def fig_losses(runs: Path, out: Path, run: str = "a5_full"):
    hs = [pd.read_csv(f) for f in sorted((runs / run).glob("seed*/history.csv"))]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 1.9))
    series = [("train_cls", "classification", C_BLUE), ("train_focus", "focus (unweighted by $\\lambda_1$)", C_ORANGE),
              ("train_cons", "consistency (JS)", C_AQUA)]
    for key, name, col in series:
        v = np.stack([h[key].to_numpy() for h in hs])
        ep = hs[0]["epoch"].to_numpy() + 1
        ax.plot(ep, v.mean(0), color=col, linewidth=1.4, label=name)
        ax.fill_between(ep, v.min(0), v.max(0), color=col, alpha=0.3, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss (log scale)")
    ax.set_xlim(1, ep[-1])
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, which="major")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2)
    fig.savefig(out / "loss_curves.pdf")
    print("->", out / "loss_curves.pdf")


# ------------------------------------------------------------------------------------------ attention
def fig_attention(ckpts: list[str], split_dir: Path, img_dir: Path, mask_dir: Path, out: Path, n: int = 3):
    import torch
    import torch.nn.functional as F

    from src.data.dataset import ISICDataset
    from src.engine import get_device
    from src.predict import load_run_model

    device = get_device()
    te = pd.read_csv(split_dir / "test.csv")
    te = te[te["label_name"].isin(TAIL)].sort_values("image")
    te = te[[(mask_dir / f"{i}.png").exists() for i in te["image"]]]
    # one image per tail class whose lesion covers 10-50% of the image (fixed rule)
    rows = []
    for c in ["AK", "SCC", "DF", "VASC"]:
        for _, r in te[te["label_name"] == c].iterrows():
            m = np.asarray(Image.open(mask_dir / f"{r['image']}.png").convert("L")) > 127
            if 0.1 <= m.mean() <= 0.5:
                rows.append(r)
                break
    rows = rows[:n]
    sel = pd.DataFrame(rows).reset_index(drop=True)
    ds = ISICDataset(sel, str(img_dir), train=False, mask_dir=str(mask_dir))
    dso = ISICDataset(sel, str(img_dir), train=False, mask_dir=str(mask_dir), occlude=True)
    models = []
    for spec in ckpts:
        name, path = spec.split("=", 1)
        models.append((name, load_run_model(Path(path), device)[0]))
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    ncol = 2 + len(models)
    fig, axes = plt.subplots(len(sel), ncol, figsize=(WIDTH, WIDTH / ncol * len(sel) + 0.3))
    for i in range(len(sel)):
        it, ito = ds[i], dso[i]
        img = (it["image"] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        imo = (ito["image"] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        mask = it["mask"][0].numpy()
        panels = [(img, None, "Image + mask", None), (imo, None, "Lesion occluded", None)]
        for name, model in models:
            with torch.no_grad():
                o = model(it["image"][None].to(device))
            a = F.interpolate(o["att"].float(), size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0]
            a = a.cpu().numpy()
            inside = float((o["att"].float()[0, 0].cpu().numpy() *
                            (F.interpolate(it["mask"][None], size=o["att"].shape[-2:], mode="area")[0, 0].numpy() > 0.5)).sum())
            panels.append((img, a, name, f"{100 * inside:.0f}% in mask"))
        for j, (im, heat, title, note) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(im)
            if heat is not None:
                ax.imshow((heat - heat.min()) / (heat.max() - heat.min() + 1e-12), cmap="magma", alpha=0.55)
            ax.contour(mask, levels=[0.5], colors="#00e5a0" if heat is None and j == 0 else "white", linewidths=0.6)
            if i == 0:
                ax.set_title(title, fontsize=6)
            if j == 0:
                ax.set_ylabel(sel.loc[i, "label_name"], fontsize=6.5, fontweight="bold")
            if note:
                ax.text(0.04, 0.04, note, transform=ax.transAxes, fontsize=5.5, color="white",
                        bbox=dict(facecolor="black", alpha=0.55, pad=1, linewidth=0))
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    fig.savefig(out / "attention_ablation.pdf")
    print("->", out / "attention_ablation.pdf", list(sel["image"]))


# ------------------------------------------------------------------------------------------- tradeoff
NAMES = {"b0_ce": "B0 CE", "b1_wce": "B1 WCE", "b1b_focal": "B1b Focal", "b2_ldam": "B2 LDAM", "b3_bs": "B3 BS", "b5_ecl": "B5 ECL",
         "b6_yan": "B6 Yan-style", "a2_focus_g0": "A2", "a3_rarity": "A3", "a4_cons": "A4", "a5_full": "A5"}


def fig_tradeoff(summary: Path, out: Path):
    d = pd.read_csv(summary)
    d = d[d["run"].isin(NAMES)]
    g = d.groupby("run")[["t_f1", "t_tail"]].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 2.3))
    for grp, col, lab in [("b", C_BLUE, "baselines"), ("a", C_ORANGE, "our variants")]:
        r = g[g.index.str.startswith(grp)]
        ax.errorbar(r[("t_f1", "mean")], r[("t_tail", "mean")], xerr=r[("t_f1", "std")], yerr=r[("t_tail", "std")],
                    fmt="o", ms=4, color=col, ecolor=col, elinewidth=0.6, capsize=0, label=lab,
                    markeredgecolor="white", markeredgewidth=0.6)
        for run, row in r.iterrows():
            off = {"b1b_focal": (-38, -2), "b6_yan": (-16, -10), "a2_focus_g0": (-12, -2), "a5_full": (-13, 3), "a4_cons": (3, -9), "b2_ldam": (3, 4)}.get(run, (3, 3))
            ax.annotate(NAMES[run], (row[("t_f1", "mean")], row[("t_tail", "mean")]), xytext=off,
                        textcoords="offset points", fontsize=5.5, color=INK)
    ax.set_xlabel("Test macro-F1 (mean ± s.d., 3 seeds)")
    ax.set_ylabel("Test tail recall")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", handlelength=1)
    fig.savefig(out / "tradeoff.pdf")
    print("->", out / "tradeoff.pdf")


# -------------------------------------------------------------------------------------------- leakage
def fig_leakage(summary: Path, out: Path):
    d = pd.read_csv(summary).set_index(["method", "split"])
    methods = [("b0_ce", "B0 CE"), ("b3_bs", "B3 BS"), ("a5_full", "A5")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 1.9), gridspec_kw=dict(width_ratios=[2, 1], wspace=0.3))
    x = np.arange(len(methods))
    bars = [("lesion", "test_macro_f1", "lesion split", C_BLUE), ("image", "test_macro_f1", "image split, all", C_ORANGE),
            ("image", "test_seen_lesion", "image split, lesion seen in train", C_AQUA),
            ("image", "test_unseen_lesion", "image split, lesion unseen", C_YELLOW)]
    w = 0.2
    for k, (sp, col, lab, c) in enumerate(bars):
        v = [d.loc[(m, sp), col] for m, _ in methods]
        a1.bar(x + (k - 1.5) * w, v, w * 0.9, color=c, label=lab)
    a1.set_xticks(x)
    a1.set_xticklabels([n for _, n in methods])
    a1.set_ylabel("ISIC test macro-F1")
    a1.set_ylim(0, 1)
    ygrid(a1)
    a1.legend(frameon=False, fontsize=5.8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1)
    for k, (sp, c, lab) in enumerate([("lesion", C_BLUE, "lesion"), ("image", C_ORANGE, "image")]):
        v = [d.loc[(m, sp), "derm7pt_macro_f1"] for m, _ in methods]
        a2.bar(x + (k - 0.5) * 0.35, v, 0.35 * 0.9, color=c)
    a2.set_xticks(x)
    a2.set_xticklabels([n for _, n in methods])
    a2.set_ylabel("Derm7pt macro-F1")
    a2.set_ylim(0, 1)
    ygrid(a2)
    a2.set_title("external set, by training split", fontsize=6.5)
    fig.savefig(out / "leakage.pdf")
    print("->", out / "leakage.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["data", "artifacts", "perclass", "losses", "attention", "tradeoff", "leakage"])
    ap.add_argument("--split-dir", default="data/splits/lesion")
    ap.add_argument("--img-dir", default="data/isic2019_256")
    ap.add_argument("--mask-dir", default="data/masks_isic2019")
    ap.add_argument("--artifacts", default="data/artifact_labels/artifacts_all.csv")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--summary", default="results/final_summary.csv")
    ap.add_argument("--ckpts", nargs="*", default=[])
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.kind == "data":
        fig_data(Path(a.split_dir), Path(a.img_dir), out)
    elif a.kind == "artifacts":
        fig_artifacts(Path(a.split_dir), Path(a.img_dir), Path(a.artifacts), out)
    elif a.kind == "perclass":
        fig_perclass(Path(a.runs), out)
    elif a.kind == "losses":
        fig_losses(Path(a.runs), out)
    elif a.kind == "tradeoff":
        fig_tradeoff(Path(a.summary), out)
    elif a.kind == "leakage":
        fig_leakage(Path(a.summary), out)
    else:
        fig_attention(a.ckpts, Path(a.split_dir), Path(a.img_dir), Path(a.mask_dir), out)


if __name__ == "__main__":
    main()
