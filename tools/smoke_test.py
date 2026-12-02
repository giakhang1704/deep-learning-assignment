"""Run every pipeline step on synthetic data with tiny settings (CPU).

    python tools/smoke_test.py
    python tools/smoke_test.py --quick
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
F = "fake_data"
TINY = [f"data.split_dir={F}/splits/lesion", f"data.img_dir={F}/isic2019_256", f"data.mask_dir={F}/masks_isic2019",
        "data.num_workers=0", "model.backbone=convnext_atto", "model.pretrained=false", "train.epochs=2",
        "train.batch_size=8", "train.eval_batch_size=16", "train.amp=false", "optim.warmup_epochs=1"]


def run(cmd: list[str]):
    print("\n$ " + " ".join(cmd), flush=True)
    t = time.time()
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"FAILED ({r.returncode}): {' '.join(cmd)}")
    print(f"  ok ({time.time() - t:.0f}s)")


def train(cfg, name, extra=()):
    run(["-m", "src.train", "--config", f"configs/{cfg}.yaml", "--seed", "0", "--out", f"{F}/runs", "--name", name,
         "--set", *TINY, *extra])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(["tools/make_fake_data.py", "--out", F, "--n", "240"])
    run(["-m", "src.prep.resize", "--src", f"{F}/raw/ISIC_2019_Training_Input", "--dst", f"{F}/isic2019_256",
         "--sizes-out", f"{F}/meta/isic2019_sizes.csv", "--workers", "2"])
    run(["-m", "src.prep.dedup_phash", "--img-dir", f"{F}/isic2019_256", "--out", f"{F}/meta/phash_pairs.csv",
         "--workers", "2"])
    common = ["--gt", f"{F}/raw/ISIC_2019_Training_GroundTruth.csv", "--meta", f"{F}/raw/ISIC_2019_Training_Metadata.csv",
              "--pairs", f"{F}/meta/phash_pairs.csv", "--sizes", f"{F}/meta/isic2019_sizes.csv"]
    run(["-m", "src.prep.make_splits", *common, "--out", f"{F}/splits/lesion"])
    run(["-m", "src.prep.make_splits", *common, "--out", f"{F}/splits/image", "--by", "image"])
    run(["-m", "src.prep.make_splits", *common, "--out", f"{F}/splits/lt100", "--lt-ratio", "100",
         "--base-split", f"{F}/splits/lesion"])
    run(["-m", "src.prep.eda_stats", "--split-dir", f"{F}/splits/lesion", "--img-dir", f"{F}/isic2019_256",
         "--pairs", f"{F}/meta/phash_pairs.csv", "--out", f"{F}/results/eda"])
    run(["-m", "src.prep.artifact_labels", "--inputs", f"{F}/raw/artifacts/masks", "--images",
         f"{F}/splits/lesion/all.csv", "--out", f"{F}/artifact_labels", "--workers", "2"])
    run(["-m", "src.analysis.g0_artifact_by_class", "--split-dir", f"{F}/splits/lesion", "--artifacts",
         f"{F}/artifact_labels/artifacts_all.csv", "--out", f"{F}/results/g0"])
    run(["-m", "src.analysis.g0b_shortcut_probe", "--split-dir", f"{F}/splits/lesion", "--artifacts",
         f"{F}/artifact_labels/artifacts_all.csv", "--out", f"{F}/results/g0"])
    # U-Net pseudo-masks
    run(["-m", "src.prep.resize", "--src", f"{F}/raw/ISIC2018_Task1-2_Training_Input", "--dst", f"{F}/isic2018_256",
         "--workers", "1"])
    run(["-m", "src.prep.resize", "--src", f"{F}/raw/ISIC2018_Task1_Training_GroundTruth", "--dst",
         f"{F}/isic2018_masks_256", "--mask", "--suffix-strip", "_segmentation", "--workers", "1"])
    run(["-m", "src.seg.train_unet", "--img-dir", f"{F}/isic2018_256", "--mask-dir", f"{F}/isic2018_masks_256",
         "--exclude", f"{F}/splits/lesion/val.csv", f"{F}/splits/lesion/test.csv", "--out", f"{F}/runs/unet",
         "--epochs", "2", "--batch-size", "8", "--size", "128", "--no-pretrained", "--num-workers", "0"])
    run(["-m", "src.seg.predict_masks", "--ckpt", f"{F}/runs/unet/unet.pt", "--images", f"{F}/splits/lesion/all.csv",
         "--img-dir", f"{F}/isic2019_256", "--out", f"{F}/masks_isic2019", "--ellipse"])
    # training: baselines + proposed method
    train("b0_ce", "b0_ce")
    train("b3_bs", "b3_bs")
    train("a1_cbam", "a1_cbam")
    train("a1_arl", "a1_arl")
    train("a5_full", "a5_full")
    train("b5_ecl", "b5_ecl")
    if not a.quick:
        for c in ["b1_wce", "b1b_focal", "b2_ldam", "b6_yan", "a1_lap", "a2_focus_g0", "a3_rarity",
                  "a3neg_gamma_m05", "a4_cons", "a4b_view_only", "a6_stage4"]:
            train(c, c)
        train("a3_rarity", "e8_g0.5_l1", ["--no-test"])
        train("a3_rarity", "e8_g0_l1", ["loss.focus.gamma=0"])
    run(["-m", "src.train", "--config", "configs/b0_ce.yaml", "--seed", "0", "--out", f"{F}/runs", "--name",
         "b0_resume", "--set", *TINY, "train.keep_last=true"])
    run(["-m", "src.train", "--config", "configs/b0_ce.yaml", "--seed", "0", "--out", f"{F}/runs", "--name",
         "b0_resume", "--resume", "--set", *TINY, "train.epochs=3"])
    run(["-m", "src.logit_adjust", "--run", f"{F}/runs/b0_ce/seed0", "--split-dir", f"{F}/splits/lesion",
         "--out", f"{F}/runs/b4_logit_adjust/seed0"])
    run(["-m", "src.linear_probe", "--split-dir", f"{F}/splits/lesion", "--img-dir", f"{F}/isic2019_256",
         "--out", f"{F}/runs/b_lp/seed0", "--backbone", "convnext_atto", "--no-pretrained", "--num-workers", "0"])
    # evaluation
    run(["-m", "src.prep.derm7pt", "--root", f"{F}/raw/release_v0", "--isic-dir", f"{F}/isic2019_256",
         "--out", f"{F}/external", "--workers", "1"])
    for r in ["a5_full", "b0_ce"]:
        run(["-m", "src.predict", "--run", f"{F}/runs/{r}/seed0", "--csv", f"{F}/external/derm7pt.csv",
             "--img-dir", f"{F}/external/derm7pt_256", "--tag", "derm7pt", "--num-workers", "0"])
        run(["-m", "src.predict", "--run", f"{F}/runs/{r}/seed0", "--csv", f"{F}/splits/lesion/test.csv",
             "--img-dir", f"{F}/isic2019_256", "--mask-dir", f"{F}/masks_isic2019", "--occlude", "--tag", "occluded",
             "--num-workers", "0"])
        run(["-m", "src.analysis.localize", "--run", f"{F}/runs/{r}/seed0", "--csv", f"{F}/splits/lesion/test.csv",
             "--img-dir", f"{F}/isic2019_256", "--mask-dir", f"{F}/masks_isic2019", "--gt-mask-dir",
             f"{F}/isic2018_masks_256", "--per-class", "5", "--num-workers", "0"])
    run(["-m", "src.evaluate", "--preds", f"{F}/runs/a5_full/seed0/preds_test.csv", "--artifacts",
         f"{F}/artifact_labels/artifacts_all.csv", "--compare", f"{F}/runs/b3_bs/seed0/preds_test.csv", "--n-boot", "100"])
    run(["-m", "src.analysis.aggregate", "--runs", f"{F}/runs", "--tag", "test", "--out", f"{F}/results/tables"])
    run(["-m", "src.analysis.aggregate", "--runs", f"{F}/runs", "--tag", "derm7pt", "--out", f"{F}/results/tables"])
    run(["-m", "src.analysis.figures", "groups", "--runs", f"{F}/runs", "--exps", "b0_ce", "b3_bs", "a5_full",
         "--out", f"{F}/results/figures"])
    run(["-m", "src.analysis.figures", "confusion", "--preds", f"{F}/runs/a5_full/seed0/preds_test.csv",
         "--out", f"{F}/results/figures"])
    run(["-m", "src.analysis.figures", "curves", "--run", f"{F}/runs/a5_full/seed0", "--out", f"{F}/results/figures"])
    if not a.quick:
        run(["-m", "src.analysis.figures", "gamma", "--runs", f"{F}/runs", "--prefix", "e8_g",
             "--out", f"{F}/results/figures"])
    run(["-m", "src.analysis.latency", "--configs", "configs/b3_bs.yaml", "configs/b5_ecl.yaml",
         "configs/a5_full.yaml", "--set", "model.backbone=convnext_atto", "--n-run", "5",
         "--out", f"{F}/results/tables/latency.csv"])
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
