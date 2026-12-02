# skin-lt

Rarity-aware lesion-focused learning for long-tailed dermoscopic skin lesion classification
(ISIC 2019, 8 classes, ConvNeXt-T). CO3133 Deep Learning project, HCMUT.

The method adds lesion-attentive pooling (LAP), a focus loss that keeps the attention map inside a lesion
pseudo-mask with a weight that grows with class rarity, and an artifact-consistency loss. On a lesion-level
split it does not beat the baselines; the report analyses why. Main numbers (test macro-F1, mean ± std over
three seeds; full tables in `results/summary/`):

| Method | ISIC 2019 test | Derm7pt |
|---|---|---|
| B0 cross-entropy | 0.606 ± 0.016 | 0.574 |
| B3 Balanced Softmax | 0.589 ± 0.008 | 0.581 |
| B5 ECL (trained on our split) | **0.618 ± 0.006** | **0.624** |
| B6 Yan et al. (re-implementation) | 0.596 ± 0.007 | 0.548 |
| A5 full method | 0.585 ± 0.005 | 0.544 |

## Setup
```bash
git clone https://github.com/giakhang1704/deep-learning-assignment.git skin-lt
cd skin-lt
pip install -r requirements.txt   # tested with Python 3.12 and torch 2.7.1 (Kaggle: its preinstalled torch)
python -m pytest -q
python tools/smoke_test.py        # whole pipeline on generated fake data, CPU, a few minutes
```

## Data
Images are not stored in this repository; `data/README_data.md` lists the sources and licences
(ISIC 2019 and ISIC 2018 masks: CC BY-NC; artifact masks of Wegley et al.: CC BY-NC 4.0; Derm7pt: research
use). The lesion-level split used in the report is committed in `data/splits/lesion/` with SHA-256 sums.

```bash
# resize (shorter side 256) and record original image sizes
python -m src.prep.resize --src data/raw/ISIC_2019_Training_Input.zip --dst data/isic2019_256 \
    --sizes-out data/meta/isic2019_sizes.csv --workers 8
# near-duplicates: perceptual-hash candidates, confirmed by ConvNeXt-T embedding similarity
python -m src.prep.dedup_phash --img-dir data/isic2019_256 --out data/meta/phash_pairs.csv --workers 8
python -m src.prep.dedup_confirm --pairs data/meta/phash_pairs.csv --img-dir data/isic2019_256 \
    --out data/meta/phash_pairs_confirmed.csv
# lesion-level split and the image-level split for the leakage experiment (both already in the repo;
# these commands recreate them). make_splits also has an --lt-ratio option for a subsampled
# long-tailed train split; no experiment in the report uses it.
python -m src.prep.make_splits --gt data/raw/ISIC_2019_Training_GroundTruth.csv \
    --meta data/raw/ISIC_2019_Training_Metadata.csv --pairs data/meta/phash_pairs_confirmed.csv \
    --sizes data/meta/isic2019_sizes.csv --out data/splits/lesion
python -m src.prep.make_splits --gt data/raw/ISIC_2019_Training_GroundTruth.csv \
    --meta data/raw/ISIC_2019_Training_Metadata.csv --pairs data/meta/phash_pairs_confirmed.csv \
    --sizes data/meta/isic2019_sizes.csv --out data/splits/image --by image
# artifact labels (evaluation only), ISIC 2018 masks, Derm7pt
python -m src.prep.artifact_labels --inputs data/raw/artifacts/*.zip --images data/splits/lesion/all.csv \
    --out data/artifact_labels
python -m src.prep.resize --src data/raw/ISIC2018_Task1_Training_GroundTruth.zip --dst data/isic2018_masks_256 \
    --mask --suffix-strip _segmentation --workers 8
python -m src.prep.derm7pt --root data/raw/release_v0 --isic-dir data/isic2019_256 --out data/external
# data statistics and the class/artifact/source analysis of the introduction
python -m src.prep.eda_stats --split-dir data/splits/lesion --img-dir data/isic2019_256 \
    --pairs data/meta/phash_pairs_confirmed.csv --out results/eda
python -m src.analysis.g0_artifact_by_class --split-dir data/splits/lesion \
    --artifacts data/artifact_labels/artifacts_all.csv --out results/g0
python -m src.analysis.g0b_shortcut_probe --split-dir data/splits/lesion \
    --artifacts data/artifact_labels/artifacts_all.csv --out results/g0
```

Lesion pseudo-masks (U-Net trained on ISIC 2018 masks; validation and test images are excluded):
```bash
python -m src.seg.train_unet --img-dir data/isic2019_256 --mask-dir data/isic2018_masks_256 \
    --exclude data/splits/lesion/val.csv data/splits/lesion/test.csv --out runs/unet
python -m src.seg.predict_masks --ckpt runs/unet/unet.pt --images data/splits/lesion/all.csv \
    --img-dir data/isic2019_256 --out data/masks_isic2019
```

## Training
Every experiment is one config in `configs/` (all share `configs/base.yaml`). Final experiments run for
25 epochs, and the checkpoint with the highest validation macro-F1 is selected for testing:

| Config | Report name | Seeds |
|---|---|---|
| `b0_ce`, `b1_wce`, `b1b_focal`, `b2_ldam`, `b3_bs`, `b5_ecl`, `b6_yan` | B0, B1, B1b, B2, B3, B5 (ECL), B6 (Yan-style baseline) | 0, 1, 2 |
| `a1_lap`, `a2_focus_g0`, `a3_rarity`, `a3neg_gamma_m05`, `a4_cons`, `a5_full` | A1, A2, A3, A3⁻, A4, A5 | 0, 1, 2 |
| `a4b_view_only` | A4b: artifact view in the classification loss, no JS term (λ₂ = 0) | 0, 1, 2 |
| `a1_cbam`, `a1_arl`, `a6_stage4` | A1-CBAM, A1-ARL, A6 | 0 |

```bash
python -m src.train --config configs/a5_full.yaml --seed 0 --out runs        # -> runs/a5_full/seed0/
# image-level split (leakage experiment), seed 0, for b0_ce, b3_bs, a5_full
python -m src.train --config configs/b0_ce.yaml --seed 0 --out runs --name b0_ce_imgsplit \
    --set data.split_dir=data/splits/image
# hyperparameter sweep on the validation split (10 epochs, no test evaluation), e.g.
python -m src.train --config configs/a3_rarity.yaml --seed 0 --no-test --name e8_g0.5_l1 \
    --set train.epochs=10 loss.focus.gamma=0.5 loss.focus.lambda=1
```
The full sweep of Table 5 repeats this command for gamma in {-0.5, 0, 0.5, 1} and lambda_1 in {0.5, 1, 2}
(run `e8_g<gamma>_l<lambda_1>`), once with `loss.focus.lambda=0` (`e8_l0`, no focus loss), and with
`configs/a4_cons.yaml` and `loss.consistency.lambda` in {0.5, 1} (`e8_c0.5`, `e8_c1`). The resulting validation
macro-F1 values are in `results/sweep/sweep_val.csv`.

**Running on Kaggle.** Open `kaggle/run_experiments.ipynb` with the GPU T4 x2 accelerator, attach the datasets
`skin-lt-data` and `masks-isic2019` (see `data/README_data.md`), set `JOBS_GPU0` and `JOBS_GPU1` in the job
configuration cell, for example `[('a5_full', 0, '')]`, and run all cells. The notebook clones this repository,
checks the split checksums, runs the tests and writes `runs.zip`.
A run writes `best.pt`, `history.csv`, `metrics_{val,test}.json` and `preds_{val,test}.csv`. On Kaggle
(two T4 GPUs) we used `kaggle/run_experiments.ipynb`; the training of the 48 reported runs took about 54 GPU-hours (sum of `time_s` in their `history.csv`).
Checkpoints are not in the repository. The `best.pt` of every run in the report (48 runs) and the U-Net
`unet.pt` are on Kaggle: https://www.kaggle.com/datasets/vhuygiakhang/skin-lt-checkpoints. They are in two folders,
`checkpoints_kaggle/runs/` (first upload) and `checkpoints_new_seeds/runs/` (seeds 1 and 2 of `a1_lap`,
`a3neg_gamma_m05` and `b1b_focal`). Merge both `runs/` folders into `runs/` in the repository root (`runs/<config>/seed<k>/best.pt`, `runs/unet/unet.pt`); the evaluation
commands below then run without training. The models were trained on ISIC data (CC BY-NC) and are for
non-commercial research only.

## Evaluation (one command per result in the report)
```bash
R=runs/a5_full/seed0
# Derm7pt (external test) and lesion occlusion
python -m src.predict --run $R --csv data/external/derm7pt.csv --img-dir data/external/derm7pt_256 --tag derm7pt
python -m src.predict --run $R --csv data/splits/lesion/test.csv --img-dir data/isic2019_256 \
    --mask-dir data/masks_isic2019 --occlude --tag occluded
# bootstrap CIs, artifact gaps and macro-F1 per data source
python -m src.evaluate --preds $R/preds_test.csv --artifacts data/artifact_labels/artifacts_all.csv \
    --split-csv data/splits/lesion/test.csv --out results/eval/a5_full_s0.json
# paired bootstrap (B = --preds, A = --compare); we ran a5_full vs b0_ce/b3_bs/b5_ecl/b6_yan
# a3_rarity and a3neg_gamma_m05 vs a2_focus_g0, a1_lap, a4_cons and a4b_view_only vs b3_bs, a4_cons vs
# a4b_view_only, for every seed
python -m src.evaluate --preds $R/preds_test.csv --compare runs/b5_ecl/seed0/preds_test.csv \
    --out results/paired/a5_full_vs_b5_ecl_s0.json
# where the model looks: Grad-CAM (last stage) and LAP attention inside the lesion mask
python -m src.analysis.localize --run $R --csv data/splits/lesion/test.csv --img-dir data/isic2019_256 \
    --mask-dir data/masks_isic2019 --per-class 50
python -m src.analysis.localize --run $R --csv data/splits/lesion/test.csv --img-dir data/isic2019_256 \
    --mask-dir data/masks_isic2019 --per-class 50 --layer pooled
# parameters, GMACs, latency
python -m src.analysis.latency --configs configs/b3_bs.yaml configs/b5_ecl.yaml configs/a5_full.yaml
# all summary tables of the report -> results/summary/
python -m src.analysis.summarize --runs runs --eval-dir results/eval --paired-dir results/paired \
    --image-split data/splits/image --out results/summary
```

| Report | File in `results/summary/` |
|---|---|
| Table 3 (main comparison), Table 4 (ablation), Fig. 4-5 | `final_summary.csv`, `derm7pt_summary.csv` |
| paired bootstrap (H1, H2; Table 9) | `paired_summary.csv` |
| Table 5 (validation sweep of gamma, lambda_1 and lambda_2; 10 epochs, seed 0) | `../sweep/sweep_val.csv` |
| Table 6 (artifact gap, macro-F1 by source) | `artifact_gap_summary.csv` |
| Table 7 (lesion occlusion) | `occlusion_summary.csv` |
| Fig. 6 (image-level vs lesion-level split) | `leakage_summary.csv` |
| Table 8 (energy in mask, last stage, pooled map and LAP attention) | `localize_summary.csv` |

Figures of the report:
```bash
python -m src.analysis.report_figures data
python -m src.analysis.report_figures artifacts
python -m src.analysis.report_figures perclass --runs runs
python -m src.analysis.report_figures losses --runs runs
python -m src.analysis.report_figures tradeoff --summary results/summary/final_summary.csv
python -m src.analysis.report_figures leakage --summary results/summary/leakage_summary.csv
python -m src.analysis.report_figures attention --ckpts "A1 (no focus)=runs/a1_lap/seed0" \
    "A2 (+ focus)=runs/a2_focus_g0/seed0" "A5 (full)=runs/a5_full/seed0"
python -m src.analysis.attention_examples --run-a runs/b3_bs/seed0 --run-b runs/a5_full/seed0 \
    --img-dir data/isic2019_256 --mask-dir data/masks_isic2019 --out results/figures/attention_examples.pdf
```

## Results in this repository
`results/summary/` holds the tables above, `results/eval/` and `results/paired/` the per-run outputs of
`src.evaluate`, and `results/runs/<config>/seed<k>/` the config, training history and metric files of every
run (without checkpoints and prediction files). `results/eda/` and `results/g0/` hold the
data analysis, `results/tuning/` the learning-rate and stochastic-depth tuning, and `results/sweep/` the
focus- and consistency-loss sweep (Table 5).

## Reused code
- **ECL** (Zhang et al., MICCAI 2023), MIT licence: https://github.com/zylbuaa/ECL. Loss functions, proxies
  and training step are ported to our pipeline; `third_party/ECL/PATCHES.md` lists what was kept and what was
  changed, and `third_party/ECL/LICENSE` holds the licence.
- **Yan et al.** (IPMI 2019), official code https://github.com/SaoYan/IPMI2019-AttnMel: not copied. Baseline
  B6 re-implements the idea (attention pooling supervised by the lesion mask) in our pipeline; see
  `third_party/AttnMel/NOTES.md`.
- **ARL** (Zhang et al., IEEE TMI 2019): re-implemented from the paper, no code copied; see
  `third_party/ARL/NOTES.md`.
- **CBAM** (Woo et al., ECCV 2018) and the Jensen-Shannon consistency of AugMix (Hendrycks et al., ICLR 2020):
  written from the papers.
- **Long-tailed losses**: class-balanced weights (Cui et al., CVPR 2019), focal loss (Lin et al., ICCV 2017),
  LDAM-DRW (Cao et al., NeurIPS 2019) and Balanced Softmax (Ren et al., NeurIPS 2020) are written from the
  papers in `src/losses/classification.py`; the LDAM defaults (maximum margin 0.5, scale s = 30, re-weighting
  with beta = 0.9999) are those of the official code https://github.com/kaidic/LDAM-DRW.
- **U-Net** (Ronneberger et al., MICCAI 2015) for the pseudo-masks: decoder written by us in `src/models/unet.py` (training and prediction in `src/seg/`), on the
  ImageNet-pretrained ResNet-18 encoder of timm (`resnet18.a1_in1k`).
- Libraries: PyTorch, torchvision, timm (ConvNeXt-T `convnext_tiny.fb_in1k` and the ResNet-18 encoder of the U-Net), OpenCV,
  scikit-learn, pandas, matplotlib.

## AI assistance
Parts of this code base were drafted with an AI assistant (Claude) and reviewed by the team.
