# skin-lt

Rarity-aware lesion-focused learning for long-tailed dermoscopic skin lesion classification (ISIC 2019, 8 classes).
CO3133 Deep Learning project.

## Setup
```bash
git clone https://github.com/giakhang1704/deep-learning-assignment.git skin-lt
cd skin-lt
pip install -r requirements.txt
python -m pytest -q
```

## Data
See `data/README_data.md`. Images are not stored in this repository.

## Training
```bash
python -m src.train --config configs/b3_bs.yaml --seed 0 --out runs
```
Experiments are defined in `configs/`. On Kaggle we use `kaggle/run_experiments.ipynb`.

## Reused code
- ECL (MIT): https://github.com/zylbuaa/ECL, see `third_party/ECL/`
- Yan et al. (IPMI 2019) and ARL (TMI 2019) are re-implemented, see `third_party/`
- timm, PyTorch, scikit-learn

## AI assistance
Parts of this code base were drafted with an AI assistant (Claude) and reviewed by the team.
