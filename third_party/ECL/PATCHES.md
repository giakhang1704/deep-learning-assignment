# ECL port - what was reused and what was changed

Source: https://github.com/zylbuaa/ECL (commit on `main`, downloaded 2026-11-25), MIT License (copy in
`third_party/ECL/LICENSE`). Paper: Zhang et al., *ECL: Class-Enhancement Contrastive Learning for
Long-tailed Skin Lesion Classification*, MICCAI 2023.

## Reused (logic kept)
| Our file | Original | Notes |
|---|---|---|
| `src/losses/ecl.py::CEWeight` | `models/loss.py::CE_weight` | 3-stage BWCE: CE -> inverse-frequency^p -> inverse-val-F1^p |
| `src/losses/ecl.py::BHP` | `models/loss.py::BHP` | balanced-hybrid-proxy contrastive loss, same formula |
| `src/models/ecl.py::get_proxies_num` | `train.py::get_proxies_num` | verbatim |
| `src/models/ecl.py::BalancedProxies` | `models/ecl.py::balanced_proxies` | same init (xavier) and normalisation |
| `src/models/ecl.py::ECLClassifier` | `models/ecl.py::ECL_model` | same head (Linear-BN-ReLU-Linear) + linear classifier |
| training loop (in `src/train.py`, `is_ecl` branch) | `train.py` | two views per image; loss = α*BWCE + β*BHP (α=2, β=1); proxy optimiser SGD(lr 0.002, momentum 0.9) whose gradients accumulate over the epoch and is stepped once per epoch (as in the original) |

## Changed (to compare under the same protocol as every other method)
| Item | Original ECL | Ours | Why |
|---|---|---|---|
| Backbone | ResNet-50 (2048-d) | ConvNeXt-T `convnext_tiny.fb_in1k` (768-d) | same backbone for all methods |
| Epochs | 100 (E1=20, E2=50) | 25 (E1=round(0.2*25)=5, E2=round(0.5*25)=12) | same budget; stage boundaries kept as fractions |
| Optimiser (network) | SGD lr 0.002, cosine per epoch | AdamW (lr 1e-4 backbone / 1e-3 head), warm-up + cosine per step | same optimiser as all methods |
| Batch size | 64 | 32 | same as all methods |
| Split | random image-level 3:1:1 | lesion-level 70/15/15 (ours) | leakage-free protocol |
| Model selection | best val accuracy | best val macro-F1 | same rule as all methods |
| Augmentation | view 1 = flip + jitter(0.4); view 2 = crop + flips + rot90 + jitter + grayscale; no normalisation | view 1 = our standard train augmentation; view 2 = ECL's strong view; ImageNet normalisation | pretrained ConvNeXt expects normalised input |
| Device handling | `torch.cuda.FloatTensor` | device-agnostic tensors | runs on CPU tests and GPU |
| BWCE stage 3 | `1/f1` (inf if a class F1 = 0) | `1/max(f1, 1e-3)` | avoid division by zero early in training |
| BHP | `mean_log_prob_pos / mask.sum(1)` | `/ mask.sum(1).clamp_min(1)` | numerical guard only (never 0 in practice) |
