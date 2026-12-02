# ARL (Zhang, Xie, Xia, Shen. Attention Residual Learning for Skin Lesion Classification.
# IEEE TMI 38(9):2092-2103, 2019. DOI 10.1109/TMI.2019.2893944)

Re-implemented for ConvNeXt in `src/models/attn_baselines.py` (`ARLClassifier`); no code copied.

## What the paper specifies (and what we do)
| Item | Paper | Our port |
|---|---|---|
| Block output | Eq. 9: y = x + F(x) + alpha * N[F(x)] * x | same, F(x) = block(x) - x of a ConvNeXt block |
| Normalisation N | Spatial softmax N^S, Eq. 4 (softmax over positions i,j, per channel c). Table V: spatial > channel softmax > mixed sigmoid | spatial softmax over H*W per channel |
| alpha | learnable scale gate (Sec. III.A.3, V.C), init 0.001 when fine-tuning ARL-CNN50 (Sec. IV.B); learned values grow to ~0.07 / 0.24 / 1.5 in low / middle / high layers (Fig. 7) | one learnable scalar per block, init 0.001 (`model.arl_alpha`) |
| Where | every residual block of every stage replaced (Table I) | every ConvNeXt block of the 4 stages (3+3+9+3 = 18) |
| Extra parameters | none besides alpha | none besides alpha (18 scalars) |
| Backbone | ResNet50 (ImageNet init) | ConvNeXt-T (same backbone as all our runs) |

Reported (ISIC 2017, ARL-CNN50 with 1320 extra images, Table III): melanoma AUC 0.875, ACC 0.850;
seborrheic keratosis AUC 0.958, ACC 0.868; average AUC 0.917 (Table IV).

## Differences from the unofficial code (github.com/Vipermdl/ARL)
That re-implementation uses `nn.Softmax2d` (= softmax over CHANNELS) and a FIXED alpha = 0.001.
Both contradict the paper (Eq. 4/Table V; Sec. V.C), so we do not follow it.

## Other differences from the paper
* Backbone ConvNeXt-T instead of ResNet; ConvNeXt blocks use LayerNorm and layer-scale.
* alpha is trained with the backbone learning rate and AdamW weight decay of our protocol.
* No multi-scale patch extraction / 9-crop test averaging (Sec. IV.B): all methods share our protocol.
