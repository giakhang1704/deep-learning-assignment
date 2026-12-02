# Yan et al. (IPMI 2019) - re-implementation note

Paper: Yan, Kawahara, Hamarneh, *Melanoma Recognition via Visual Attention*, IPMI 2019.
Official code: https://github.com/SaoYan/IPMI2019-AttnMel (VGG-16 + attention modules, older PyTorch).

We do not run or copy the official code. Baseline B6 is our re-implementation of the idea inside
our pipeline (same backbone, split, epochs, metrics):

* attention-based pooling on intermediate features -> `src/models/lap.py` (LAP)
* attention supervised by a lesion mask, identical weight for every class -> `src/losses/focus.py`
  with `gamma = 0` (all weights = 1)
* plain cross-entropy -> `configs/b6_yan.yaml`

Differences from the paper: ConvNeXt-T instead of VGG-16, one attention map on fused stage-3/4 features
instead of attention at several VGG layers, penalty = attention mass outside the dilated mask, masks from our U-Net.
