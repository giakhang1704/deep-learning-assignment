"""Grad-CAM, to compare where models look regardless of architecture."""
from __future__ import annotations

import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) on model.cam_layer()."""

    def __init__(self, model):
        self.model = model
        self.acts = None
        self.grads = None
        layer = model.cam_layer()
        self.h1 = layer.register_forward_hook(self._fwd)
        self.h2 = layer.register_full_backward_hook(self._bwd)

    def _fwd(self, m, i, o):
        self.acts = o if not isinstance(o, (list, tuple)) else o[0]

    def _bwd(self, m, gi, go):
        self.grads = go[0]

    def __call__(self, x: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        self.model.eval()
        x = x.clone().requires_grad_(True)
        out = self.model(x)
        score = out["logits"].gather(1, target[:, None]).sum()
        self.model.zero_grad(set_to_none=True)
        score.backward()
        a, g = self.acts.detach(), self.grads.detach()
        w = g.mean((2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1, keepdim=True))
        return cam, {k: v.detach() for k, v in out.items()}

    def remove(self):
        self.h1.remove()
        self.h2.remove()
