"""Jensen-Shannon divergence between predictions on an image and on its artifact-augmented copy."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def js_consistency(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    p, q = logits_a.float().softmax(1), logits_b.float().softmax(1)
    m = ((p + q) / 2).clamp_min(1e-7).log()
    return 0.5 * (F.kl_div(m, p, reduction="batchmean") + F.kl_div(m, q, reduction="batchmean"))
