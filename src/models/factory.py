from __future__ import annotations

from src.common import NUM_CLASSES
from src.models.attn_baselines import ARLClassifier, CBAMPoolClassifier
from src.models.ecl import ECLClassifier
from src.models.gap import GAPClassifier
from src.models.lap import LAPClassifier


def build_model(cfg: dict, cls_num_list=None):
    m = cfg["model"]
    t = m.get("type", "gap")
    common = dict(backbone=m.get("backbone", "convnext_tiny.fb_in1k"), num_classes=NUM_CLASSES,
                  pretrained=m.get("pretrained", True), drop_path=m.get("drop_path", 0.0))
    if t == "gap":
        return GAPClassifier(**common, normed_head=cfg["loss"].get("cls") == "ldam", drop=m.get("drop", 0.0))
    if t == "lap":
        return LAPClassifier(**common, hidden=m.get("lap_hidden", 128), use_stage3=m.get("lap_stage3", True),
                             drop=m.get("drop", 0.0))
    if t == "cbam":
        return CBAMPoolClassifier(**common, use_stage3=m.get("lap_stage3", True),
                                  reduction=m.get("cbam_reduction", 16), drop=m.get("drop", 0.0))
    if t == "arl":
        return ARLClassifier(**common, alpha=m.get("arl_alpha", 0.001),
                             learnable_alpha=m.get("arl_learnable_alpha", True), stages=tuple(m.get("arl_stages", [0, 1, 2, 3])),
                             drop=m.get("drop", 0.0))
    if t == "ecl":
        return ECLClassifier(**common, feat_dim=m.get("ecl_feat_dim", 128), cls_num_list=cls_num_list)
    raise ValueError(f"unknown model.type {t}")
