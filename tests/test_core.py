"""Unit tests. Run: python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from src.common import CLASSES, load_config
from src.data.artifact_aug import add_artifacts, allowed_region
from src.engine import warmup_cosine
from src.losses.classification import LDAM, BalancedSoftmax, Focal, WeightedCE
from src.losses.consistency import js_consistency
from src.losses.ecl import BHP, CEWeight
from src.losses.focus import energy_in_mask, focus_loss, prepare_mask, rarity_weights
from src.metrics import bootstrap_ci, compute_metrics, paired_bootstrap, wilson_ci
from src.prep.make_splits import assign_folds, build_groups, check_no_leak, fold_to_split

COUNTS = np.array([4522, 12875, 3323, 867, 2624, 239, 253, 628])  # ISIC 2019 counts


@pytest.mark.parametrize("gamma", [-0.5, 0.0, 0.5, 1.0])
def test_rarity_weights_sample_mean_is_one(gamma):
    w = rarity_weights(COUNTS, gamma)
    sample_mean = (torch.tensor(COUNTS, dtype=torch.float) * w).sum() / COUNTS.sum()
    assert torch.isclose(sample_mean, torch.tensor(1.0), atol=1e-5)


def test_rarity_weights_direction():
    assert torch.allclose(rarity_weights(COUNTS, 0.0), torch.ones(8))
    w = rarity_weights(COUNTS, 0.5)
    assert w[CLASSES.index("DF")] > w[CLASSES.index("NV")]
    wn = rarity_weights(COUNTS, -0.5)
    assert wn[CLASSES.index("DF")] < wn[CLASSES.index("NV")]


def test_focus_loss_inside_vs_outside():
    att_in = torch.zeros(1, 1, 4, 4); att_in[0, 0, 1, 1] = 1.0
    att_out = torch.zeros(1, 1, 4, 4); att_out[0, 0, 3, 3] = 1.0
    m = torch.zeros(1, 1, 4, 4); m[0, 0, :2, :2] = 1
    w = torch.ones(8)
    y = torch.tensor([0])
    assert focus_loss(att_in, m, y, w).item() == pytest.approx(0.0)
    assert focus_loss(att_out, m, y, w).item() == pytest.approx(1.0)
    assert focus_loss(att_out, m, y, w, valid=torch.tensor([False])).item() == pytest.approx(0.0)


def test_prepare_mask_binary_and_dilated():
    m = torch.zeros(1, 1, 224, 224); m[..., 96:128, 96:128] = 1
    s = prepare_mask(m, (14, 14), dilate_cells=1.0, mode="nearest")
    assert s.shape == (1, 1, 14, 14)
    assert set(torch.unique(s).tolist()) <= {0.0, 1.0}
    s0 = prepare_mask(m, (14, 14), dilate_cells=0.0)
    assert s.sum() > s0.sum()  # dilation enlarges the region
    sa = prepare_mask(m, (14, 14), mode="area")
    assert 0 <= sa.min() and sa.max() <= 1


def test_energy_in_mask():
    sal = torch.zeros(1, 1, 8, 8); sal[..., :4, :] = 1
    m = torch.zeros(1, 1, 8, 8); m[..., :4, :] = 1
    assert energy_in_mask(sal, m).item() == pytest.approx(1.0)


def test_balanced_softmax_equals_ce_plus_log_prior():
    logits, y = torch.randn(16, 8), torch.randint(0, 8, (16,))
    ref = F.cross_entropy(logits + torch.log(torch.tensor(COUNTS, dtype=torch.float)), y)
    assert torch.isclose(BalancedSoftmax(COUNTS)(logits, y), ref, atol=1e-5)


def test_focal_gamma0_is_ce():
    logits, y = torch.randn(16, 8), torch.randint(0, 8, (16,))
    assert torch.isclose(Focal(0.0)(logits, y), F.cross_entropy(logits, y), atol=1e-5)


def test_wce_and_ldam_run():
    logits, y = torch.randn(16, 8), torch.randint(0, 8, (16,))
    assert torch.isfinite(WeightedCE(COUNTS)(logits, y))
    ld = LDAM(COUNTS, drw_epoch=2)
    assert torch.isfinite(ld(logits.tanh(), y, epoch=0)) and torch.isfinite(ld(logits.tanh(), y, epoch=3))


def test_js_consistency():
    a = torch.randn(4, 8)
    assert js_consistency(a, a).item() == pytest.approx(0.0, abs=1e-6)
    assert js_consistency(a, torch.randn(4, 8)).item() > 0


def test_ecl_losses():
    from src.models.ecl import get_proxies_num
    pn = get_proxies_num(COUNTS)
    assert pn[CLASSES.index("NV")] == 1 and pn[CLASSES.index("DF")] > pn[CLASSES.index("MEL")]
    proxy = F.normalize(torch.randn(sum(pn), 16), dim=1)
    feats = F.normalize(torch.randn(6, 2, 16), dim=2)
    y = torch.tensor([0, 1, 1, 5, 6, 7])
    assert torch.isfinite(BHP(COUNTS, pn)(proxy, feats, y))
    ce = CEWeight(COUNTS, 5, 12, 25)
    logits = torch.randn(6, 8)
    for e in [1, 8, 20]:
        assert torch.isfinite(ce(logits, y, e, [0.5] * 8))
    assert torch.isclose(ce(logits, y, 1), F.cross_entropy(logits, y))


def test_lap_attention_sums_to_one():
    from src.models.lap import LAPClassifier
    m = LAPClassifier("convnext_atto", pretrained=False).eval()
    out = m(torch.randn(2, 3, 224, 224))
    assert out["logits"].shape == (2, 8)
    assert out["att"].shape == (2, 1, 14, 14)
    assert torch.allclose(out["att"].flatten(1).sum(1), torch.ones(2), atol=1e-5)
    m4 = LAPClassifier("convnext_atto", pretrained=False, use_stage3=False).eval()
    assert m4(torch.randn(1, 3, 224, 224))["att"].shape == (1, 1, 7, 7)


def test_gradcam_on_all_model_types():
    from src.explain import GradCAM
    from src.models.ecl import ECLClassifier
    from src.models.gap import GAPClassifier
    from src.models.lap import LAPClassifier
    for m in [GAPClassifier("convnext_atto", pretrained=False), LAPClassifier("convnext_atto", pretrained=False),
              ECLClassifier("convnext_atto", pretrained=False, cls_num_list=COUNTS)]:
        cam = GradCAM(m)
        c, _ = cam(torch.randn(2, 3, 224, 224), torch.tensor([0, 1]))
        cam.remove()
        assert c.shape[0] == 2 and c.shape[1] == 1 and (c >= 0).all()


def test_unet_shape():
    from src.models.unet import UNet
    assert UNet("resnet18", pretrained=False)(torch.randn(1, 3, 128, 128)).shape == (1, 1, 128, 128)


def test_artifacts_never_touch_lesion():
    rng = np.random.default_rng(0)
    img = np.full((224, 224, 3), 180, np.uint8)
    mask = np.zeros((224, 224), np.uint8); mask[80:150, 70:160] = 1
    for _ in range(20):
        out = add_artifacts(img, mask, rng, 1, 4)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert (out[mask == 1] == img[mask == 1]).all()
    assert allowed_region(None, img.shape).sum() > 0


def test_joint_transform_keeps_mask_binary_and_aligned():
    from src.data import transforms as T
    img = torch.zeros(3, 256, 320, dtype=torch.uint8); img[:, 100:150, 120:200] = 255
    m = torch.zeros(1, 256, 320, dtype=torch.uint8); m[:, 100:150, 120:200] = 1
    for _ in range(10):
        ti, tm = T.geometric_train(224)(T.to_image(img), T.to_mask(m))
        assert ti.shape[-2:] == tm.shape[-2:] == (224, 224)
        assert set(torch.unique(tm).tolist()) <= {0, 1}
        if tm.sum() > 50:  # lesion pixels in the image coincide with the mask
            assert ti[0][tm[0] == 1].float().mean() > 200


def test_lr_schedule_step_units():
    f = warmup_cosine(total_steps=100, warmup_steps=10)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0) and f(99) < 0.01
    assert all(f(s) >= f(s + 1) for s in range(10, 99))


def test_split_no_lesion_leak_and_duplicates_merged():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"image": [f"ISIC_{i:07d}" for i in range(n)],
                       "label": rng.choice(8, n, p=[.18, .5, .13, .04, .1, .0125, .0125, .025]),
                       "lesion_id": [f"HAM_{i // 2:07d}" if i % 5 else np.nan for i in range(n)]})
    pairs = pd.DataFrame({"image_a": ["ISIC_0000001"], "image_b": ["ISIC_0000500"], "is_duplicate": [True]})
    df["group_id"] = build_groups(df, pairs)
    assert df.loc[1, "group_id"] == df.loc[500, "group_id"]
    df["split"] = fold_to_split(assign_folds(df, "lesion", 42))
    check_no_leak(df)
    frac = df["split"].value_counts(normalize=True)
    assert 0.6 < frac["train"] < 0.8 and 0.1 < frac["test"] < 0.2


def test_metrics_perfect_and_bootstrap():
    y = np.repeat(np.arange(8), 10)
    prob = np.eye(8)[y]
    m = compute_metrics(y, prob)
    assert m["macro_f1"] == pytest.approx(1.0) and m["recall_tail"] == pytest.approx(1.0)
    ci = bootstrap_ci(y, prob, n_boot=50)
    assert ci["macro_f1"][0] == pytest.approx(1.0)
    pb = paired_bootstrap(y, prob, prob, n_boot=50)
    assert pb["macro_f1"]["diff"] == 0.0
    lo, hi = wilson_ci(5, 50)
    assert lo < 0.1 < hi


def test_config_inheritance_and_overrides(tmp_path):
    cfg = load_config("configs/a3neg_gamma_m05.yaml", ["train.epochs=3", "loss.focus.lambda=2"])
    assert cfg["model"]["type"] == "lap" and cfg["loss"]["focus"]["gamma"] == -0.5
    assert cfg["loss"]["cls"] == "bs" and cfg["train"]["epochs"] == 3 and cfg["loss"]["focus"]["lambda"] == 2
    assert cfg["data"]["img_size"] == 224  # from base.yaml


def _tiny_cfg(t):
    return {"model": {"type": t, "backbone": "convnext_atto", "pretrained": False}, "loss": {"cls": "bs"}}


@pytest.mark.parametrize("t", ["cbam", "arl"])
def test_attention_baselines_forward(t):
    from src.models import build_model
    m = build_model(_tiny_cfg(t)).eval()
    out = m(torch.randn(2, 3, 64, 64))
    assert out["logits"].shape == (2, len(CLASSES))
    if t == "cbam":
        assert torch.allclose(out["att"].flatten(1).sum(1), torch.ones(2), atol=1e-5)
        assert {id(p) for p in m.cbam.parameters()} <= {id(p) for p in m.head_parameters()}
    else:
        assert m.n_arl_blocks == sum(len(s.blocks) for s in m.backbone.stages)


@pytest.mark.parametrize("t", ["gap", "lap", "cbam", "arl", "ecl"])
def test_drop_path_reaches_backbone(t):
    from timm.layers import DropPath

    from src.models import build_model
    cfg = _tiny_cfg(t)
    cfg["model"]["drop_path"] = 0.2
    rates = [mod.drop_prob for mod in build_model(cfg, cls_num_list=[10] * len(CLASSES)).modules()
             if isinstance(mod, DropPath)]
    assert rates and max(rates) == pytest.approx(0.2)
    cfg["model"]["drop_path"] = 0.0
    assert not any(isinstance(mod, DropPath) for mod in build_model(cfg, cls_num_list=[10] * len(CLASSES)).modules())


def test_arl_alpha_zero_equals_plain_backbone():
    from src.models.attn_baselines import ARLClassifier
    from src.models.gap import GAPClassifier
    torch.manual_seed(0)
    g = GAPClassifier("convnext_atto", pretrained=False).eval()
    a = ARLClassifier("convnext_atto", pretrained=False, alpha=0.0).eval()
    with torch.no_grad():  # layer scale starts at 1e-6 (F(x) ~ 0), use larger values
        for n, p in g.named_parameters():
            if n.endswith("gamma"):
                p.fill_(1.0)
    sd = {}
    for k, v in g.state_dict().items():  # same weights inside the wrapped blocks
        parts = k.split(".")
        if parts[1] == "stages" and parts[3] == "blocks":
            parts.insert(5, "block")
        sd[".".join(parts)] = v
    a.load_state_dict(sd, strict=False)
    x = torch.randn(1, 3, 64, 64)
    assert torch.allclose(a(x)["logits"], g(x)["logits"], atol=1e-5)
    a2 = ARLClassifier("convnext_atto", pretrained=False, alpha=1.0).eval(); a2.load_state_dict(sd, strict=False)
    with torch.no_grad():
        for n, p in a2.named_parameters():
            if n.endswith("alpha"):
                p.fill_(1.0)
    assert not torch.allclose(a2(x)["logits"], g(x)["logits"], atol=1e-5)
    # one learnable alpha per block
    a2.train(); a2(x)["logits"].sum().backward()
    alphas = [p for n, p in a2.named_parameters() if n.endswith("alpha")]
    assert len(alphas) == a2.n_arl_blocks and all(p.grad is not None for p in alphas)


def test_arl_attention_is_spatial_softmax():
    from src.models.attn_baselines import ARLWrap

    class Res(torch.nn.Module):
        def forward(self, x):
            return x + torch.randn_like(x)

    w = ARLWrap(Res(), alpha=1.0)
    x = torch.ones(2, 3, 4, 5)
    torch.manual_seed(0); y = w(x)
    torch.manual_seed(0); out = Res()(x)
    att = y - out
    assert torch.allclose(att.sum((2, 3)), torch.ones(2, 3), atol=1e-5)
