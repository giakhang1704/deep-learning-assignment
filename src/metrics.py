"""Classification metrics, bootstrap confidence intervals and paired bootstrap."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score

from src.common import CLASSES, GROUP_IDX, NUM_CLASSES

LABELS = list(range(NUM_CLASSES))


def ece_score(prob: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = prob.max(1)
    pred = prob.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def per_class_recall(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return recall_score(y, pred, labels=LABELS, average=None, zero_division=0)


def group_recall(rec: np.ndarray, y: np.ndarray | None = None) -> dict:
    """Mean recall over the classes of each group (classes absent from y are skipped)."""
    present = set(np.unique(y)) if y is not None else set(LABELS)
    out = {}
    for g, idx in GROUP_IDX.items():
        idx = [i for i in idx if i in present]
        out[f"recall_{g}"] = float(np.mean(rec[idx])) if idx else float("nan")
    return out


def compute_metrics(y: np.ndarray, prob: np.ndarray, full: bool = True) -> dict:
    """y: (N,) int; prob: (N, K) probabilities."""
    y = np.asarray(y).astype(int)
    pred = prob.argmax(1)
    present = np.unique(y)
    m = {
        "n": int(len(y)),
        # macro-F1 over the classes PRESENT in y (all 8 on ISIC; 6 on Derm7pt)
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y, pred)) if len(present) > 1 else float("nan"),
        "accuracy": float((pred == y).mean()),
    }
    rec = per_class_recall(y, pred)
    m.update(group_recall(rec, y))
    if not full:
        return m
    try:
        if len(present) > 1:
            m["auc_macro_ovr"] = float(roc_auc_score(y, prob[:, present] / prob[:, present].sum(1, keepdims=True),
                                                     multi_class="ovr", average="macro", labels=present))
    except ValueError:
        m["auc_macro_ovr"] = float("nan")
    m["ece"] = ece_score(prob, y)
    f1s = f1_score(y, pred, labels=LABELS, average=None, zero_division=0)
    for i, c in enumerate(CLASSES):
        m[f"recall_{c}"] = float(rec[i]) if i in present else float("nan")
        m[f"f1_{c}"] = float(f1s[i]) if i in present else float("nan")
    m["confusion"] = confusion_matrix(y, pred, labels=LABELS).tolist()
    return m


_BOOT_KEYS = ["macro_f1", "balanced_acc", "recall_tail", "recall_head", "recall_medium", "accuracy"]


def bootstrap_ci(y, prob, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05, keys=_BOOT_KEYS) -> dict:
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    N = len(y)
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, N, N)
        mm = compute_metrics(y[idx], prob[idx], full=False)
        for k in keys:
            vals[k].append(mm[k])
    out = {}
    for k, v in vals.items():
        v = np.array(v, dtype=float)
        out[k] = [float(np.nanpercentile(v, 100 * alpha / 2)), float(np.nanpercentile(v, 100 * (1 - alpha / 2)))]
    return out


def paired_bootstrap(y, prob_a, prob_b, n_boot: int = 1000, seed: int = 0, keys=("macro_f1", "recall_tail")) -> dict:
    """B - A on the same resampled images: mean difference, 95% CI and the share of resamples
    where B <= A (p_b_not_better).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    N = len(y)
    base_a, base_b = compute_metrics(y, prob_a, False), compute_metrics(y, prob_b, False)
    diffs = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, N, N)
        ma, mb = compute_metrics(y[idx], prob_a[idx], False), compute_metrics(y[idx], prob_b[idx], False)
        for k in keys:
            diffs[k].append(mb[k] - ma[k])
    out = {}
    for k, d in diffs.items():
        d = np.array(d)
        out[k] = {"a": base_a[k], "b": base_b[k], "diff": base_b[k] - base_a[k],
                  "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                  "p_b_not_better": float((d <= 0).mean())}
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)
