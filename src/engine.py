"""Training and inference helpers."""
from __future__ import annotations

import math
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.common import CLASSES


def get_device(pref: str | None = None) -> torch.device:
    if pref:
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def warmup_cosine(total_steps: int, warmup_steps: int, min_ratio: float = 0.0):
    """Linear warm-up then cosine decay; the scheduler is stepped every iteration."""
    def f(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        prog = min(max(prog, 0.0), 1.0)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    return f


def make_loader(ds, batch_size: int, train: bool, num_workers: int, drop_last: bool | None = None, seed: int = 0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=train if drop_last is None else drop_last,
                      persistent_workers=num_workers > 0, generator=g)


@torch.inference_mode()
def predict_logits(model, loader, device, amp: bool = True, logit_key: str = "logits"):
    model.eval()
    logits, labels, idxs = [], [], []
    for b in loader:
        x = b["image"].to(device, non_blocking=True)
        with autocast(device, amp):
            out = model(x)
        logits.append(out[logit_key].float().cpu())
        labels.append(torch.as_tensor(b["label"]))
        idxs.append(torch.as_tensor(b["idx"]))
    return torch.cat(logits).numpy(), torch.cat(labels).numpy(), torch.cat(idxs).numpy()


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def preds_frame(df: pd.DataFrame, logits: np.ndarray, labels: np.ndarray, idxs: np.ndarray) -> pd.DataFrame:
    prob = softmax_np(logits)
    out = pd.DataFrame({"image": df.iloc[idxs]["image"].to_numpy(), "label": labels})
    for i, c in enumerate(CLASSES):
        out[f"prob_{c}"] = prob[:, i]
    for i, c in enumerate(CLASSES):
        out[f"logit_{c}"] = logits[:, i]
    out["pred"] = prob.argmax(1)
    return out.sort_values("image").reset_index(drop=True)


def read_preds(path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    prob = df[[f"prob_{c}" for c in CLASSES]].to_numpy()
    return df, df["label"].to_numpy(), prob
