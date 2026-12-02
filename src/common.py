"""Constants (classes, groups, artifact types), config loading, seeding and run helpers."""
from __future__ import annotations

import copy
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# column order of ISIC_2019_Training_GroundTruth.csv (UNK has no training images)
CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# frequency groups
GROUPS = {
    "head": ["NV", "MEL"],
    "medium": ["BCC", "BKL"],
    "tail": ["AK", "SCC", "VASC", "DF"],
}
GROUP_IDX = {g: [CLASS_TO_IDX[c] for c in cs] for g, cs in GROUPS.items()}

ARTIFACT_TYPES = ["mvig", "hairmask", "inkmark"]  # mask types of the Wegley et al. release
ARTIFACT_NAMES = {"mvig": "vignetting", "hairmask": "hair+ruler", "inkmark": "ink"}

REPO_ROOT = Path(__file__).resolve().parents[1]


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def _parse_value(s: str) -> Any:
    """Parse a CLI override value with YAML semantics (numbers, bools, null, lists)."""
    return yaml.safe_load(s)


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> dict:
    """Load a YAML config, resolving `inherit:` and dotted overrides such as `train.epochs=1`."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        base = load_config(path.parent / parent)
        cfg = _deep_update(base, cfg)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override must be key=value, got {ov!r}")
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return cfg


def save_yaml(obj: dict, path: str | os.PathLike) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def save_json(obj: Any, path: str | os.PathLike) -> None:
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default, ensure_ascii=False)


def load_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5)
        return out.stdout.strip()
    except Exception:
        return ""


def git_commit() -> str:
    return _git("rev-parse", "HEAD") or "no-git"


def git_tree() -> str:
    """Hash of the code content; unchanged when commits are squashed or rebased."""
    tree = _git("rev-parse", "HEAD^{tree}") or "no-git"
    return tree + (" (uncommitted changes)" if _git("status", "--porcelain", "--untracked-files=no") else "")


def env_report() -> str:
    lines = [f"python: {sys.version.split()[0]}", f"platform: {platform.platform()}", f"git_commit: {git_commit()}", f"git_tree: {git_tree()}"]
    for mod in ["torch", "torchvision", "timm", "numpy", "pandas", "sklearn", "cv2", "PIL"]:
        try:
            m = __import__(mod)
            lines.append(f"{mod}: {getattr(m, '__version__', '?')}")
        except Exception:
            lines.append(f"{mod}: not installed")
    try:
        import torch

        lines.append(f"cuda_available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            lines.append(f"gpu: {torch.cuda.get_device_name(0)}")
            lines.append(f"torch_cuda: {torch.version.cuda}")
    except Exception:
        pass
    return "\n".join(lines)


def ensure_dir(p: str | os.PathLike) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def image_id(name: str) -> str:
    """Normalise an ISIC file name to its image id, e.g. 'ISIC_0000000.jpg' -> 'ISIC_0000000'."""
    stem = Path(name).name
    for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".JPG", ".PNG"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
    return stem
