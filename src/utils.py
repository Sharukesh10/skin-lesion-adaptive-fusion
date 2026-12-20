"""Shared utilities: config loading, path resolution, seeding, device, IO, checkpoints, logging.

Everything uses :mod:`pathlib` so the same code runs on Linux (Colab) and Windows (PowerShell).
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"


# --------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------
def get_logger(name: str = "skin-fusion", log_file: Optional[Path] = None) -> logging.Logger:
    """Return a console (and optional file) logger with a clean, readable format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s | %(message)s", datefmt="%H:%M:%S")
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.propagate = False
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        already = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve()
            for h in logger.handlers
        )
        if not already:
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s | %(message)s"))
            logger.addHandler(fh)
    return logger


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
def _set_by_dotted_key(cfg: Dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Apply ``section.key=value`` overrides. Values are parsed as YAML (numbers, bools, lists)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like section.key=value")
        key, raw = item.split("=", 1)
        _set_by_dotted_key(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def load_config(path: Optional[str | Path] = None, overrides: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Load the YAML config and apply CLI overrides."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return apply_overrides(cfg, overrides)


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add ``--config`` and repeated ``--set`` arguments to a parser."""
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to config.yaml")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[],
        help="Override a config value, e.g. --set train.epochs=5 (repeatable)",
    )
    return parser


def resolve_path(p: str | Path) -> Path:
    """Resolve a config path relative to the project root unless it is already absolute."""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def cfg_path(cfg: Dict[str, Any], key: str) -> Path:
    """Shortcut: ``cfg_path(cfg, 'checkpoints_dir')`` -> absolute Path."""
    return resolve_path(cfg["paths"][key])


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    for key in ("artifacts_dir", "splits_dir", "checkpoints_dir", "results_dir", "plots_dir"):
        cfg_path(cfg, key).mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------------------
# Reproducibility / device
# --------------------------------------------------------------------------------------
def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Seed python, numpy and torch (CPU + CUDA)."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn`` that derives numpy/random seeds from torch's per-worker seed."""
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(prefer: str = "auto") -> "torch.device":
    import torch

    if prefer == "cpu":
        return torch.device("cpu")
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------------------
def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if np.isnan(v) else v
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj: Any, path: str | Path, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, indent=indent)
    return path


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_yaml(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_to_jsonable(obj), f, sort_keys=False)
    return path


def to_python(obj: Any) -> Any:
    """Convert numpy scalars/arrays inside nested containers to plain python (checkpoint-safe)."""
    return _to_jsonable(obj)


# --------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------
def save_checkpoint(state: Dict[str, Any], path: str | Path) -> Path:
    """Atomically save a checkpoint (write to tmp then rename: safe against Colab disconnects)."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: str | Path, map_location: Any = "cpu") -> Dict[str, Any]:
    """Load a checkpoint, preferring the safe ``weights_only`` loader."""
    import torch

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:  # older torch, or non-primitive objects in a self-produced checkpoint
        return torch.load(path, map_location=map_location, weights_only=False)


def count_parameters(model: "torch.nn.Module") -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def format_table(rows: List[Dict[str, Any]], columns: Optional[List[str]] = None, floatfmt: str = "{:.4f}") -> str:
    """Render rows as a GitHub-flavoured Markdown table (no external dependency)."""
    if not rows:
        return "(empty)"
    columns = columns or list(rows[0].keys())

    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return "nan" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join([header, sep, *body])
