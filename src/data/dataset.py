"""PyTorch Dataset for HAM10000 with dynamic metadata masking (train) and deterministic eval regimes.

Training (``mode="train"``): every time a sample is drawn, its metadata regime is re-sampled:

* complete (p_complete): keep every field that is genuinely available
* partial  (p_partial):  drop 1 or 2 of the 3 fields at random
* none     (p_none):     drop all fields (image-only)

Evaluation (``mode`` = one of the eval regimes) is fully deterministic:

* ``full``              - all genuinely available fields
* ``partial_age_only``  - keep age, drop sex + localization
* ``partial_no_age``    - drop age
* ``partial_no_sex``    - drop sex
* ``partial_no_loc``    - drop localization
* ``none``              - drop everything (image-only)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.preprocessing import MetadataPreprocessor
from src.utils import cfg_path, seed_worker

EVAL_KEEP: Dict[str, tuple] = {
    "full": (1, 1, 1),
    "partial_age_only": (1, 0, 0),
    "partial_no_age": (0, 1, 1),
    "partial_no_sex": (1, 0, 1),
    "partial_no_loc": (1, 1, 0),
    "none": (0, 0, 0),
}
EVAL_MODE_LABELS: Dict[str, str] = {
    "full": "Full metadata",
    "partial_age_only": "Partial: age only",
    "partial_no_age": "Partial: age missing",
    "partial_no_sex": "Partial: sex missing",
    "partial_no_loc": "Partial: location missing",
    "none": "Image-only (all metadata missing)",
}


def sample_train_keep(p_complete: float, p_partial: float, p_none: float, generator: Optional[torch.Generator] = None) -> np.ndarray:
    """Sample a (age, sex, loc) keep vector following the configured regime probabilities."""
    total = p_complete + p_partial + p_none
    if total <= 0:
        raise ValueError("Masking probabilities must sum to a positive value")
    u = float(torch.rand(1, generator=generator)) * total
    if u < p_complete:
        return np.ones(3, dtype=np.float32)
    if u < p_complete + p_partial:
        n_drop = 1 + int(torch.randint(0, 2, (1,), generator=generator))  # 1 or 2 fields
        drop = torch.randperm(3, generator=generator)[:n_drop].numpy()
        keep = np.ones(3, dtype=np.float32)
        keep[drop] = 0.0
        return keep
    return np.zeros(3, dtype=np.float32)


def resolve_image_dir(cfg: Dict[str, Any]) -> Path:
    """Prefer the resized cache when enabled and populated, else the merged original images."""
    if cfg["data"].get("use_resized_cache", True):
        resized = cfg_path(cfg, "resized_image_dir")
        if resized.exists() and any(resized.glob("*.jpg")):
            return resized
    return cfg_path(cfg, "image_dir")


class HAM10000Dataset(Dataset):
    """Returns dicts with ``image``, ``meta``, ``mask``, ``label``, ``index``."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str | Path,
        preprocessor: MetadataPreprocessor,
        class_names: Sequence[str],
        transform: Optional[Callable] = None,
        mode: str = "full",
        masking_probs: Sequence[float] = (0.5, 0.3, 0.2),
        use_masking: bool = True,
        image_ext: str = ".jpg",
    ) -> None:
        if mode != "train" and mode not in EVAL_KEEP:
            raise ValueError(f"mode must be 'train' or one of {list(EVAL_KEEP)}; got '{mode}'")
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.pre = preprocessor
        self.class_to_idx = {c: i for i, c in enumerate(class_names)}
        self.transform = transform
        self.mode = mode
        self.masking_probs = tuple(float(p) for p in masking_probs)
        self.use_masking = use_masking
        self.image_ext = image_ext

        missing = set(self.df["dx"]) - set(self.class_to_idx)
        if missing:
            raise ValueError(f"Unknown labels in dataframe: {missing}")
        self.labels = self.df["dx"].map(self.class_to_idx).to_numpy(dtype=np.int64)
        self.ages = self.df[preprocessor.age_col].tolist()
        self.sexes = self.df[preprocessor.sex_col].tolist()
        self.locs = self.df[preprocessor.loc_col].tolist()
        self.image_ids = self.df["image_id"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.df)

    def set_mode(self, mode: str) -> None:
        if mode != "train" and mode not in EVAL_KEEP:
            raise ValueError(f"Unknown mode '{mode}'")
        self.mode = mode

    def keep_vector(self) -> np.ndarray:
        if self.mode == "train":
            if not self.use_masking:
                return np.ones(3, dtype=np.float32)
            return sample_train_keep(*self.masking_probs)
        return np.asarray(EVAL_KEEP[self.mode], dtype=np.float32)

    def load_image(self, idx: int) -> Image.Image:
        path = self.image_dir / f"{self.image_ids[idx]}{self.image_ext}"
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as im:
            return im.convert("RGB")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img = self.load_image(idx)
        image = self.transform(img) if self.transform else torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
        meta, mask = self.pre.encode(self.ages[idx], self.sexes[idx], self.locs[idx], keep=self.keep_vector())
        return {
            "image": image,
            "meta": torch.from_numpy(meta),
            "mask": torch.from_numpy(mask),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "index": torch.tensor(idx, dtype=torch.long),
        }


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int = 42, drop_last: bool = False) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=num_workers > 0,
    )
