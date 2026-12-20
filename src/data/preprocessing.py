"""Metadata preprocessing (fit on the TRAIN split only) and image transforms.

Metadata vector fed to the MLP::

    [ standardized_age | onehot_sex | onehot_localization | m_age, m_sex, m_loc ]

* ``age``: train-median imputation, train mean/std standardization.
* ``sex`` / ``localization``: one-hot encoders fitted with ``handle_unknown="ignore"`` on the
  train split's *observed* values ("unknown" is treated as missing, not as a category).
* ``m_*``: availability bits - 1 if the field is genuinely provided **and** not masked, else 0.
  A masked/missing field contributes an all-zero one-hot (or the neutral imputed age).

The fitted state is stored as plain python types, so the same file loads on Colab, Windows,
and inside the Streamlit app without depending on a particular scikit-learn version.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

FIELDS: Tuple[str, str, str] = ("age", "sex", "loc")


class MetadataPreprocessor:
    """Encodes (age, sex, localization) + availability mask into a fixed-length float vector."""

    def __init__(
        self,
        age_valid_range: Sequence[float] = (1, 100),
        missing_tokens: Sequence[str] = ("", "unknown", "nan", "none", "null", "na", "n/a"),
        age_col: str = "age",
        sex_col: str = "sex",
        loc_col: str = "localization",
    ) -> None:
        self.age_valid_range = (float(age_valid_range[0]), float(age_valid_range[1]))
        self.missing_tokens = {str(t).strip().lower() for t in missing_tokens}
        self.age_col, self.sex_col, self.loc_col = age_col, sex_col, loc_col
        self.age_median: Optional[float] = None
        self.age_mean: Optional[float] = None
        self.age_std: Optional[float] = None
        self.sex_categories: List[str] = []
        self.loc_categories: List[str] = []
        self.fitted = False

    # ------------------------------------------------------------------ parsing
    def parse_age(self, value: Any) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, str):
            if value.strip().lower() in self.missing_tokens:
                return None
            try:
                value = float(value)
            except ValueError:
                return None
        try:
            v = float(value)
        except (TypeError, ValueError):
            return None
        if math.isnan(v) or not (self.age_valid_range[0] <= v <= self.age_valid_range[1]):
            return None
        return v

    def parse_category(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, float) and math.isnan(value):
            return None
        s = str(value).strip().lower()
        return None if s in self.missing_tokens else s

    # ------------------------------------------------------------------ fitting
    def fit(self, train_df: pd.DataFrame) -> "MetadataPreprocessor":
        """Fit imputation/standardization stats and one-hot encoders on the TRAIN split only."""
        from sklearn.preprocessing import OneHotEncoder

        for col in (self.age_col, self.sex_col, self.loc_col):
            if col not in train_df.columns:
                raise KeyError(f"Metadata column '{col}' not found. Available: {list(train_df.columns)}")

        ages = np.array([a for a in map(self.parse_age, train_df[self.age_col]) if a is not None], dtype=np.float64)
        if len(ages) == 0:
            raise ValueError("No valid ages in the training split; cannot fit the age imputer.")
        self.age_median = float(np.median(ages))
        self.age_mean = float(ages.mean())
        self.age_std = float(ages.std()) if ages.std() > 1e-6 else 1.0

        def fit_ohe(col: str) -> List[str]:
            vals = [v for v in map(self.parse_category, train_df[col]) if v is not None]
            if not vals:
                raise ValueError(f"No observed values for '{col}' in the training split.")
            try:
                enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            except TypeError:  # scikit-learn < 1.2
                enc = OneHotEncoder(handle_unknown="ignore", sparse=False)
            enc.fit(np.array(vals, dtype=object).reshape(-1, 1))
            return [str(c) for c in enc.categories_[0]]

        self.sex_categories = fit_ohe(self.sex_col)
        self.loc_categories = fit_ohe(self.loc_col)
        self.fitted = True
        return self

    # ------------------------------------------------------------------ encoding
    @property
    def feature_dim(self) -> int:
        """Length of [age | sex one-hot | loc one-hot] (without mask bits)."""
        return 1 + len(self.sex_categories) + len(self.loc_categories)

    @property
    def in_dim(self) -> int:
        """Length of the full MLP input (features + 3 availability bits)."""
        return self.feature_dim + 3

    @property
    def imputed_age_value(self) -> float:
        return (self.age_median - self.age_mean) / self.age_std

    def _check(self) -> None:
        if not self.fitted:
            raise RuntimeError("MetadataPreprocessor is not fitted. Call fit(train_df) or load().")

    def availability(self, age: Any, sex: Any, loc: Any) -> np.ndarray:
        """Which fields are genuinely present and encodable (before any masking)."""
        self._check()
        a = self.parse_age(age) is not None
        s = self.parse_category(sex)
        l = self.parse_category(loc)
        return np.array(
            [a, s is not None and s in self.sex_categories, l is not None and l in self.loc_categories],
            dtype=np.float32,
        )

    def encode(self, age: Any, sex: Any, loc: Any, keep: Sequence[float] = (1, 1, 1)) -> Tuple[np.ndarray, np.ndarray]:
        """Encode one record.

        Args:
            keep: per-field keep flags (age, sex, loc). A 0 masks the field even if it is present.

        Returns:
            (meta_vector[in_dim], mask[3]) as float32 arrays. ``meta_vector`` already ends with the mask.
        """
        self._check()
        avail = self.availability(age, sex, loc)
        mask = (avail * np.asarray(keep, dtype=np.float32)).astype(np.float32)

        feats = np.zeros(self.feature_dim, dtype=np.float32)
        if mask[0]:
            feats[0] = (self.parse_age(age) - self.age_mean) / self.age_std
        else:
            feats[0] = self.imputed_age_value
        if mask[1]:
            feats[1 + self.sex_categories.index(self.parse_category(sex))] = 1.0
        if mask[2]:
            off = 1 + len(self.sex_categories)
            feats[off + self.loc_categories.index(self.parse_category(loc))] = 1.0
        return np.concatenate([feats, mask]).astype(np.float32), mask

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> Dict[str, Any]:
        self._check()
        return {
            "age_valid_range": list(self.age_valid_range),
            "missing_tokens": sorted(self.missing_tokens),
            "age_col": self.age_col, "sex_col": self.sex_col, "loc_col": self.loc_col,
            "age_median": self.age_median, "age_mean": self.age_mean, "age_std": self.age_std,
            "sex_categories": list(self.sex_categories), "loc_categories": list(self.loc_categories),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "MetadataPreprocessor":
        obj = cls(state["age_valid_range"], state["missing_tokens"], state["age_col"], state["sex_col"], state["loc_col"])
        obj.age_median, obj.age_mean, obj.age_std = state["age_median"], state["age_mean"], state["age_std"]
        obj.sex_categories = list(state["sex_categories"])
        obj.loc_categories = list(state["loc_categories"])
        obj.fitted = True
        return obj

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.state_dict(), path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "MetadataPreprocessor":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Preprocessor not found: {path}. Train a model or extract artifacts_bundle.zip first.")
        return cls.from_state_dict(joblib.load(path))

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "MetadataPreprocessor":
        m = cfg["metadata"]
        return cls(m["age_valid_range"], m["missing_tokens"], m["age_col"], m["sex_col"], m["loc_col"])

    def describe(self) -> str:
        return (
            f"MetadataPreprocessor(in_dim={self.in_dim}, age median={self.age_median:.1f}, "
            f"mean={self.age_mean:.1f}, std={self.age_std:.1f}, sex={self.sex_categories}, "
            f"loc({len(self.loc_categories)})={self.loc_categories})"
        )


# ====================================================================== image transforms
def get_train_transforms(cfg: Dict[str, Any]):
    from torchvision import transforms as T

    im = cfg["image"]
    aug = im["augment"]
    size = int(im["size"])
    ops = [T.RandomResizedCrop(size, scale=tuple(aug["random_resized_crop_scale"]), ratio=(0.8, 1.25))]
    if aug.get("hflip", True):
        ops.append(T.RandomHorizontalFlip())
    if aug.get("vflip", True):
        ops.append(T.RandomVerticalFlip())
    if aug.get("rotation_degrees", 0):
        ops.append(T.RandomRotation(aug["rotation_degrees"]))
    if aug.get("color_jitter"):
        b, c, s, h = aug["color_jitter"]
        ops.append(T.ColorJitter(b, c, s, h))
    ops += [T.ToTensor(), T.Normalize(im["mean"], im["std"])]
    return T.Compose(ops)


def get_eval_transforms(cfg: Dict[str, Any]):
    from torchvision import transforms as T

    im = cfg["image"]
    size = int(im["size"])
    return T.Compose([
        T.Resize(int(round(size * 256 / 224))),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(im["mean"], im["std"]),
    ])


def denormalize(tensor, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """Convert a normalized CHW tensor back to an HWC uint8 image."""
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * np.asarray(std) + np.asarray(mean)
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)
