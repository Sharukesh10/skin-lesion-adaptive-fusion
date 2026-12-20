"""Stratified **lesion-level** train/val/test split (70/15/15, seed 42) with zero-leakage assertions.

HAM10000 contains several images of the same physical lesion (same ``lesion_id``). Splitting at
image level would put near-duplicate photos of one lesion in both train and test and inflate
results. Here every ``lesion_id`` is assigned to exactly one split, stratified by diagnosis.

Usage:
    python -m src.data.split_dataset
    python -m src.data.split_dataset --set project.seed=7
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import add_common_args, cfg_path, ensure_dirs, format_table, get_logger, load_config, save_json

LOG = get_logger("split")


def lesion_table(df: pd.DataFrame, group_col: str = "lesion_id", label_col: str = "dx") -> pd.DataFrame:
    """One row per lesion with its (unique) label. Raises if a lesion carries conflicting labels."""
    labels_per_lesion = df.groupby(group_col)[label_col].nunique()
    conflicting = labels_per_lesion[labels_per_lesion > 1]
    if len(conflicting):
        raise ValueError(f"{len(conflicting)} lesions have more than one diagnosis, e.g. {list(conflicting.index[:5])}")
    return df.groupby(group_col, as_index=False)[label_col].first()


def _stratify_or_none(labels: pd.Series):
    """Stratify only when every class has >=2 members (sklearn requirement); tiny classes otherwise."""
    return labels if labels.value_counts().min() >= 2 else None


def split_lesions(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    group_col: str = "lesion_id",
    label_col: str = "dx",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return image-level dataframes for train/val/test with lesion-level, label-stratified assignment."""
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1.0")
    lesions = lesion_table(df, group_col, label_col)
    train_l, rest_l = train_test_split(
        lesions, test_size=val_frac + test_frac, random_state=seed,
        stratify=_stratify_or_none(lesions[label_col]),
    )
    rel_test = test_frac / (val_frac + test_frac)
    val_l, test_l = train_test_split(
        rest_l, test_size=rel_test, random_state=seed,
        stratify=_stratify_or_none(rest_l[label_col]),
    )
    ids = {name: set(part[group_col]) for name, part in (("train", train_l), ("val", val_l), ("test", test_l))}
    out = []
    for name in ("train", "val", "test"):
        part = df[df[group_col].isin(ids[name])].copy()
        part["split"] = name
        out.append(part.reset_index(drop=True))
    assert_no_leakage(*out, group_col=group_col)
    return out[0], out[1], out[2]


def assert_no_leakage(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, group_col: str = "lesion_id") -> None:
    """Programmatic zero-overlap checks on both lesion ids and image ids."""
    for col in (group_col, "image_id"):
        a, b, c = set(train[col]), set(val[col]), set(test[col])
        assert not (a & b), f"LEAKAGE: {len(a & b)} {col}s shared by train and val"
        assert not (a & c), f"LEAKAGE: {len(a & c)} {col}s shared by train and test"
        assert not (b & c), f"LEAKAGE: {len(b & c)} {col}s shared by val and test"


def split_statistics(parts: Dict[str, pd.DataFrame], classes, label_col: str = "dx", group_col: str = "lesion_id") -> Dict:
    stats: Dict = {}
    for name, part in parts.items():
        counts = part[label_col].value_counts()
        stats[name] = {
            "num_images": int(len(part)),
            "num_lesions": int(part[group_col].nunique()),
            "class_counts": {c: int(counts.get(c, 0)) for c in classes},
            "class_fraction": {c: round(float(counts.get(c, 0)) / max(len(part), 1), 4) for c in classes},
        }
    return stats


def run_split(cfg: Dict) -> Dict[str, pd.DataFrame]:
    ensure_dirs(cfg)
    meta_csv = cfg_path(cfg, "metadata_csv")
    if not meta_csv.exists():
        raise FileNotFoundError(f"{meta_csv} not found. Run `python -m src.data.download_ham10000` first.")
    df = pd.read_csv(meta_csv)
    s = cfg["data"]["split"]
    for col in (s["group_col"], s["label_col"], "image_id"):
        if col not in df.columns:
            raise KeyError(f"Column '{col}' missing from {meta_csv}. Found: {list(df.columns)}")
    unknown_labels = set(df[s["label_col"]]) - set(cfg["classes"]["names"])
    if unknown_labels:
        raise ValueError(f"Unexpected labels in metadata: {unknown_labels}")

    train, val, test = split_lesions(
        df, s["train"], s["val"], s["test"], cfg["project"]["seed"], s["group_col"], s["label_col"]
    )
    out_dir = cfg_path(cfg, "splits_dir")
    parts = {"train": train, "val": val, "test": test}
    for name, part in parts.items():
        part.to_csv(out_dir / f"{name}.csv", index=False)

    stats = split_statistics(parts, cfg["classes"]["names"], s["label_col"], s["group_col"])
    stats["leakage_check"] = "PASSED: zero lesion_id / image_id overlap between splits"
    stats["seed"] = cfg["project"]["seed"]
    save_json(stats, out_dir / "split_stats.json")

    rows = []
    for c in cfg["classes"]["names"]:
        rows.append({"class": c, **{n: stats[n]["class_counts"][c] for n in parts}})
    rows.append({"class": "TOTAL images", **{n: stats[n]["num_images"] for n in parts}})
    rows.append({"class": "TOTAL lesions", **{n: stats[n]["num_lesions"] for n in parts}})
    LOG.info("Split summary (seed=%d):\n%s", cfg["project"]["seed"], format_table(rows))
    LOG.info("Leakage check PASSED. Splits written to %s", out_dir)
    return parts


def load_splits(cfg: Dict) -> Dict[str, pd.DataFrame]:
    out_dir = cfg_path(cfg, "splits_dir")
    parts = {}
    for name in ("train", "val", "test"):
        p = out_dir / f"{name}.csv"
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run `python -m src.data.split_dataset` first.")
        parts[name] = pd.read_csv(p)
    assert_no_leakage(parts["train"], parts["val"], parts["test"], cfg["data"]["split"]["group_col"])
    return parts


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args()
    run_split(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
