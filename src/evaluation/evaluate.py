"""Held-out lesion-level TEST evaluation across metadata regimes (full / partial / image-only).

Usage:
    python -m src.evaluation.evaluate --checkpoint artifacts/checkpoints/best_adaptive.pt
    python -m src.evaluation.evaluate --checkpoint artifacts/checkpoints/best_adaptive.pt --regimes full none
    python -m src.evaluation.evaluate --checkpoint ... --split val

Outputs (under artifacts/results/<run_name>/):
    metrics_<split>.json, predictions_<split>_<regime>.csv, per_class_<split>.csv,
    pairwise_<split>.csv, robustness_<split>.csv/.md, and plots under artifacts/plots/<run_name>/.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data.dataset import EVAL_KEEP, EVAL_MODE_LABELS, HAM10000Dataset, make_loader, resolve_image_dir
from src.data.preprocessing import MetadataPreprocessor, get_eval_transforms
from src.data.split_dataset import load_splits
from src.models.classifier import SkinLesionClassifier, load_model_from_checkpoint
from src.utils import (
    add_common_args, cfg_path, ensure_dirs, format_table, get_device, get_logger, load_checkpoint, load_config, resolve_path, save_json,
)

LOG = get_logger("evaluate")


# ------------------------------------------------------------------------------ inference
@torch.no_grad()
def predict(model: SkinLesionClassifier, loader, device: torch.device, amp: bool = True) -> Dict[str, np.ndarray]:
    """Run inference; returns labels, probabilities, per-sample gate weights and dataset indices."""
    model.eval()
    ys, ps, iws, mws, idxs = [], [], [], [], []
    use_amp = amp and device.type == "cuda"
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        meta = batch["meta"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(image, meta, mask)
        ps.append(torch.softmax(out["logits"].float(), dim=1).cpu())
        ys.append(batch["label"])
        idxs.append(batch["index"])
        n = image.shape[0]
        iws.append(out["image_weight"].float().cpu() if out["image_weight"] is not None else torch.full((n,), float("nan")))
        mws.append(out["meta_weight"].float().cpu() if out["meta_weight"] is not None else torch.full((n,), float("nan")))
    return {
        "y_true": torch.cat(ys).numpy(),
        "probs": torch.cat(ps).numpy(),
        "image_weight": torch.cat(iws).numpy(),
        "meta_weight": torch.cat(mws).numpy(),
        "index": torch.cat(idxs).numpy(),
    }


def macro_ovr_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Macro one-vs-rest ROC-AUC over classes present in ``y_true`` (robust to absent classes)."""
    aucs = []
    for c in range(probs.shape[1]):
        pos = y_true == c
        if pos.any() and (~pos).any():
            aucs.append(roc_auc_score(pos.astype(int), probs[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    y_pred = probs.argmax(1)
    labels = list(range(probs.shape[1]))
    kw = dict(labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", **kw)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", **kw)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", **kw)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", **kw)),
        "macro_auc_ovr": macro_ovr_auc(y_true, probs),
    }


# ------------------------------------------------------------------------------ checkpoint eval
def build_eval_dataset(cfg: Dict[str, Any], ckpt: Dict[str, Any], df: pd.DataFrame, regime: str) -> HAM10000Dataset:
    pre = MetadataPreprocessor.from_state_dict(ckpt["preprocessor_state"])
    tfm = get_eval_transforms({"image": ckpt["image_cfg"]})
    return HAM10000Dataset(df, resolve_image_dir(cfg), pre, ckpt["class_names"], tfm, mode=regime)


def evaluate_checkpoint(
    cfg: Dict[str, Any],
    checkpoint_path: str | Path,
    split: str = "test",
    regimes: Optional[Sequence[str]] = None,
    make_plots: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Evaluate a checkpoint on a split under several metadata regimes and save every artefact."""
    from src.evaluation import analysis

    ensure_dirs(cfg)
    device = device or get_device()
    ckpt = load_checkpoint(checkpoint_path, map_location="cpu")
    model = load_model_from_checkpoint(ckpt, device)
    run_name = ckpt.get("run_name", Path(checkpoint_path).stem)
    class_names: List[str] = list(ckpt["class_names"])
    fusion = ckpt["model_kwargs"]["fusion_mode"]
    if regimes is None:
        regimes = ["full"] if fusion == "image_only" else list(cfg["masking"]["eval_modes"])
    for r in regimes:
        if r not in EVAL_KEEP:
            raise ValueError(f"Unknown regime '{r}'. Choose from {list(EVAL_KEEP)}")

    df = load_splits(cfg)[split]
    results_dir = cfg_path(cfg, "results_dir") / run_name
    plots_dir = cfg_path(cfg, "plots_dir") / run_name
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: Dict[str, Any] = {"run_name": run_name, "split": split, "fusion_mode": fusion, "regimes": {}}
    robustness_rows = []
    for regime in regimes:
        ds = build_eval_dataset(cfg, ckpt, df, regime)
        loader = make_loader(ds, cfg["evaluation"]["batch_size"], False, cfg["train"]["num_workers"], cfg["project"]["seed"])
        out = predict(model, loader, device, amp=cfg["train"]["amp"])
        metrics = compute_metrics(out["y_true"], out["probs"])
        metrics["mean_image_weight"] = float(np.nanmean(out["image_weight"])) if not np.all(np.isnan(out["image_weight"])) else None
        metrics["mean_meta_weight"] = float(np.nanmean(out["meta_weight"])) if not np.all(np.isnan(out["meta_weight"])) else None
        all_metrics["regimes"][regime] = metrics
        robustness_rows.append({"regime": EVAL_MODE_LABELS[regime], **{k: v for k, v in metrics.items() if v is not None}})

        pred_df = pd.DataFrame({
            "image_id": ds.df["image_id"].values[out["index"]],
            "lesion_id": ds.df["lesion_id"].values[out["index"]],
            "y_true": [class_names[i] for i in out["y_true"]],
            "y_pred": [class_names[i] for i in out["probs"].argmax(1)],
            "image_weight": out["image_weight"],
            "meta_weight": out["meta_weight"],
            **{f"p_{c}": out["probs"][:, i] for i, c in enumerate(class_names)},
        })
        pred_df.to_csv(results_dir / f"predictions_{split}_{regime}.csv", index=False)

        if regime == "full":
            per_class = analysis.per_class_report(out["y_true"], out["probs"], class_names)
            per_class.to_csv(results_dir / f"per_class_{split}.csv", index=False)
            pairwise = analysis.pairwise_error_table(out["y_true"], out["probs"].argmax(1), class_names, cfg["evaluation"]["pairwise_pairs"])
            pairwise.to_csv(results_dir / f"pairwise_{split}.csv", index=False)
            all_metrics["pairwise"] = pairwise.to_dict(orient="records")
            all_metrics["per_class"] = per_class.to_dict(orient="records")
            LOG.info("[%s | %s] per-class:\n%s", run_name, split, format_table(per_class.to_dict(orient="records")))
            LOG.info("[%s | %s] MEL-NV / BKL-NV pairwise audit:\n%s", run_name, split, format_table(pairwise.to_dict(orient="records")))
            if make_plots:
                display = [cfg["classes"]["display_names"].get(c, c) for c in class_names]
                analysis.plot_confusion_matrix(out["y_true"], out["probs"].argmax(1), class_names, plots_dir / f"confusion_{split}.png", title=f"{run_name} - {split} (full metadata)")
                analysis.plot_roc_curves(out["y_true"], out["probs"], class_names, plots_dir / f"roc_{split}.png", display_names=display, title=f"{run_name} - ROC ({split})")
        if make_plots and fusion == "adaptive_gated":
            analysis.plot_gate_distribution(out["image_weight"], plots_dir / f"gate_{split}_{regime}.png", title=f"Image-branch weight - {EVAL_MODE_LABELS[regime]}")

    rob_df = pd.DataFrame(robustness_rows)
    rob_df.to_csv(results_dir / f"robustness_{split}.csv", index=False)
    cols = ["regime", "accuracy", "balanced_accuracy", "macro_f1", "macro_auc_ovr"] + (["mean_image_weight", "mean_meta_weight"] if fusion == "adaptive_gated" else [])
    (results_dir / f"robustness_{split}.md").write_text(format_table(robustness_rows, cols) + "\n", encoding="utf-8")
    save_json(all_metrics, results_dir / f"metrics_{split}.json")
    LOG.info("[%s | %s] metadata-regime robustness:\n%s", run_name, split, format_table(robustness_rows, cols))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return all_metrics


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/best_adaptive.pt")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--regimes", nargs="*", default=None, help=f"Subset of {list(EVAL_KEEP)}")
    parser.add_argument("--no_plots", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    evaluate_checkpoint(cfg, resolve_path(args.checkpoint), args.split, args.regimes, not args.no_plots, get_device(args.device))


if __name__ == "__main__":
    main()
