"""Train one model configuration (AMP, cosine LR with warmup, early stopping on val macro-F1).

Usage:
    # proposed model, class-weighted CE
    python -m src.training.train --fusion adaptive_gated --loss weighted_ce --run_name best_adaptive
    # baselines
    python -m src.training.train --fusion image_only --loss ce
    python -m src.training.train --fusion concat --loss weighted_ce
    # backbone swap / quick run / Colab-disconnect recovery
    python -m src.training.train --backbone mobilenet_v3_large --epochs 5
    python -m src.training.train --fusion adaptive_gated --loss weighted_ce --run_name best_adaptive --resume

Checkpoints (artifacts/checkpoints/):
    <run_name>.pt       best model by val macro-F1 (full metadata) - lean, used for eval / app
    <run_name>_last.pt  full training state saved every epoch (for --resume)
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch

from src.data.dataset import HAM10000Dataset, make_loader, resolve_image_dir
from src.data.preprocessing import MetadataPreprocessor, get_eval_transforms, get_train_transforms
from src.data.split_dataset import load_splits, run_split
from src.evaluation.evaluate import compute_metrics, predict
from src.models.classifier import FUSION_MODES, build_model, model_kwargs_from_config
from src.training.losses import LOSSES, build_loss, compute_class_weights
from src.utils import (
    add_common_args, cfg_path, count_parameters, ensure_dirs, get_device, get_logger, load_checkpoint, load_config,
    save_checkpoint, save_json, set_seed, to_python,
)

LOG = get_logger("train")


def default_run_name(fusion: str, loss: str, backbone: str, use_masking: bool = True) -> str:
    name = f"{fusion}_{loss}"
    if backbone != "efficientnet_b0":
        name += f"_{backbone}"
    if fusion != "image_only" and not use_masking:
        name += "_nomask"
    return name


def cosine_with_warmup(total_steps: int, warmup_steps: int):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return fn


def prepare_data(cfg: Dict[str, Any]):
    """Load (or create) lesion-level splits and fit the metadata preprocessor on TRAIN only."""
    try:
        splits = load_splits(cfg)
    except FileNotFoundError:
        LOG.info("Splits not found - creating lesion-level splits now.")
        splits = run_split(cfg)
    pre = MetadataPreprocessor.from_config(cfg).fit(splits["train"])
    pre.save(cfg_path(cfg, "preprocessor_path"))
    LOG.info(pre.describe())
    return splits, pre


def train_model(
    cfg: Dict[str, Any],
    fusion_mode: Optional[str] = None,
    loss_name: Optional[str] = None,
    run_name: Optional[str] = None,
    backbone: Optional[str] = None,
    use_masking: Optional[bool] = None,
    resume: bool = False,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Train a single configuration and return a summary dict (paths + best validation metrics)."""
    t_cfg = cfg["train"]
    fusion_mode = fusion_mode or cfg["model"]["fusion_mode"]
    loss_name = loss_name or t_cfg["loss"]
    backbone = backbone or cfg["model"]["backbone"]
    use_masking = t_cfg.get("use_masking", True) if use_masking is None else use_masking
    if fusion_mode not in FUSION_MODES:
        raise ValueError(f"fusion must be one of {FUSION_MODES}")
    if loss_name not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}")
    run_name = run_name or default_run_name(fusion_mode, loss_name, backbone, use_masking)

    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    ensure_dirs(cfg)
    device = device or get_device()
    ckpt_dir = cfg_path(cfg, "checkpoints_dir")
    results_dir = cfg_path(cfg, "results_dir") / run_name
    results_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("train", results_dir / "train.log")
    log.info("=" * 78)
    log.info("RUN %s | fusion=%s loss=%s backbone=%s masking=%s device=%s", run_name, fusion_mode, loss_name, backbone,
             use_masking and fusion_mode != "image_only", device)

    splits, pre = prepare_data(cfg)
    class_names = list(cfg["classes"]["names"])
    image_dir = resolve_image_dir(cfg)
    log.info("Images from: %s", image_dir)
    m = cfg["masking"]
    train_ds = HAM10000Dataset(
        splits["train"], image_dir, pre, class_names, get_train_transforms(cfg), mode="train",
        masking_probs=(m["p_complete"], m["p_partial"], m["p_none"]),
        use_masking=use_masking and fusion_mode != "image_only",
    )
    val_ds = HAM10000Dataset(splits["val"], image_dir, pre, class_names, get_eval_transforms(cfg), mode="full")
    bs, nw = int(t_cfg["batch_size"]), int(t_cfg["num_workers"])
    train_loader = make_loader(train_ds, bs, True, nw, seed, drop_last=len(train_ds) > bs)
    val_loader = make_loader(val_ds, int(cfg["evaluation"]["batch_size"]), False, nw, seed)

    model_kwargs = model_kwargs_from_config(cfg, pre.in_dim, fusion_mode, backbone)
    model = build_model(model_kwargs).to(device)
    params = count_parameters(model)
    log.info("Model params: total=%s trainable=%s", f"{params['total']:,}", f"{params['trainable']:,}")

    class_weights = compute_class_weights(train_ds.labels, len(class_names), t_cfg["class_weight_scheme"])
    log.info("Class weights (%s): %s", t_cfg["class_weight_scheme"],
             {c: round(float(w), 3) for c, w in zip(class_names, class_weights)})
    criterion = build_loss(loss_name, class_weights.to(device) if loss_name != "ce" else None,
                           t_cfg["focal_gamma"], t_cfg["label_smoothing"]).to(device)

    epochs = int(t_cfg["epochs"])
    freeze_epochs = int(t_cfg.get("freeze_backbone_epochs", 0))
    optimizer = torch.optim.AdamW(model.param_groups(t_cfg["lr_backbone"], t_cfg["lr_head"], t_cfg["weight_decay"]))
    steps_per_epoch = max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, cosine_with_warmup(epochs * steps_per_epoch, int(t_cfg["warmup_epochs"]) * steps_per_epoch)
    )
    use_amp = bool(t_cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_path = ckpt_dir / f"{run_name}.pt"
    last_path = ckpt_dir / f"{run_name}_last.pt"
    start_epoch, best_score, best_epoch, patience_left = 1, -1.0, 0, int(t_cfg["early_stopping_patience"])
    history: list = []
    if resume and last_path.exists():
        state = load_checkpoint(last_path, map_location=device)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        scaler.load_state_dict(state["scaler_state"])
        start_epoch = int(state["epoch"]) + 1
        best_score, best_epoch = float(state["best_score"]), int(state["best_epoch"])
        patience_left, history = int(state["patience_left"]), list(state["history"])
        log.info("Resumed from %s at epoch %d (best %.4f @ %d)", last_path.name, start_epoch, best_score, best_epoch)
    elif resume:
        log.info("--resume given but %s not found; starting fresh.", last_path.name)

    base_ckpt = {
        "run_name": run_name,
        "model_kwargs": to_python(model_kwargs),
        "class_names": class_names,
        "display_names": dict(cfg["classes"]["display_names"]),
        "preprocessor_state": to_python(pre.state_dict()),
        "image_cfg": to_python({k: cfg["image"][k] for k in ("size", "mean", "std")}),
        "loss": loss_name,
        "use_masking": bool(use_masking and fusion_mode != "image_only"),
        "config": to_python(cfg),
    }

    monitor = t_cfg.get("monitor", "val_macro_f1")
    for epoch in range(start_epoch, epochs + 1):
        if patience_left <= 0:
            break
        model.backbone.set_trainable(epoch > freeze_epochs)
        model.train()
        t0 = time.time()
        running, seen = 0.0, 0
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            meta = batch["meta"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(image, meta, mask)
                loss = criterion(out["logits"].float(), label)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {loss.item()}")
            scaler.scale(loss).backward()
            if t_cfg.get("grad_clip_norm"):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * image.shape[0]
            seen += image.shape[0]
        train_loss = running / max(seen, 1)

        val = predict(model, val_loader, device, amp=use_amp)
        val_metrics = compute_metrics(val["y_true"], val["probs"])
        p_true = val["probs"][np.arange(len(val["y_true"])), val["y_true"]]
        val_loss = float(-np.log(np.clip(p_true, 1e-8, 1.0)).mean())
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
               **{f"val_{k}": v for k, v in val_metrics.items()},
               "lr_head": optimizer.param_groups[1]["lr"], "seconds": time.time() - t0}
        if fusion_mode == "adaptive_gated":
            row["val_mean_image_weight"] = float(np.mean(val["image_weight"]))
        history.append(row)

        score = float(row[monitor])
        improved = score > best_score + 1e-5
        if improved:
            best_score, best_epoch, patience_left = score, epoch, int(t_cfg["early_stopping_patience"])
            save_checkpoint({**base_ckpt, "model_state": model.state_dict(), "epoch": epoch, "best_score": best_score,
                             "val_metrics": to_python(val_metrics), "history": to_python(history)}, best_path)
        else:
            patience_left -= 1
        log.info(
            "ep %02d/%d | loss %.4f | val loss %.4f acc %.4f bal-acc %.4f macro-F1 %.4f AUC %.4f%s | %.0fs %s",
            epoch, epochs, train_loss, val_loss, val_metrics["accuracy"], val_metrics["balanced_accuracy"],
            val_metrics["macro_f1"], val_metrics["macro_auc_ovr"],
            f" | g_img {row['val_mean_image_weight']:.3f}" if "val_mean_image_weight" in row else "",
            row["seconds"], "* best" if improved else f"(patience {patience_left})",
        )
        save_checkpoint({
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
            "epoch": epoch, "best_score": best_score, "best_epoch": best_epoch,
            "patience_left": patience_left, "history": to_python(history),
        }, last_path)

    if patience_left <= 0:
        log.info("Early stopping: no %s improvement for %d epochs.", monitor, t_cfg["early_stopping_patience"])
    pd.DataFrame(history).to_csv(results_dir / "history.csv", index=False)
    try:
        from src.evaluation.analysis import plot_training_curves

        plot_training_curves(history, cfg_path(cfg, "plots_dir") / run_name / "training_curves.png", title=run_name)
    except Exception as exc:  # plotting must never kill a finished training run
        log.warning("Could not plot training curves: %s", exc)

    summary = {
        "run_name": run_name, "fusion_mode": fusion_mode, "loss": loss_name, "backbone": backbone,
        "use_masking": bool(use_masking and fusion_mode != "image_only"),
        "best_epoch": best_epoch, f"best_{monitor}": best_score, "epochs_run": len(history),
        "checkpoint": str(best_path), "params_total": params["total"], "params_trainable": params["trainable"],
    }
    save_json(summary, results_dir / "train_summary.json")
    log.info("Finished %s: best %s=%.4f at epoch %d -> %s", run_name, monitor, best_score, best_epoch, best_path)
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--fusion", choices=FUSION_MODES, default=None, help="Fusion mode (default: config)")
    parser.add_argument("--loss", choices=LOSSES, default=None, help="Loss (default: config)")
    parser.add_argument("--backbone", default=None, help="efficientnet_b0 | mobilenet_v3_large | resnet50")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--no_masking", action="store_true", help="Disable stochastic metadata masking")
    parser.add_argument("--resume", action="store_true", help="Resume from <run_name>_last.pt")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    train_model(cfg, args.fusion, args.loss, args.run_name, args.backbone,
                False if args.no_masking else None, args.resume, get_device(args.device))


if __name__ == "__main__":
    main()
