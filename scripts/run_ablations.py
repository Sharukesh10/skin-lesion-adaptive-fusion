"""Run the full ablation suite and write comparison tables.

    image_only      x {ce, weighted_ce}
    concat          x {ce, weighted_ce}
    adaptive_gated  x {ce, weighted_ce}       (+ optional focal, + optional no-masking control)

Each run is trained on the lesion-level TRAIN split, selected on VAL macro-F1 and evaluated once on
the independent TEST split. Fusion models are additionally evaluated under every metadata regime.

The script is restartable: a run whose ``train_summary.json`` exists is not retrained, and a run
interrupted mid-training resumes from ``<run>_last.pt`` (handy after a Colab disconnect).

Usage:
    python scripts/run_ablations.py
    python scripts/run_ablations.py --epochs 15 --compare_ensemble
    python scripts/run_ablations.py --only adaptive_gated_weighted_ce image_only_ce
    python scripts/run_ablations.py --retrain          # ignore finished runs and train again
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.data.dataset import EVAL_MODE_LABELS  # noqa: E402
from src.evaluation.analysis import plot_class_distribution  # noqa: E402
from src.evaluation.benchmark import benchmark_checkpoint  # noqa: E402
from src.evaluation.evaluate import evaluate_checkpoint  # noqa: E402
from src.training.train import default_run_name, train_model  # noqa: E402
from src.utils import (  # noqa: E402
    add_common_args, cfg_path, ensure_dirs, format_table, get_device, get_logger, load_config, load_json, save_json,
)

LOG = get_logger("ablations")


def build_run_plan(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    a = cfg["ablation"]
    backbone = cfg["model"]["backbone"]
    losses = list(a["losses"]) + (["focal"] if a.get("include_focal") else [])
    plan = []
    for fusion in a["fusion_modes"]:
        for loss in losses:
            plan.append({"fusion": fusion, "loss": loss, "use_masking": True,
                         "run_name": default_run_name(fusion, loss, backbone, True)})
    if a.get("include_adaptive_no_masking"):
        plan.append({"fusion": "adaptive_gated", "loss": "weighted_ce", "use_masking": False,
                     "run_name": default_run_name("adaptive_gated", "weighted_ce", backbone, False)})
    return plan


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--only", nargs="*", default=None, help="Run names to include (default: all)")
    parser.add_argument("--retrain", action="store_true", help="Retrain even if a finished run exists")
    parser.add_argument("--compare_ensemble", action="store_true", help="Also benchmark the base-paper 3-CNN ensemble")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    ensure_dirs(cfg)
    device = get_device(args.device)
    results_dir = cfg_path(cfg, "results_dir")
    ckpt_dir = cfg_path(cfg, "checkpoints_dir")

    plan = build_run_plan(cfg)
    if args.only:
        plan = [p for p in plan if p["run_name"] in set(args.only)]
        if not plan:
            raise SystemExit(f"--only matched no runs. Available: {[p['run_name'] for p in build_run_plan(cfg)]}")
    LOG.info("Ablation plan (%d runs): %s", len(plan), [p["run_name"] for p in plan])

    summary_rows, robustness_rows, pairwise_rows = [], [], []
    for spec in plan:
        run = spec["run_name"]
        summary_path = results_dir / run / "train_summary.json"
        if summary_path.exists() and (ckpt_dir / f"{run}.pt").exists() and not args.retrain:
            LOG.info("Skipping training for %s (finished run found).", run)
            train_summary = load_json(summary_path)
        else:
            train_summary = train_model(cfg, spec["fusion"], spec["loss"], run, None, spec["use_masking"],
                                        resume=not args.retrain, device=device)
        metrics = evaluate_checkpoint(cfg, ckpt_dir / f"{run}.pt", "test", None, True, device)
        full = metrics["regimes"]["full"]
        pw = {r["pair"]: r for r in metrics.get("pairwise", [])}
        per_class = {r["class"]: r for r in metrics.get("per_class", [])}
        summary_rows.append({
            "run": run, "fusion": spec["fusion"], "loss": spec["loss"],
            "masking": "yes" if train_summary.get("use_masking") else "no",
            "val_macro_f1": train_summary.get("best_val_macro_f1", float("nan")),
            "accuracy": full["accuracy"], "balanced_accuracy": full["balanced_accuracy"],
            "macro_precision": full["macro_precision"], "macro_recall": full["macro_recall"],
            "macro_f1": full["macro_f1"], "weighted_f1": full["weighted_f1"], "macro_auc_ovr": full["macro_auc_ovr"],
            "mel_recall": per_class.get("mel", {}).get("recall", float("nan")),
            "mel_nv_error": pw.get("MEL vs NV", {}).get("pairwise_error_rate", float("nan")),
            "bkl_nv_error": pw.get("BKL vs NV", {}).get("pairwise_error_rate", float("nan")),
        })
        for pair_row in metrics.get("pairwise", []):
            pairwise_rows.append({"run": run, **pair_row})
        if spec["fusion"] != "image_only":
            row = {"run": run}
            for regime, m in metrics["regimes"].items():
                row[f"{regime}_macro_f1"] = m["macro_f1"]
                row[f"{regime}_bal_acc"] = m["balanced_accuracy"]
                if m.get("mean_image_weight") is not None:
                    row[f"{regime}_img_w"] = m["mean_image_weight"]
            robustness_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(results_dir / "ablation_summary.csv", index=False)
    pd.DataFrame(pairwise_rows).to_csv(results_dir / "pairwise_summary.csv", index=False)
    rob = pd.DataFrame(robustness_rows)
    rob.to_csv(results_dir / "robustness_summary.csv", index=False)

    # Best proposed model (by VALIDATION macro-F1 - never by test) -> best_adaptive.pt for the app.
    md_parts = ["# Ablation summary (held-out lesion-level TEST set, full metadata)\n",
                format_table(summary_rows, ["run", "fusion", "loss", "masking", "val_macro_f1", "accuracy", "balanced_accuracy",
                                            "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "macro_auc_ovr",
                                            "mel_recall", "mel_nv_error", "bkl_nv_error"])]
    adaptive = summary[(summary["fusion"] == "adaptive_gated") & (summary["masking"] == "yes")]
    if len(adaptive):
        best_run = adaptive.sort_values("val_macro_f1", ascending=False).iloc[0]["run"]
        best_ckpt = ckpt_dir / "best_adaptive.pt"
        if best_run != "best_adaptive":
            shutil.copy2(ckpt_dir / f"{best_run}.pt", best_ckpt)
        LOG.info("Best adaptive run by val macro-F1: %s -> %s", best_run, best_ckpt)
        md_parts.append(f"\n**Selected proposed model (by validation macro-F1):** `{best_run}` -> `best_adaptive.pt`\n")

        img_only = summary[summary["fusion"] == "image_only"]
        rows_md = []
        best_rob = next((r for r in robustness_rows if r["run"] == best_run), None)
        if best_rob:
            for regime in cfg["masking"]["eval_modes"]:
                if f"{regime}_macro_f1" in best_rob:
                    rows_md.append({"regime": EVAL_MODE_LABELS[regime], "macro_f1": best_rob[f"{regime}_macro_f1"],
                                    "balanced_accuracy": best_rob[f"{regime}_bal_acc"],
                                    "mean_image_weight": best_rob.get(f"{regime}_img_w", float("nan"))})
            if len(img_only):
                ref = img_only.sort_values("val_macro_f1", ascending=False).iloc[0]
                rows_md.append({"regime": f"Reference: image-only baseline ({ref['run']})", "macro_f1": ref["macro_f1"],
                                "balanced_accuracy": ref["balanced_accuracy"], "mean_image_weight": 1.0})
            md_parts += ["\n## Robustness of the proposed model across metadata regimes (TEST)\n", format_table(rows_md)]

        bench = benchmark_checkpoint(cfg, best_ckpt, args.compare_ensemble)
        bench_rows = [{"model": f"Proposed ({bench['backbone']} + adaptive gate)", "params (M)": bench["params_millions"],
                       "checkpoint (MB)": bench["checkpoint_mb"], "CPU ms/img": bench["cpu_mean_ms"],
                       "GPU ms/img": bench.get("gpu_mean_ms") if bench.get("gpu_mean_ms") is not None else float("nan")}]
        if "ensemble" in bench:
            e = bench["ensemble"]
            bench_rows.append({"model": "Base-paper 3-CNN ensemble", "params (M)": e["params_millions"],
                               "checkpoint (MB)": e["fp32_weights_mb"], "CPU ms/img": e["cpu_mean_ms"],
                               "GPU ms/img": e["gpu_mean_ms"] if e["gpu_mean_ms"] is not None else float("nan")})
        md_parts += ["\n## Efficiency benchmark (batch = 1)\n", format_table(bench_rows, floatfmt="{:.2f}")]

    if pairwise_rows:
        md_parts += ["\n## MEL-NV and BKL-NV pairwise error audit (TEST, full metadata)\n",
                     format_table(pairwise_rows, ["run", "pair", "n_true_A", "n_true_B", "A->B", "B->A", "recall_A", "recall_B",
                                                  "precision_A", "pairwise_error_rate"])]
    (results_dir / "ablation_summary.md").write_text("\n".join(md_parts) + "\n", encoding="utf-8")

    stats_path = cfg_path(cfg, "splits_dir") / "split_stats.json"
    if stats_path.exists():
        plot_class_distribution(load_json(stats_path), cfg["classes"]["names"], cfg_path(cfg, "plots_dir") / "class_distribution.png")
    save_json({"runs": [p["run_name"] for p in plan]}, results_dir / "ablation_runs.json")
    LOG.info("\n%s", "\n".join(md_parts))
    LOG.info("Saved: %s and %s", results_dir / "ablation_summary.csv", results_dir / "ablation_summary.md")


if __name__ == "__main__":
    main()
