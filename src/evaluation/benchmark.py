"""Efficiency benchmark: parameter counts, checkpoint size, CPU / GPU latency (ms per image).

Optionally measures the base paper's 3-CNN ensemble (EfficientNet-B3 + DenseNet201 + ResNet101,
random weights - only compute matters) on the same hardware for a like-for-like comparison.

Usage:
    python -m src.evaluation.benchmark --checkpoint artifacts/checkpoints/best_adaptive.pt
    python -m src.evaluation.benchmark --checkpoint artifacts/checkpoints/best_adaptive.pt --compare_ensemble
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch
from torch import nn

from src.models.classifier import load_model_from_checkpoint
from src.utils import (
    add_common_args, cfg_path, count_parameters, format_table, get_logger, load_checkpoint, load_config, resolve_path, save_json,
)

LOG = get_logger("benchmark")


@torch.inference_mode()
def time_forward(fn: Callable[[], Any], device: torch.device, warmup: int = 10, runs: int = 100) -> Dict[str, float]:
    """Time a zero-arg forward callable; returns mean / median / p95 latency in milliseconds."""
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    t = torch.tensor(times)
    return {"mean_ms": float(t.mean()), "median_ms": float(t.median()), "p95_ms": float(t.quantile(0.95)), "runs": runs}


def benchmark_model(model: nn.Module, meta_in_dim: int, img_size: int, device: torch.device, warmup: int, runs: int) -> Dict[str, float]:
    model = model.to(device).eval()
    image = torch.randn(1, 3, img_size, img_size, device=device)
    meta = torch.zeros(1, max(meta_in_dim, 1), device=device)
    mask = torch.ones(1, 3, device=device)
    if meta_in_dim > 0:
        meta[:, -3:] = 1.0
    return time_forward(lambda: model(image, meta if meta_in_dim > 0 else None, mask), device, warmup, runs)


class _Ensemble(nn.Module):
    """Base-paper style 3-CNN weighted soft-voting ensemble (0.4 / 0.4 / 0.2)."""

    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        from torchvision import models

        self.m1 = models.efficientnet_b3(weights=None, num_classes=num_classes)
        self.m2 = models.densenet201(weights=None, num_classes=num_classes)
        self.m3 = models.resnet101(weights=None, num_classes=num_classes)

    def forward(self, x: torch.Tensor, *_: Any) -> torch.Tensor:
        return 0.4 * self.m1(x).softmax(1) + 0.4 * self.m2(x).softmax(1) + 0.2 * self.m3(x).softmax(1)


def benchmark_checkpoint(cfg: Dict[str, Any], checkpoint: str | Path, compare_ensemble: bool = False,
                         warmup: Optional[int] = None, runs: Optional[int] = None) -> Dict[str, Any]:
    b = cfg["benchmark"]
    warmup = warmup or int(b["warmup_runs"])
    runs = runs or int(b["timed_runs"])
    torch.set_num_threads(int(b.get("cpu_threads", 4)))
    checkpoint = Path(checkpoint)
    ckpt = load_checkpoint(checkpoint)
    model = load_model_from_checkpoint(ckpt, "cpu")
    kw = ckpt["model_kwargs"]
    meta_in_dim = int(kw["meta_in_dim"]) if kw["fusion_mode"] != "image_only" else 0
    img_size = int(ckpt["image_cfg"]["size"])
    params = count_parameters(model)
    result: Dict[str, Any] = {
        "run_name": ckpt.get("run_name", checkpoint.stem),
        "backbone": kw["backbone"],
        "fusion_mode": kw["fusion_mode"],
        "params_total": params["total"],
        "params_trainable": params["trainable"],
        "params_millions": round(params["total"] / 1e6, 3),
        "checkpoint_mb": round(checkpoint.stat().st_size / 1e6, 2),
        "fp32_weights_mb": round(params["total"] * 4 / 1e6, 2),
        "input_size": img_size,
        "cpu_threads": torch.get_num_threads(),
    }
    LOG.info("Timing CPU latency (%d warmup + %d runs, batch=1)...", warmup, runs)
    cpu = benchmark_model(model, meta_in_dim, img_size, torch.device("cpu"), warmup, runs)
    result.update({f"cpu_{k}": v for k, v in cpu.items() if k != "runs"})
    if torch.cuda.is_available():
        LOG.info("Timing GPU latency...")
        gpu = benchmark_model(model, meta_in_dim, img_size, torch.device("cuda"), warmup, runs)
        result.update({f"gpu_{k}": v for k, v in gpu.items() if k != "runs"})
        result["gpu_name"] = torch.cuda.get_device_name(0)
    else:
        result["gpu_mean_ms"] = None

    rows = [{"model": f"Proposed ({kw['backbone']} + {kw['fusion_mode']})", "params (M)": result["params_millions"],
             "size (MB)": result["checkpoint_mb"], "CPU ms/img": result["cpu_mean_ms"],
             "GPU ms/img": result.get("gpu_mean_ms") if result.get("gpu_mean_ms") is not None else float("nan")}]
    if compare_ensemble:
        LOG.info("Timing base-paper 3-CNN ensemble (EffNet-B3 + DenseNet201 + ResNet101)...")
        ens = _Ensemble(len(ckpt["class_names"])).eval()
        ens_params = count_parameters(ens)["total"]
        ens_cpu = benchmark_model(ens, 0, img_size, torch.device("cpu"), max(3, warmup // 2), max(10, runs // 4))
        ens_gpu = benchmark_model(ens, 0, img_size, torch.device("cuda"), warmup, runs) if torch.cuda.is_available() else None
        result["ensemble"] = {
            "params_total": ens_params, "params_millions": round(ens_params / 1e6, 3),
            "fp32_weights_mb": round(ens_params * 4 / 1e6, 2),
            "cpu_mean_ms": ens_cpu["mean_ms"], "gpu_mean_ms": ens_gpu["mean_ms"] if ens_gpu else None,
        }
        rows.append({"model": "Base paper ensemble (B3+D201+R101)", "params (M)": round(ens_params / 1e6, 3),
                     "size (MB)": round(ens_params * 4 / 1e6, 2), "CPU ms/img": ens_cpu["mean_ms"],
                     "GPU ms/img": ens_gpu["mean_ms"] if ens_gpu else float("nan")})
        result["speedup_cpu_x"] = round(ens_cpu["mean_ms"] / cpu["mean_ms"], 2)
        result["param_reduction_x"] = round(ens_params / params["total"], 2)
        del ens

    table = format_table(rows, floatfmt="{:.2f}")
    out_dir = cfg_path(cfg, "results_dir")
    save_json(result, out_dir / f"benchmark_{result['run_name']}.json")
    (out_dir / f"benchmark_{result['run_name']}.md").write_text(table + "\n", encoding="utf-8")
    LOG.info("Efficiency benchmark:\n%s", table)
    return result


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/best_adaptive.pt")
    parser.add_argument("--compare_ensemble", action="store_true")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--runs", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    benchmark_checkpoint(cfg, resolve_path(args.checkpoint), args.compare_ensemble, args.warmup, args.runs)


if __name__ == "__main__":
    main()
