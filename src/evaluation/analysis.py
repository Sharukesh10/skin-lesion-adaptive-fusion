"""Analysis utilities: per-class metrics, MEL–NV / BKL–NV pairwise error audit, and plots.

All plots use the non-interactive Agg backend so they work on Colab, headless servers and Windows.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve  # noqa: E402

PALETTE = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#c1121f", "#f2cc8f", "#7b2cbf"]


def per_class_report(y_true: np.ndarray, probs: np.ndarray, class_names: Sequence[str]) -> pd.DataFrame:
    y_pred = probs.argmax(1)
    labels = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    rows = []
    for i, c in enumerate(class_names):
        pos = (y_true == i).astype(int)
        auc = roc_auc_score(pos, probs[:, i]) if 0 < pos.sum() < len(pos) else float("nan")
        rows.append({"class": c, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "auc": float(auc), "support": int(s[i])})
    return pd.DataFrame(rows)


def pairwise_error_table(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str], pairs: Sequence[Sequence[str]]) -> pd.DataFrame:
    """Dedicated confusion audit for clinically confusable pairs (e.g. MEL vs NV, BKL vs NV).

    For pair (A, B), restricted to samples whose true label is A or B:
        A->A, A->B, A->other, B->B, B->A, B->other, recall/precision of A and B,
        A->B confusion rate, B->A confusion rate, and pairwise error rate (A<->B swaps / n).
    """
    idx = {c: i for i, c in enumerate(class_names)}
    rows = []
    for a_name, b_name in pairs:
        if a_name not in idx or b_name not in idx:
            raise ValueError(f"Pair ({a_name}, {b_name}) not in class names {list(class_names)}")
        a, b = idx[a_name], idx[b_name]
        ta, tb = y_true == a, y_true == b
        n_a, n_b = int(ta.sum()), int(tb.sum())
        aa, ab = int((ta & (y_pred == a)).sum()), int((ta & (y_pred == b)).sum())
        bb, ba = int((tb & (y_pred == b)).sum()), int((tb & (y_pred == a)).sum())
        pred_a, pred_b = int((y_pred == a).sum()), int((y_pred == b).sum())
        rows.append({
            "pair": f"{a_name.upper()} vs {b_name.upper()}",
            f"n_true_A": n_a, "n_true_B": n_b,
            "A->A": aa, "A->B": ab, "A->other": n_a - aa - ab,
            "B->B": bb, "B->A": ba, "B->other": n_b - bb - ba,
            "recall_A": aa / n_a if n_a else float("nan"),
            "recall_B": bb / n_b if n_b else float("nan"),
            "precision_A": aa / pred_a if pred_a else float("nan"),
            "precision_B": bb / pred_b if pred_b else float("nan"),
            "A_to_B_rate": ab / n_a if n_a else float("nan"),
            "B_to_A_rate": ba / n_b if n_b else float("nan"),
            "pairwise_error_rate": (ab + ba) / (n_a + n_b) if (n_a + n_b) else float("nan"),
        })
    return pd.DataFrame(rows)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str], path: Path, title: str = "Confusion matrix") -> Path:
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, data, sub, fmt in ((axes[0], cm, "counts", "d"), (axes[1], cm_norm, "row-normalised (recall)", ".2f")):
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(labels, [c.upper() for c in class_names], rotation=45, ha="right")
        ax.set_yticks(labels, [c.upper() for c in class_names])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(sub)
        thresh = data.max() / 2 if data.max() > 0 else 0.5
        for i in labels:
            for j in labels:
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center", fontsize=9,
                        color="white" if data[i, j] > thresh else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc_curves(y_true: np.ndarray, probs: np.ndarray, class_names: Sequence[str], path: Path,
                    display_names: Optional[Sequence[str]] = None, title: str = "ROC curves (one-vs-rest)") -> Path:
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, c in enumerate(class_names):
        pos = (y_true == i).astype(int)
        if 0 < pos.sum() < len(pos):
            fpr, tpr, _ = roc_curve(pos, probs[:, i])
            auc = roc_auc_score(pos, probs[:, i])
            label = f"{c.upper()} - {display_names[i]}" if display_names else c.upper()
            ax.plot(fpr, tpr, color=PALETTE[i % len(PALETTE)], lw=2, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_gate_distribution(image_weight: np.ndarray, path: Path, title: str = "Image-branch weight") -> Path:
    w = image_weight[~np.isnan(image_weight)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(w, bins=40, range=(0, 1), color="#2a6f97", alpha=0.85)
    if len(w):
        ax.axvline(float(w.mean()), color="#c1121f", lw=2, label=f"mean = {w.mean():.3f}")
        ax.legend()
    ax.set_xlabel("Mean gate value g (1 = image only, 0 = metadata only)")
    ax.set_ylabel("Images")
    ax.set_title(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_training_curves(history: List[Dict], path: Path, title: str = "Training curves") -> Path:
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(df["epoch"], df["train_loss"], label="train loss", lw=2)
    if "val_loss" in df:
        axes[0].plot(df["epoch"], df["val_loss"], label="val loss", lw=2)
    axes[0].set_xlabel("epoch")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    for col, lab in (("val_macro_f1", "val macro-F1"), ("val_balanced_accuracy", "val balanced acc"), ("val_accuracy", "val accuracy")):
        if col in df:
            axes[1].plot(df["epoch"], df[col], label=lab, lw=2)
    axes[1].set_xlabel("epoch")
    axes[1].set_title("Validation metrics (full metadata)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_class_distribution(split_stats: Dict, class_names: Sequence[str], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.27
    x = np.arange(len(class_names))
    for k, split in enumerate(("train", "val", "test")):
        counts = [split_stats[split]["class_counts"][c] for c in class_names]
        ax.bar(x + (k - 1) * width, counts, width, label=split, color=PALETTE[k])
    ax.set_xticks(x, [c.upper() for c in class_names])
    ax.set_yscale("log")
    ax.set_ylabel("images (log scale)")
    ax.set_title("HAM10000 lesion-level split - class distribution")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
