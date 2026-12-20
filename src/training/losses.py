"""Loss functions for class-imbalanced HAM10000: CE, class-weighted CE, Focal loss.

Class weights are computed on the TRAIN split only:

* ``balanced``       w_c = N / (K * n_c)            (scikit-learn's "balanced")
* ``sqrt_balanced``  w_c = sqrt(N / (K * n_c))      (softer; often better calibrated)

Weights are normalised so that their sample-weighted mean is 1 (keeps the loss scale comparable
with unweighted CE, so the same learning rate works for both).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LOSSES = ("ce", "weighted_ce", "focal")


def compute_class_weights(labels: Sequence[int], num_classes: int, scheme: str = "balanced") -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    if (counts == 0).any():
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(f"Classes {missing} have no training samples; cannot compute class weights.")
    n = counts.sum()
    w = n / (num_classes * counts)
    if scheme == "sqrt_balanced":
        w = np.sqrt(w)
    elif scheme != "balanced":
        raise ValueError(f"Unknown class_weight_scheme '{scheme}' (use balanced | sqrt_balanced)")
    w = w / ((w * counts).sum() / n)  # sample-weighted mean == 1
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi-class focal loss  FL = -alpha_c * (1 - p_t)^gamma * log(p_t)."""

    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.register_buffer("alpha", alpha if alpha is not None else None, persistent=False)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        ce = F.cross_entropy(logits, target, reduction="none", label_smoothing=self.label_smoothing)
        pt = torch.softmax(logits, dim=1).gather(1, target[:, None]).squeeze(1).clamp_min(1e-8)
        loss = (1.0 - pt) ** self.gamma * ce
        if self.alpha is not None:
            loss = loss * self.alpha.to(logits.device)[target]
        return loss.mean()


def build_loss(
    name: str,
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.0,
) -> nn.Module:
    name = name.lower()
    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if name == "weighted_ce":
        if class_weights is None:
            raise ValueError("weighted_ce requires class_weights")
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if name == "focal":
        return FocalLoss(gamma=focal_gamma, alpha=class_weights, label_smoothing=label_smoothing)
    raise ValueError(f"Unknown loss '{name}'. Choose from {LOSSES}")
