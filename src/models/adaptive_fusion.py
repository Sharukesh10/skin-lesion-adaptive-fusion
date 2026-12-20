"""Fusion modules: learnable adaptive gate (proposed), static concatenation and image-only baselines.

Every fusion module maps ``(h_img, h_meta, mask) -> (h_fused, image_weight, meta_weight, gate)`` where
``image_weight`` / ``meta_weight`` are per-sample scalars in [0, 1] (``None`` where not defined).

Adaptive gate (spec 3.3)::

    g = sigmoid( W2 . GELU( W1 . [h_img, h_meta, m_age, m_sex, m_loc] ) )        g in (0,1)^256
    h_fused = g * h_img + (1 - g) * h_meta

The gate sees the feature vectors **and** the availability bits, so it can learn per-sample how
much to trust the clinical metadata. With ``availability_prior=True`` the metadata share is
additionally scaled by the fraction of fields that are actually available::

    a = mean(m)                      # 0, 1/3, 2/3 or 1
    g_eff = 1 - a * (1 - g)

which makes the image-only case (m = [0,0,0]) *exactly* ``h_fused = h_img``: the model falls back
smoothly to the image pathway and cannot be corrupted by an uninformative metadata embedding.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

FusionOut = Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]


class AdaptiveGatedFusion(nn.Module):
    """Learnable, availability-conditioned, per-dimension gate between image and metadata features."""

    def __init__(self, dim: int = 256, hidden_dim: int = 128, num_mask_bits: int = 3, availability_prior: bool = True) -> None:
        super().__init__()
        self.availability_prior = availability_prior
        self.gate_net = nn.Sequential(
            nn.Linear(dim + dim + num_mask_bits, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
            nn.Sigmoid(),
        )
        # Start slightly image-biased (sigmoid(1.0) ~ 0.73) - a sensible prior for dermoscopy.
        nn.init.constant_(self.gate_net[2].bias, 1.0)

    def forward(self, h_img: torch.Tensor, h_meta: torch.Tensor, mask: torch.Tensor) -> FusionOut:
        mask = mask.to(h_img.dtype)
        g = self.gate_net(torch.cat([h_img, h_meta, mask], dim=-1))
        if self.availability_prior:
            avail = mask.mean(dim=-1, keepdim=True)
            g = 1.0 - avail * (1.0 - g)
        h_fused = g * h_img + (1.0 - g) * h_meta
        image_weight = g.mean(dim=-1)
        return h_fused, image_weight, 1.0 - image_weight, g


class ConcatFusion(nn.Module):
    """Static baseline: concatenate both embeddings and project back to ``dim`` (no adaptive weights)."""

    def __init__(self, dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout))

    def forward(self, h_img: torch.Tensor, h_meta: torch.Tensor, mask: torch.Tensor) -> FusionOut:
        return self.proj(torch.cat([h_img, h_meta], dim=-1)), None, None, None


class ImageOnlyFusion(nn.Module):
    """Baseline: ignore metadata entirely (image weight = 1)."""

    def forward(self, h_img: torch.Tensor, h_meta: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None) -> FusionOut:
        ones = torch.ones(h_img.shape[0], device=h_img.device, dtype=h_img.dtype)
        return h_img, ones, torch.zeros_like(ones), None
