"""Metadata branch: MLP over ``[imputed/standardized features | availability mask]``.

Architecture (spec 3.3)::

    Linear(in_dim -> 128) + LayerNorm + GELU + Dropout(0.2)
    Linear(128 -> 128)    + LayerNorm + GELU
    Linear(128 -> 256)    + LayerNorm                       -> h_meta in R^256
"""
from __future__ import annotations

import torch
from torch import nn


class MetadataMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        if in_dim <= 0:
            raise ValueError("MetadataMLP in_dim must be positive")
        self.in_dim = in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, out_dim), nn.LayerNorm(out_dim),
        )

    def forward(self, meta: torch.Tensor) -> torch.Tensor:
        if meta.shape[-1] != self.in_dim:
            raise ValueError(f"MetadataMLP expected {self.in_dim} features, got {meta.shape[-1]}")
        return self.net(meta)
