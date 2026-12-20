"""Unified multimodal classifier supporting ``image_only`` | ``concat`` | ``adaptive_gated``.

    image ─ Backbone ─ GAP ─ Linear(C→256)+LN+GELU+Dropout(0.3) ─ h_img ┐
                                                                         ├─ Fusion ─ h_fused ─ Head ─ logits
    meta  ─ MetadataMLP ─────────────────────────────────────── h_meta ┘
    mask  ─────────────────────────────────────────────────────────────┘ (gate conditioning)

    Head: Linear(256→128) + GELU + Dropout(0.3) + Linear(128→7)
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn

from src.models.adaptive_fusion import AdaptiveGatedFusion, ConcatFusion, ImageOnlyFusion
from src.models.backbones import ImageBackbone
from src.models.metadata_mlp import MetadataMLP

FUSION_MODES = ("image_only", "concat", "adaptive_gated")


class SkinLesionClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 7,
        meta_in_dim: int = 0,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        fusion_mode: str = "adaptive_gated",
        embed_dim: int = 256,
        image_dropout: float = 0.3,
        meta_hidden_dim: int = 128,
        meta_dropout: float = 0.2,
        gate_hidden_dim: int = 128,
        head_hidden_dim: int = 128,
        head_dropout: float = 0.3,
        availability_prior: bool = True,
    ) -> None:
        super().__init__()
        if fusion_mode not in FUSION_MODES:
            raise ValueError(f"fusion_mode must be one of {FUSION_MODES}; got '{fusion_mode}'")
        if fusion_mode != "image_only" and meta_in_dim <= 0:
            raise ValueError("meta_in_dim must be > 0 for metadata fusion modes")
        self.fusion_mode = fusion_mode
        self.num_classes = num_classes
        self.meta_in_dim = meta_in_dim

        self.backbone = ImageBackbone(backbone, pretrained)
        self.image_proj = nn.Sequential(
            nn.Linear(self.backbone.out_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(image_dropout)
        )
        if fusion_mode == "image_only":
            self.meta_mlp = None
            self.fusion = ImageOnlyFusion()
        else:
            self.meta_mlp = MetadataMLP(meta_in_dim, meta_hidden_dim, embed_dim, meta_dropout)
            self.fusion = (
                AdaptiveGatedFusion(embed_dim, gate_hidden_dim, 3, availability_prior)
                if fusion_mode == "adaptive_gated" else ConcatFusion(embed_dim)
            )
        self.head = nn.Sequential(
            nn.Linear(embed_dim, head_hidden_dim), nn.GELU(), nn.Dropout(head_dropout), nn.Linear(head_hidden_dim, num_classes)
        )

    @property
    def target_layer(self) -> nn.Module:
        """Final convolutional block (Grad-CAM target)."""
        return self.backbone.target_layer

    def forward(self, image: torch.Tensor, meta: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        h_img = self.image_proj(self.backbone(image))
        if self.fusion_mode == "image_only":
            h_fused, w_img, w_meta, gate = self.fusion(h_img)
        else:
            if meta is None:  # image-only inference on a metadata model: encode "everything missing"
                raise ValueError("Metadata fusion model needs `meta` and `mask` (use an all-missing encoding for image-only).")
            if mask is None:
                mask = meta[:, -3:]
            h_meta = self.meta_mlp(meta.to(h_img.dtype))
            h_fused, w_img, w_meta, gate = self.fusion(h_img, h_meta, mask)
        logits = self.head(h_fused)
        return {"logits": logits, "image_weight": w_img, "meta_weight": w_meta, "gate": gate}

    def param_groups(self, lr_backbone: float, lr_head: float, weight_decay: float):
        """Differential learning rates: pretrained trunk gets a smaller LR than the new layers."""
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        other = [p for n, p in self.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        return [
            {"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay, "name": "backbone"},
            {"params": other, "lr": lr_head, "weight_decay": weight_decay, "name": "head"},
        ]


def model_kwargs_from_config(cfg: Dict[str, Any], meta_in_dim: int, fusion_mode: Optional[str] = None, backbone: Optional[str] = None) -> Dict[str, Any]:
    m = cfg["model"]
    return {
        "num_classes": len(cfg["classes"]["names"]),
        "meta_in_dim": int(meta_in_dim),
        "backbone": backbone or m["backbone"],
        "pretrained": bool(m["pretrained"]),
        "fusion_mode": fusion_mode or m["fusion_mode"],
        "embed_dim": int(m["embed_dim"]),
        "image_dropout": float(m["image_dropout"]),
        "meta_hidden_dim": int(m["meta_hidden_dim"]),
        "meta_dropout": float(m["meta_dropout"]),
        "gate_hidden_dim": int(m["gate_hidden_dim"]),
        "head_hidden_dim": int(m["head_hidden_dim"]),
        "head_dropout": float(m["head_dropout"]),
        "availability_prior": bool(m.get("availability_prior", True)),
    }


def build_model(model_kwargs: Dict[str, Any]) -> SkinLesionClassifier:
    return SkinLesionClassifier(**model_kwargs)


def load_model_from_checkpoint(ckpt: Dict[str, Any], device: Any = "cpu") -> SkinLesionClassifier:
    """Rebuild a model from a checkpoint dict (no ImageNet download: weights come from the checkpoint)."""
    kwargs = dict(ckpt["model_kwargs"])
    kwargs["pretrained"] = False
    model = build_model(kwargs)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval()
