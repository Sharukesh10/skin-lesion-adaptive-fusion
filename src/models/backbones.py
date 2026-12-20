"""Single lightweight CNN backbone (EfficientNet-B0 by default) used as an image feature extractor.

Swappable with ``model.backbone`` / ``--backbone``: ``efficientnet_b0`` | ``mobilenet_v3_large`` | ``resnet50``.
Every backbone exposes:

* ``features``      - convolutional trunk returning a (B, C, H, W) map
* ``out_dim``       - C (1280 / 960 / 2048)
* ``target_layer``  - final conv block used by Grad-CAM
"""
from __future__ import annotations

from typing import Dict

import torch
from torch import nn

SUPPORTED_BACKBONES: Dict[str, int] = {
    "efficientnet_b0": 1280,
    "mobilenet_v3_large": 960,
    "resnet50": 2048,
}


class ImageBackbone(nn.Module):
    """CNN trunk + global average pooling -> (B, out_dim) feature vector."""

    def __init__(self, name: str = "efficientnet_b0", pretrained: bool = True) -> None:
        super().__init__()
        from torchvision import models

        name = name.lower()
        if name not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone '{name}'. Choose from {list(SUPPORTED_BACKBONES)}")
        self.name = name
        self.out_dim = SUPPORTED_BACKBONES[name]

        if name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            self.features = net.features
            self.target_layer = self.features[-1]
        elif name == "mobilenet_v3_large":
            weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
            net = models.mobilenet_v3_large(weights=weights)
            self.features = net.features
            self.target_layer = self.features[-1]
        else:  # resnet50
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            net = models.resnet50(weights=weights)
            self.features = nn.Sequential(
                net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4
            )
            self.target_layer = self.features[-1]
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.pool(self.features(x)), 1)

    def set_trainable(self, trainable: bool) -> None:
        for p in self.parameters():
            p.requires_grad = trainable
