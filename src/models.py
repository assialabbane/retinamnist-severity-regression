import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class OrdinalHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int = 5, dropout: float = 0.2):
        super().__init__()
        self.score = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1, bias=False))
        initial_increment = math.log(math.expm1(1.0))
        self.threshold_increments = nn.Parameter(
            torch.full((num_classes - 1,), initial_increment)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        score = self.score(features)
        thresholds = F.softplus(self.threshold_increments).cumsum(dim=0)
        return score - thresholds


class SmallCNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        def block(in_channels: int, out_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out_features = 128

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images).flatten(1)


class OrdinalImageModel(nn.Module):
    def __init__(self, name: str, backbone: nn.Module, feature_count: int):
        super().__init__()
        self.name = name
        self.backbone = backbone
        self.head = OrdinalHead(feature_count)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images))

    def configure_stage(self, stage: str) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = self.name == "cnn"

        if self.name != "cnn" and stage == "finetune":
            last_block = self.backbone.layer4 if self.name == "resnet18" else self.backbone.features[-1]
            for parameter in last_block.parameters():
                parameter.requires_grad = True

        for parameter in self.head.parameters():
            parameter.requires_grad = True

    def target_layer(self) -> nn.Module:
        if self.name != "resnet18":
            raise ValueError("Grad-CAM is currently implemented for ResNet18.")
        return self.backbone.layer4[-1]


def build_model(name: str, pretrained: bool = True) -> OrdinalImageModel:
    if name == "cnn":
        backbone = SmallCNNBackbone()
        return OrdinalImageModel(name, backbone, backbone.out_features)

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        feature_count = backbone.fc.in_features
        backbone.fc = nn.Identity()
        return OrdinalImageModel(name, backbone, feature_count)

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        feature_count = backbone.classifier[-1].in_features
        backbone.classifier = nn.Identity()
        return OrdinalImageModel(name, backbone, feature_count)

    raise ValueError(f"Unknown model: {name}")
