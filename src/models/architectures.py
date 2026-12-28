"""Deep Learning model architectures for UrbanNoise AI.

Exact architectural definitions matching the checkpoints trained on Kaggle GPU:
- UrbanCNN (Custom 4-stage 2D CNN baseline)
- UrbanResNet18 (Pretrained ResNet18 adapted for 1-channel Log-Mel Spectrograms)
- UrbanCRNN (CNN + 2-layer BiGRU + Temporal Attention Pooling)
- UrbanFeatureFusionNet (Dual-branch Spectrogram + Acoustic Descriptors)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models


class ConvBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool=(2, 2), drop: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.MaxPool2d(pool),
            nn.Dropout2d(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UrbanCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock2D(1, 32, (2, 2), 0.10),
            ConvBlock2D(32, 64, (2, 2), 0.15),
            ConvBlock2D(64, 128, (2, 2), 0.20),
            ConvBlock2D(128, 256, (2, 2), 0.25),
        )
        self.embed_dim = 512
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(256, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        return torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class UrbanResNet18(nn.Module):
    def __init__(self, num_classes: int = 10, pretrained: bool = False):
        super().__init__()
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        base = tv_models.resnet18(weights=weights)
        new_c1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                new_c1.weight.copy_(base.conv1.weight.data.sum(dim=1, keepdim=True))
        base.conv1 = new_c1
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.embed_dim = 1024
        self.head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class UrbanCRNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.cnn = nn.Sequential(
            ConvBlock2D(1, 32, (2, 2), 0.10),
            ConvBlock2D(32, 64, (2, 2), 0.15),
            ConvBlock2D(64, 128, (2, 2), 0.20),
            ConvBlock2D(128, 256, (4, 1), 0.25),
        )
        self.gru = nn.GRU(
            input_size=512,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.30,
        )
        self.attn = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.embed_dim = 512
        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(512, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cnn(x)
        seq = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1).permute(0, 2, 1)
        ro, _ = self.gru(seq)
        w = torch.softmax(self.attn(ro), dim=1)
        return torch.cat([(ro * w).sum(dim=1), ro.amax(dim=1)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class UrbanFeatureFusionNet(nn.Module):
    def __init__(self, backbone_name: str, extra_dim: int, num_classes: int = 10):
        super().__init__()
        self.spec_encoder = build_model(backbone_name, num_classes=num_classes, pretrained=False)
        spec_dim = self.spec_encoder.embed_dim
        self.spec_encoder.head = nn.Identity()
        self.acoustic_mlp = nn.Sequential(
            nn.Linear(extra_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(spec_dim + 128, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, x_spec: torch.Tensor, x_ac: torch.Tensor) -> torch.Tensor:
        return self.fusion_head(
            torch.cat([self.spec_encoder.forward_features(x_spec), self.acoustic_mlp(x_ac)], dim=1)
        )


def build_model(name: str, num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    if name == "UrbanCNN":
        return UrbanCNN(num_classes=num_classes)
    if name == "UrbanResNet18":
        return UrbanResNet18(num_classes=num_classes, pretrained=pretrained)
    if name == "UrbanCRNN":
        return UrbanCRNN(num_classes=num_classes)
    raise ValueError(f"Unsupported model name: {name}")
