from __future__ import annotations

from copy import deepcopy
from typing import Iterable, List

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, channels: Iterable[int]):
        super().__init__()
        layers: List[nn.Module] = []
        current = in_channels
        for out_channels in channels:
            layers.extend([
                nn.Conv2d(current, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])
            current = out_channels
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNetStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, blocks: int, stride: int):
        super().__init__()
        layers = [BasicBlock(in_channels, out_channels, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_channels, out_channels, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FlattenHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_blocks(model_name: str, num_classes: int) -> nn.ModuleList:
    name = model_name.lower().replace("-", "").replace("_", "")
    if name in {"vgg16", "vgg"}:
        return nn.ModuleList([
            ConvBlock(3, [64, 64]),
            ConvBlock(64, [128, 128]),
            ConvBlock(128, [256, 256, 256]),
            ConvBlock(256, [512, 512, 512]),
            ConvBlock(512, [512, 512, 512]),
            FlattenHead(512, num_classes),
        ])
    if name in {"resnet18", "resnet"}:
        return nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(3, 64, 3, 1, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
            ),
            ResNetStage(64, 64, 2, 1),
            ResNetStage(64, 128, 2, 2),
            ResNetStage(128, 256, 2, 2),
            ResNetStage(256, 512, 2, 2),
            FlattenHead(512, num_classes),
        ])
    raise ValueError(f"Unsupported model: {model_name}")


def clone_blocks(blocks: Iterable[nn.Module]) -> nn.ModuleList:
    return nn.ModuleList([deepcopy(block) for block in blocks])


def forward_blocks(blocks: Iterable[nn.Module], x: torch.Tensor) -> torch.Tensor:
    for block in blocks:
        x = block(x)
    return x


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
