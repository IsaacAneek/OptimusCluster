"""Minimal module-level model and dataset factories for unit tests."""

from typing import Optional
import torch.nn as nn
from torch.utils.data import Dataset

from optimus.training.factories import synthetic_dataset


class SampleConvNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(8, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def build_model(num_classes: int = 10) -> nn.Module:
    return SampleConvNet(num_classes=num_classes)


def build_dataset(data_dir: Optional[str], synthetic_samples: int = 16) -> Dataset:
    return synthetic_dataset(num_samples=synthetic_samples, num_classes=10, input_shape=(3, 32, 32))
