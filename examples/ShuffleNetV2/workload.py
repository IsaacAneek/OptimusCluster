"""ShuffleNetV2 workload on CIFAR-10 (PyTorch DDP)."""

from typing import Optional
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import shufflenet_v2_x1_0

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def build_model(num_classes: int = 10) -> nn.Module:
    return shufflenet_v2_x1_0(weights=None, num_classes=num_classes)


def build_dataset(data_dir: Optional[str]) -> Dataset:
    if not data_dir:
        raise ValueError("ShuffleNetV2 requires prepared CIFAR-10 images on worker")
    tf = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    return ImageFolder(data_dir, transform=tf)
