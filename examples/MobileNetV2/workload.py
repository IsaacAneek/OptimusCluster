"""MobileNetV2 workload on Imagewoof-160 (PyTorch DDP)."""

from typing import Optional
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import mobilenet_v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(num_classes: int = 10) -> nn.Module:
    return mobilenet_v2(weights=None, num_classes=num_classes)


def build_dataset(data_dir: Optional[str]) -> Dataset:
    if not data_dir:
        raise ValueError("MobileNetV2 requires prepared Imagewoof images on worker")
    tf = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return ImageFolder(data_dir, transform=tf)
