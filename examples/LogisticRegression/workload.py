"""Logistic Regression workload on UCI Breast Cancer WDBC (PyTorch DDP)."""

from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn
from torch.utils.data import Dataset, TensorDataset


def build_model(num_classes: int = 2) -> nn.Module:
    return nn.Linear(30, num_classes)


def build_dataset(data_dir: Optional[str]) -> Dataset:
    if not data_dir:
        raise ValueError("LogisticRegression requires prepared dataset files on worker")
    payload = torch.load(Path(data_dir) / "train.pt", weights_only=True)
    return TensorDataset(payload["x"], payload["y"])
