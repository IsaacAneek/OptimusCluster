"""Linear SVR (PyTorch L1-loss linear regressor) workload on UCI Wine Quality White."""

from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn
from torch.utils.data import Dataset, TensorDataset


def build_model() -> nn.Module:
    return nn.Linear(11, 1)


def build_dataset(data_dir: Optional[str]) -> Dataset:
    if not data_dir:
        raise ValueError("LinearSVR requires prepared dataset files on worker")
    payload = torch.load(Path(data_dir) / "train.pt", weights_only=True)
    return TensorDataset(payload["x"], payload["y"])
