"""Train LinearRegression on UCI Airfoil Self-Noise across the Optimus cluster."""

import io
from pathlib import Path
import sys
from typing import Any, Dict
import zipfile

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import (  # noqa: E402
    WorkloadSpec,
    download_file,
    ensure_repo_on_syspath,
    evaluate_tabular_model,
    run_train_cli,
)

ensure_repo_on_syspath(HERE)

DATASET_URL = "https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip"

SPEC = WorkloadSpec(
    name="LinearRegression",
    folder=HERE,
    task_type="regression",
    dataset_id="examples_linear_regression_airfoil",
    dataset_description="UCI Airfoil Self-Noise (1,200 train / 303 test, 5 standardized features -> sound pressure dB)",
    dataset_url=DATASET_URL,
    model_description="PyTorch `nn.Linear(5, 1)`",
    model_factory="workload:build_model",
    dataset_factory="workload:build_dataset",
    epochs=30,
    global_batch_size=60,
    lr=0.05,
    optimizer_type="Adam",
    loss_type="MSELoss",
)


def prepare_dataset(data_dir: Path) -> Dict[str, Any]:
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    if (train_dir / "train.pt").is_file() and (test_dir / "test.pt").is_file():
        return {"train_source": train_dir, "test_dir": test_dir, "train_samples": 1200, "test_samples": 303}

    archive = download_file(DATASET_URL, Path.home() / ".cache" / "optimus" / "downloads" / "airfoil_self_noise.zip")
    with zipfile.ZipFile(archive) as zf:
        raw = zf.read("airfoil_self_noise.dat").decode("utf-8")

    rows = [[float(v) for v in line.split()] for line in raw.splitlines() if line.strip()]
    tensor = torch.tensor(rows, dtype=torch.float32)
    x, y = tensor[:, :5], tensor[:, 5:6]

    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(2026))
    train_idx, test_idx = perm[:1200], perm[1200:]

    x_mean, x_std = x[train_idx].mean(0), x[train_idx].std(0).clamp_min(1e-8)
    y_mean, y_std = y[train_idx].mean(0), y[train_idx].std(0).clamp_min(1e-8)

    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"x": (x[train_idx] - x_mean) / x_std, "y": (y[train_idx] - y_mean) / y_std}, train_dir / "train.pt")
    torch.save({"x": (x[test_idx] - x_mean) / x_std, "y": (y[test_idx] - y_mean) / y_std}, test_dir / "test.pt")
    return {"train_source": train_dir, "test_dir": test_dir, "train_samples": 1200, "test_samples": len(test_idx)}


def evaluate_model(model: nn.Module, test_dir: Path) -> Dict[str, Any]:
    return evaluate_tabular_model(model, test_dir, "regression", nn.MSELoss())


if __name__ == "__main__":
    run_train_cli(SPEC, prepare_dataset, evaluate_model)
