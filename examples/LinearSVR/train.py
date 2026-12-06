"""Train PyTorch LinearSVR (L1-loss linear support-vector-style regressor) on UCI Wine Quality."""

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

DATASET_URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"

SPEC = WorkloadSpec(
    name="LinearSVR",
    folder=HERE,
    task_type="regression",
    dataset_id="examples_linear_svr_wine_white",
    dataset_description="UCI Wine Quality White (3,900 train / 998 test, 11 physicochemical features -> quality score)",
    dataset_url=DATASET_URL,
    model_description="PyTorch Linear SVR (`nn.Linear(11, 1)` trained with `nn.L1Loss` + L2 weight decay)",
    model_factory="workload:build_model",
    dataset_factory="workload:build_dataset",
    epochs=20,
    global_batch_size=60,
    lr=0.02,
    optimizer_type="SGD",
    loss_type="L1Loss",
    notes=(
        "Classic kernel SVR (dual QP optimization in scikit-learn) is not differentiable under PyTorch DDP; "
        "this workload implements a DDP-compatible Linear SVR using `nn.Linear(11, 1)` with `L1Loss` and L2 regularization (`weight_decay=1e-4`)."
    ),
)


def prepare_dataset(data_dir: Path) -> Dict[str, Any]:
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    if (train_dir / "train.pt").is_file() and (test_dir / "test.pt").is_file():
        return {"train_source": train_dir, "test_dir": test_dir, "train_samples": 3900, "test_samples": 998}

    archive = download_file(DATASET_URL, Path.home() / ".cache" / "optimus" / "downloads" / "wine_quality.zip")
    with zipfile.ZipFile(archive) as zf:
        lines = zf.read("winequality-white.csv").decode("utf-8").splitlines()[1:]

    rows = [[float(v) for v in line.split(";")] for line in lines if line.strip()]
    tensor = torch.tensor(rows, dtype=torch.float32)
    x, y = tensor[:, :11], tensor[:, 11:12]

    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(2026))
    train_idx, test_idx = perm[:3900], perm[3900:]

    x_mean, x_std = x[train_idx].mean(0), x[train_idx].std(0).clamp_min(1e-8)

    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"x": (x[train_idx] - x_mean) / x_std, "y": y[train_idx]}, train_dir / "train.pt")
    torch.save({"x": (x[test_idx] - x_mean) / x_std, "y": y[test_idx]}, test_dir / "test.pt")
    return {"train_source": train_dir, "test_dir": test_dir, "train_samples": 3900, "test_samples": len(test_idx)}


def evaluate_model(model: nn.Module, test_dir: Path) -> Dict[str, Any]:
    return evaluate_tabular_model(model, test_dir, "regression", nn.L1Loss())


if __name__ == "__main__":
    run_train_cli(SPEC, prepare_dataset, evaluate_model)
