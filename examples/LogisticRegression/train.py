"""Train LogisticRegression on UCI Breast Cancer WDBC across the Optimus cluster."""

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

DATASET_URL = "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip"

SPEC = WorkloadSpec(
    name="LogisticRegression",
    folder=HERE,
    task_type="classification",
    dataset_id="examples_logistic_regression_wdbc",
    dataset_description="UCI Breast Cancer Wisconsin Diagnostic (450 train / 119 test, 30 standardized features, binary malignant/benign)",
    dataset_url=DATASET_URL,
    model_description="PyTorch Logistic Regression (`nn.Linear(30, 2)`)",
    model_factory="workload:build_model",
    dataset_factory="workload:build_dataset",
    model_kwargs={"num_classes": 2},
    epochs=30,
    global_batch_size=30,
    lr=0.03,
    optimizer_type="SGD",
    loss_type="CrossEntropyLoss",
)


def prepare_dataset(data_dir: Path) -> Dict[str, Any]:
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    if (train_dir / "train.pt").is_file() and (test_dir / "test.pt").is_file():
        return {"train_source": train_dir, "test_dir": test_dir, "train_samples": 450, "test_samples": 119}

    archive = download_file(DATASET_URL, Path.home() / ".cache" / "optimus" / "downloads" / "wdbc.zip")
    with zipfile.ZipFile(archive) as zf:
        lines = zf.read("wdbc.data").decode("utf-8").splitlines()

    rows = [line.split(",") for line in lines if line.strip()]
    x = torch.tensor([[float(v) for v in row[2:]] for row in rows], dtype=torch.float32)
    y = torch.tensor([int(row[1] == "M") for row in rows], dtype=torch.long)

    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(2026))
    train_idx, test_idx = perm[:450], perm[450:]
    mean, std = x[train_idx].mean(0), x[train_idx].std(0).clamp_min(1e-8)

    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"x": (x[train_idx] - mean) / std, "y": y[train_idx]}, train_dir / "train.pt")
    torch.save({"x": (x[test_idx] - mean) / std, "y": y[test_idx]}, test_dir / "test.pt")
    return {"train_source": train_dir, "test_dir": test_dir, "train_samples": 450, "test_samples": len(test_idx)}


def evaluate_model(model: nn.Module, test_dir: Path) -> Dict[str, Any]:
    return evaluate_tabular_model(model, test_dir, "classification", nn.CrossEntropyLoss())


if __name__ == "__main__":
    run_train_cli(SPEC, prepare_dataset, evaluate_model)
