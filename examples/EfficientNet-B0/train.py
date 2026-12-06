"""Train EfficientNet-B0 on Imagenette-160 across the Optimus cluster."""

from pathlib import Path
import sys
from typing import Any, Dict

import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import (  # noqa: E402
    WorkloadSpec,
    ensure_repo_on_syspath,
    evaluate_image_classifier,
    prepare_fastai_image_dataset,
    run_train_cli,
)
from workload import build_dataset  # noqa: E402

ensure_repo_on_syspath(HERE)

DATASET_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
IMAGENETTE_CLASSES = (
    "n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
    "n03394916", "n03417042", "n03425413", "n03445777", "n03888257",
)

SPEC = WorkloadSpec(
    name="EfficientNet-B0",
    folder=HERE,
    task_type="classification",
    dataset_id="examples_efficientnet_b0_imagenette",
    dataset_description="Imagenette-160 subset (600 train / 200 test across 10 classes, 64x64 RGB)",
    dataset_url=DATASET_URL,
    model_description="`torchvision.models.efficientnet_b0`",
    model_factory="workload:build_model",
    dataset_factory="workload:build_dataset",
    model_kwargs={"num_classes": 10},
    epochs=3,
    global_batch_size=24,
    lr=0.01,
    optimizer_type="SGD",
    loss_type="CrossEntropyLoss",
)


def prepare_dataset(data_dir: Path) -> Dict[str, Any]:
    return prepare_fastai_image_dataset(
        data_dir=data_dir,
        url=DATASET_URL,
        archive_name="imagenette2-160.tgz",
        classes=IMAGENETTE_CLASSES,
        train_per_class=60,
        test_per_class=20,
        val_split_name="val",
    )


def evaluate_model(model: nn.Module, test_dir: Path) -> Dict[str, Any]:
    return evaluate_image_classifier(model, test_dir, build_dataset, nn.CrossEntropyLoss())


if __name__ == "__main__":
    run_train_cli(SPEC, prepare_dataset, evaluate_model)
