"""Train ShuffleNetV2 on CIFAR-10 across the Optimus cluster."""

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

DATASET_URL = "https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz"
CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

SPEC = WorkloadSpec(
    name="ShuffleNetV2",
    folder=HERE,
    task_type="classification",
    dataset_id="examples_shufflenetv2_cifar10",
    dataset_description="CIFAR-10 subset (900 train / 200 test across 10 classes, 32x32 RGB)",
    dataset_url=DATASET_URL,
    model_description="`torchvision.models.shufflenet_v2_x1_0`",
    model_factory="workload:build_model",
    dataset_factory="workload:build_dataset",
    model_kwargs={"num_classes": 10},
    epochs=3,
    global_batch_size=36,
    lr=0.01,
    optimizer_type="SGD",
    loss_type="CrossEntropyLoss",
)


def prepare_dataset(data_dir: Path) -> Dict[str, Any]:
    return prepare_fastai_image_dataset(
        data_dir=data_dir,
        url=DATASET_URL,
        archive_name="cifar10.tgz",
        classes=CIFAR10_CLASSES,
        train_per_class=90,
        test_per_class=20,
        val_split_name="test",
    )


def evaluate_model(model: nn.Module, test_dir: Path) -> Dict[str, Any]:
    return evaluate_image_classifier(model, test_dir, build_dataset, nn.CrossEntropyLoss())


if __name__ == "__main__":
    run_train_cli(SPEC, prepare_dataset, evaluate_model)
