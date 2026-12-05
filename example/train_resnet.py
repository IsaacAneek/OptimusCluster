"""
Optimus ResNet-18 Distributed Training Example (Real CIFAR-10 Dataset).
Demonstrates training ResNet-18 across Raspberry Pi 5 workers using PyTorch DDP
(Gloo backend), NFS dataset export, and worker-local dataset caching.
"""

import argparse
import logging
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet18

# Allow both `python example/train_resnet.py` and `python -m example.train_resnet`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from example.cifar10 import CIFAR10_CLASSES  # noqa: E402
from example.train_cifar10 import ensure_cifar10_dataset  # noqa: E402
from optimus import Dataset, Optimus, Trainer  # noqa: E402
from optimus.configuration import read_data  # noqa: E402


def build_resnet_model(num_classes: int = len(CIFAR10_CLASSES)) -> nn.Module:
    """Builds a ResNet-18 model configured for CPU training."""
    model = resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Optimus ResNet-18 Distributed Training (CIFAR-10)")
    parser.add_argument(
        "--config",
        type=str,
        default=os.environ.get("OPTIMUS_CONFIG", "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Per-worker mini-batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--workers", type=int, default=2, help="Number of DDP worker nodes")
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=100,
        help="Real CIFAR-10 images to ensure per class",
    )
    parser.add_argument(
        "--warm-cache",
        action="store_true",
        help="Explicitly pre-warm worker caches before scheduling",
    )
    args = parser.parse_args()

    # 1. Ensure real CIFAR-10 dataset is downloaded into controller NFS storage
    dataset_path = os.path.join(
        read_data(args.config)["dataset"]["controller_storage"], "cifar10", "v1"
    )
    ensure_cifar10_dataset(output_dir=dataset_path, samples_per_class=args.samples_per_class)

    # 2. Initialize cluster controller
    print(f"\nConnecting to Optimus Cluster using '{args.config}'...")
    cluster = Optimus(config=args.config)

    print("\n--- Worker Health and Availability ---")
    print(cluster.probe())
    print("--------------------------------------\n")

    # 3. Define real CIFAR-10 dataset (exported via NFS, cached locally on workers)
    dataset = Dataset(
        source=dataset_path,
        dataset_id="cifar10",
        version="v1",
    )

    if args.warm_cache:
        print("Pre-warming worker caches for cifar10:v1...")
        cluster.dataset_manager.prepare_dataset(dataset)
        summaries = cluster.warm_cache("cifar10", "v1")
        for host, summary in summaries.items():
            print(
                f"  {host}: {summary.cached_files_count} files cached "
                f"({summary.total_cached_bytes:,} bytes)"
            )

    # 4. Define ResNet-18 model and optimizer
    num_classes = len(CIFAR10_CLASSES)
    model = build_resnet_model(num_classes=num_classes)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)

    # 5. Create managed Trainer
    trainer = Trainer(
        cluster=cluster,
        model=model,
        dataset=dataset,
        optimizer=optimizer,
        model_factory="torchvision.models:resnet18",
        dataset_factory="example.cifar10:build_dataset",
        model_kwargs={"num_classes": num_classes},
        epochs=args.epochs,
        workers=args.workers,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    # 6. Execute managed distributed training
    print(f"Starting ResNet-18 distributed training across {args.workers} workers for {args.epochs} epochs...")
    metrics = trainer.fit()

    print("\n--- Training Job Completed Successfully ---")
    print(f"Job ID: {metrics['job_id']}")
    print(f"Final Epoch: {metrics['epochs']}")
    print(f"Final Loss: {metrics['final_loss']:.4f}")
    print(f"Model Artifact: {metrics['final_model_path']}")
    print("-------------------------------------------\n")

    if os.path.isfile(metrics["final_model_path"]):
        print("Final model weights loaded into controller model instance!")


if __name__ == "__main__":
    main()
