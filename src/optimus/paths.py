"""Deployment path defaults shared by config, protocol and runtime components."""

from pathlib import Path

DEFAULT_ROOT = "/opt/optimus"


def managed_layout(root):
    root = Path(root)
    return dict(
        dataset=dict(
            controller_storage=str(root / "datasets"),
            nfs_export=str(root / "datasets"),
            worker_nfs_mount=str(root / "datasets"),
            fuse_mount=str(root / "dataset-cache"),
        ),
        training=dict(
            checkpoint_directory=str(root / "checkpoints"),
            checkpoint_nfs_export=str(root / "checkpoints"),
            worker_checkpoint_directory=str(root / "checkpoints"),
        ),
        cache=dict(
            directory=str(root / "cache"), database=str(root / "cache/cache.db")
        ),
        logging=dict(directory=str(root / "logs")),
        scheduler=dict(output_directory=str(root / "runs")),
    )


DEFAULT_PATHS = managed_layout(DEFAULT_ROOT)
