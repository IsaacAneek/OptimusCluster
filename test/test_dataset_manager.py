"""Tests for DatasetManager manifest generation and empty-dataset guards."""

import json
import os
import pytest

from optimus.controller.dataset_manager import DatasetManager
from optimus.dataset import Dataset, DatasetManifest


def test_prepare_dataset_rejects_empty_dir_without_writing_manifest(tmp_path):
    storage = tmp_path / "datasets"
    mgr = DatasetManager(storage_root=str(storage))
    dataset = Dataset(
        source=str(storage / "animals" / "v1"),
        dataset_id="animals",
        version="v1",
    )

    with pytest.raises(FileNotFoundError, match="has no files"):
        mgr.prepare_dataset(dataset)

    assert not os.path.exists(mgr.get_manifest_path("animals", "v1"))


def test_prepare_dataset_rehashes_stale_empty_manifest(tmp_path):
    storage = tmp_path / "datasets"
    version_dir = storage / "animals" / "v1"
    cat_dir = version_dir / "cat"
    cat_dir.mkdir(parents=True)

    # Simulate a previously poisoned 0-file manifest.json
    manifest_path = version_dir / "manifest.json"
    DatasetManifest(
        dataset_id="animals",
        version="v1",
        total_bytes=0,
        total_files=0,
        files=[],
    ).save(str(manifest_path))

    # Populate actual data files
    sample = cat_dir / "img_0000.png"
    sample.write_bytes(b"fake-png-bytes")

    mgr = DatasetManager(storage_root=str(storage))
    dataset = Dataset(source=str(version_dir), dataset_id="animals", version="v1")
    manifest = mgr.prepare_dataset(dataset)

    assert manifest.total_files == 1
    assert manifest.total_bytes == len(b"fake-png-bytes")
    persisted = json.loads(manifest_path.read_text())
    assert persisted["total_files"] == 1
    assert persisted["total_bytes"] == len(b"fake-png-bytes")


def test_prepare_dataset_allows_empty_when_opted_in(tmp_path):
    storage = tmp_path / "datasets"
    mgr = DatasetManager(storage_root=str(storage))
    dataset = Dataset(
        source=str(storage / "synthetic" / "v1"),
        dataset_id="synthetic",
        version="v1",
    )

    manifest = mgr.prepare_dataset(dataset, allow_empty=True)
    assert manifest.total_files == 0
    assert manifest.total_bytes == 0
    assert os.path.isfile(mgr.get_manifest_path("synthetic", "v1"))


def test_prepare_dataset_auto_rehashes_when_files_change_on_disk(tmp_path):
    storage = tmp_path / "datasets"
    version_dir = storage / "cifar10" / "v1"
    (version_dir / "cat").mkdir(parents=True)
    (version_dir / "cat" / "01.png").write_bytes(b"first")

    mgr = DatasetManager(storage_root=str(storage))
    dataset = Dataset(source=str(version_dir), dataset_id="cifar10", version="v1")
    m1 = mgr.prepare_dataset(dataset)
    assert m1.total_files == 1

    # Add a second image without deleting manifest.json
    (version_dir / "cat" / "02.png").write_bytes(b"second-image")
    m2 = mgr.prepare_dataset(dataset)
    assert m2.total_files == 2
    assert m2.total_bytes == len(b"first") + len(b"second-image")
