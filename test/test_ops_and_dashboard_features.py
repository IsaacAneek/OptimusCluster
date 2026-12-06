"""Tests for mDNS preference, stale NFS detection, and new dashboard dataset/preflight APIs."""

from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from optimus.cluster import OptimusConfig, WorkerNodeConfig
from optimus.controller.dataset_manager import DatasetManager
from optimus.controller.launcher import DDPLauncher
from optimus.controller.scheduler import ScheduleResult, SelectedNode
from optimus.dashboard import app as dashboard_app
from optimus.dashboard.observability import _annotate_stale_mounts
from optimus.protocol.messages import CacheSummaryResponse, JobResponse


def test_launcher_passes_mdns_hostname_instead_of_hardcoded_ip():
    submitted = []

    class _Client:
        def submit_job(self, req, timeout=None):
            submitted.append(req)
            return JobResponse(job_id=req.job_id, accepted=True)

    launcher = DDPLauncher(client_manager=SimpleNamespace(get_client=lambda h, p: _Client()))
    sched = ScheduleResult(
        job_id="j1",
        dataset_id="cifar10",
        dataset_version="v1",
        world_size=2,
        output_file="/tmp/selected_nodes.json",
        selected_nodes=[
            SelectedNode("pi02.local", 45870, "worker-pi02", 0, 0, 0, 1.0, 1.0),
            SelectedNode("pi03.local", 45870, "worker-pi03", 1, 0, 0, 1.0, 0.9),
        ],
    )
    launcher.launch(sched)
    assert len(submitted) == 2
    assert all(req.master_addr == "pi02.local" for req in submitted)


def test_annotate_stale_mounts_flags_ip_drift():
    node = {
        "hostname": "pi02.local",
        "role": "Worker",
        "mounts": [
            {
                "source": "ctrl.local:/opt/optimus/datasets",
                "target": "/opt/optimus/datasets",
                "filesystem": "nfs4",
                "options": "ro,relatime,addr=192.168.0.106",
            }
        ],
        "errors": [],
    }
    _annotate_stale_mounts(node, "ctrl.local", {"192.168.0.114"})
    assert node["stale_mounts"] == ["/opt/optimus/datasets"]
    assert node["mounts"][0]["stale_addr"] is True
    assert node["mounts"][0]["mounted_addr"] == "192.168.0.106"
    assert node["mounts"][0]["expected_addr"] == "192.168.0.114"
    assert any("Stale NFS mount" in e for e in node["errors"])


def test_dashboard_dataset_manifest_warm_and_delete(tmp_path, monkeypatch):
    datasets_root = tmp_path / "datasets"
    v1 = datasets_root / "cifar10" / "v1"
    (v1 / "cat").mkdir(parents=True)
    (v1 / "cat" / "01.png").write_bytes(b"png-bytes")

    cfg = OptimusConfig()
    cfg.dataset.controller_storage = str(datasets_root)
    cfg.workers = [WorkerNodeConfig(hostname="pi02.local", port=45870, enabled=True)]

    fake_cluster = SimpleNamespace(
        config=cfg,
        config_path=str(tmp_path / "config.yaml"),
        dataset_manager=DatasetManager(str(datasets_root)),
        cache_coordinator=SimpleNamespace(
            warm_cache=Mock(
                return_value=CacheSummaryResponse(
                    worker_id="worker-pi02",
                    dataset_id="cifar10",
                    dataset_version="v1",
                    cached_files_count=1,
                    total_cached_bytes=9,
                    cache_hits=0,
                    cache_misses=1,
                )
            )
        ),
    )
    monkeypatch.setattr(dashboard_app, "get_cluster", lambda: fake_cluster)

    client = TestClient(
        dashboard_app.app,
        base_url="http://127.0.0.1:8080",
        client=("127.0.0.1", 50000),
    )
    headers = {"Origin": "http://127.0.0.1:8080", "Host": "127.0.0.1:8080"}

    # Initially no manifest -> manifest_stale is True
    listed = client.get("/api/datasets").json()
    assert len(listed) == 1
    assert listed[0]["classes"] == 1
    assert listed[0]["has_manifest"] is False
    assert listed[0]["manifest_stale"] is True

    # Rebuild manifest
    rebuilt = client.post("/api/datasets/cifar10/v1/manifest", headers=headers)
    assert rebuilt.status_code == 200
    assert rebuilt.json()["total_files"] == 1

    # Now manifest is valid
    listed2 = client.get("/api/datasets").json()
    assert listed2[0]["has_manifest"] is True
    assert listed2[0]["manifest_stale"] is False

    # Warm cache
    warmed = client.post("/api/datasets/cifar10/v1/warm", headers=headers)
    assert warmed.status_code == 200
    assert warmed.json()["workers"][0]["cached_files"] == 1

    # Delete dataset version (requires localhost + same-origin)
    deleted = client.delete("/api/datasets/cifar10/v1", headers=headers)
    assert deleted.status_code == 200
    assert client.get("/api/datasets").json() == []
