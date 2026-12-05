"""
Tests for Optimus Web Dashboard.
Verifies HTML template rendering, static mounts, and REST API endpoints including LAN discovery.
"""

from fastapi.testclient import TestClient
import importlib
import json
from types import SimpleNamespace
import pytest

from optimus.dashboard.app import app


@pytest.fixture
def client(monkeypatch, tmp_path):
    from optimus.cluster import OptimusConfig
    from optimus.sdk import Optimus
    dashboard = importlib.import_module("optimus.dashboard.app")
    config = OptimusConfig()
    config.dataset.controller_storage = str(tmp_path / "datasets")
    config.training.checkpoint_directory = str(tmp_path / "checkpoints")
    config.scheduler.output_directory = str(tmp_path / "runs")
    cluster = Optimus(config, allow_empty=True)
    monkeypatch.setattr(dashboard, "cluster_instance", cluster)
    monkeypatch.setattr(cluster.discovery_manager, "scan_lan_topology", lambda: [])
    yield TestClient(app)
    cluster.close()


def test_dashboard_index_and_bundled_assets(client):
    import re
    response = client.get("/")
    assert response.status_code == 200
    assert 'id="root"' in response.text
    assert 'alpine' not in response.text
    assets = re.findall(r'(?:src|href)="(/static/[^"]+)"', response.text)
    assert len(assets) >= 2
    for path in assets:
        assert client.get(path).status_code == 200
    assert client.get('/static/fonts/ibm-plex-sans-400.woff2').status_code == 200
    assert client.get('/static/app.js').status_code == 404


def test_dashboard_api_overview(client):
    """Verifies the /api/overview endpoint returns valid JSON summary."""
    response = client.get("/api/overview")
    assert response.status_code == 200
    data = response.json()
    assert "available_workers" in data
    assert "active_jobs" in data
    assert "total_cached_bytes" in data


def test_dashboard_api_workers(client):
    """Verifies the /api/workers endpoint returns worker node array."""
    response = client.get("/api/workers")
    assert response.status_code == 200
    workers = response.json()
    assert isinstance(workers, list)


def test_monitoring_limits_log_requests_to_configured_nodes(client):
    nodes = client.get('/api/monitoring').json()['nodes']
    assert nodes[0]['role'] == 'Controller'
    assert client.get('/api/monitoring/logs?hostname=attacker').status_code == 404
    assert client.get('/api/monitoring/logs', params={'hostname': nodes[0]['hostname'], 'source': '../secret'}).status_code == 400


def test_dashboard_api_discovery(client):
    """Verifies the /api/discovery endpoint returns discovered LAN host array."""
    response = client.get("/api/discovery")
    assert response.status_code == 200
    hosts = response.json()
    assert isinstance(hosts, list)


def test_dashboard_api_jobs(client):
    """Verifies the /api/jobs endpoint returns job list."""
    response = client.get("/api/jobs")
    assert response.status_code == 200
    jobs = response.json()
    assert isinstance(jobs, list)


def test_dashboard_api_cache(client):
    """Verifies the /api/cache endpoint returns cache summary array."""
    response = client.get("/api/cache")
    assert response.status_code == 200
    cache = response.json()
    assert isinstance(cache, list)


def test_dashboard_api_checkpoints(client):
    """Verifies the /api/checkpoints endpoint returns structured node and checkpoint arrays."""
    response = client.get("/api/checkpoints")
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "nodes" in data
    assert "checkpoints" in data
    assert isinstance(data["nodes"], list)
    assert isinstance(data["checkpoints"], list)
    assert "total_checkpoints" in data["summary"]
    assert "nodes_count" in data["summary"]


def test_checkpoints_use_separate_controller_and_worker_paths(client, monkeypatch, tmp_path):
    """A workstation mount path must never be sent to remote workers."""
    from optimus.cluster import OptimusConfig, WorkerNodeConfig
    from optimus.protocol.messages import CheckpointEntry, CheckpointListResponse

    dashboard = importlib.import_module("optimus.dashboard.app")
    checkpoint = tmp_path / "mounted" / "job-1" / "checkpoint-0002"
    checkpoint.mkdir(parents=True)
    (checkpoint / "metadata.json").write_text(json.dumps({"epoch": 2, "dataset_id": "cifar10"}))
    (checkpoint / "model.pt").write_bytes(b"weights")
    config = OptimusConfig()
    config.training.checkpoint_directory = str(tmp_path / "mounted")
    config.training.worker_checkpoint_directory = "/srv/checkpoints"
    config.scheduler.output_directory = str(tmp_path / "runs")
    config.workers = [WorkerNodeConfig(hostname="pi02.local")]
    requested_paths = []

    def list_checkpoints(checkpoint_dir, timeout):
        requested_paths.append(checkpoint_dir)
        return CheckpointListResponse(checkpoints=[CheckpointEntry(
            job_id="job-1", checkpoint_name="checkpoint-0002", epoch=2)])

    cluster = SimpleNamespace(config=config, client_manager=SimpleNamespace(
        get_client=lambda *args: SimpleNamespace(list_checkpoints=list_checkpoints)))
    monkeypatch.setattr(dashboard, "get_cluster", lambda: cluster)
    data = client.get("/api/checkpoints").json()
    assert requested_paths == ["/srv/checkpoints"]
    assert data["summary"]["total_checkpoints"] == 1
    assert data["nodes"][0]["checkpoint_dir"] == str(tmp_path / "mounted")
    assert data["nodes"][1]["checkpoint_dir"] == "/srv/checkpoints"
    assert "pi02.local" in data["checkpoints"][0]["verified_nodes"]
    metadata = client.get("/api/checkpoints/job-1/checkpoint-0002/metadata")
    assert metadata.status_code == 200
    assert metadata.json()["epoch"] == 2


def test_shared_dataset_is_visible_without_worker_cache(client, monkeypatch, tmp_path):
    dashboard = importlib.import_module("optimus.dashboard.app")
    dataset = tmp_path / "cifar10" / "v1"
    (dataset / "cat").mkdir(parents=True)
    (dataset / "cat" / "image.png").write_bytes(b"image")
    (dataset / "manifest.json").write_text("{}")
    config = SimpleNamespace(dataset=SimpleNamespace(controller_storage=str(tmp_path)))
    monkeypatch.setattr(dashboard, "get_cluster", lambda: SimpleNamespace(config=config))
    assert client.get("/api/datasets").json() == [
        {
            "dataset_id": "cifar10",
            "version": "v1",
            "files": 1,
            "bytes": 5,
            "classes": 1,
            "has_manifest": False,
            "manifest_files": 0,
            "manifest_stale": True,
        }
    ]


def test_cache_defaults_to_all_datasets_and_accepts_selection(client, monkeypatch):
    dashboard = importlib.import_module("optimus.dashboard.app")
    from optimus.protocol.messages import CacheSummaryResponse

    queried = []
    def summary(hostname, port, dataset_id, version):
        queried.append((dataset_id, version))
        return CacheSummaryResponse()

    cluster = SimpleNamespace(
        probe_manager=SimpleNamespace(get_all_states=lambda: [SimpleNamespace(hostname="pi02", port=45870)]),
        cache_coordinator=SimpleNamespace(get_summary=summary))
    monkeypatch.setattr(dashboard, "get_cluster", lambda: cluster)
    assert client.get("/api/cache").status_code == 200
    response = client.get("/api/cache?dataset_id=cifar10&version=v1")
    assert queried == [("", ""), ("cifar10", "v1")]
    assert response.json()[0]["dataset_id"] == "cifar10"
    assert response.json()[0]["cached_files"] == 0


def test_latest_checkpoint_uses_time_not_job_name(tmp_path):
    import os
    from optimus.dashboard.app import _scan_local_checkpoints

    for name, modified in [("z-old-job", 100), ("a-new-job", 200)]:
        checkpoint = tmp_path / name / "checkpoint-0000"
        checkpoint.mkdir(parents=True)
        model = checkpoint / "model.pt"
        model.write_bytes(b"weights")
        os.utime(model, (modified, modified))
    checkpoints = _scan_local_checkpoints(str(tmp_path), str(tmp_path / "runs"))
    assert [c["job_id"] for c in checkpoints] == ["a-new-job", "z-old-job"]


def test_remote_only_checkpoints_are_listed(client, monkeypatch, tmp_path):
    from optimus.cluster import OptimusConfig, WorkerNodeConfig
    from optimus.protocol.messages import CheckpointEntry, CheckpointListResponse
    dashboard = importlib.import_module('optimus.dashboard.app')
    config = OptimusConfig()
    config.training.checkpoint_directory = str(tmp_path / 'missing')
    config.scheduler.output_directory = str(tmp_path / 'runs')
    config.workers = [WorkerNodeConfig(hostname='pi02.local')]
    response = CheckpointListResponse(checkpoints=[CheckpointEntry(job_id='isaac-run', checkpoint_name='checkpoint-0002', epoch=2, loss=.4, total_size_bytes=1048576, path='/srv/checkpoints/isaac-run/checkpoint-0002')])
    cluster = SimpleNamespace(config=config, client_manager=SimpleNamespace(get_client=lambda *args: SimpleNamespace(list_checkpoints=lambda **kwargs: response)))
    monkeypatch.setattr(dashboard, 'get_cluster', lambda: cluster)
    data = client.get('/api/checkpoints').json()
    assert data['summary']['total_checkpoints'] == 1
    assert data['checkpoints'][0]['verified_nodes'] == ['pi02.local']
    assert data['checkpoints'][0]['locations'][0]['hostname'] == 'pi02.local'


def test_saved_jobs_and_worker_observations(client, monkeypatch, tmp_path):
    from optimus.cluster import WorkerNodeConfig
    dashboard = importlib.import_module('optimus.dashboard.app')
    cluster = dashboard.get_cluster()
    run = tmp_path / 'runs' / 'sdk-job'
    run.mkdir(parents=True)
    (run / 'job.json').write_text(json.dumps({'job_id':'sdk-job','status':2,'start_time':1,'world_size':2,'selected_nodes':[]}))
    (run / 'config.json').write_text(json.dumps({'epochs':5}))
    # An unavailable rank must not turn a saved running state into a confirmed run.
    data = client.get('/api/jobs/observations').json()
    assert data['jobs'][0]['stale'] is True
    assert data['jobs'][0]['stoppable'] is False
    cluster.config.workers = [WorkerNodeConfig(hostname='pi02')]
    def request(*args, **kwargs):
        return 200, {'jobs':[{'job_id':'sdk-job','status':2,'rank':0,'world_size':2,'epoch':3,'loss':.25}]}
    monkeypatch.setattr(cluster.client_manager, 'get_client', lambda *args: SimpleNamespace(request=request))
    job = client.get('/api/jobs').json()[0]
    assert job['ranks'][0]['hostname'] == 'pi02'
    assert job['config']['epochs'] == 5
    assert job['stale'] is True
    assert job['loss'] == .25


def test_stop_requests_originating_controller_cancellation(client, monkeypatch, tmp_path):
    dashboard = importlib.import_module('optimus.dashboard.app')
    run = tmp_path / 'runs' / 'sdk-job'
    run.mkdir(parents=True)
    (run / 'job.json').write_text('{}')
    async def jobs(cluster):
        return {'jobs':[{'job_id':'sdk-job','stoppable':True}]}
    monkeypatch.setattr(dashboard, 'collect_jobs', jobs)
    assert client.post('/api/jobs/sdk-job/stop').status_code == 200
    assert json.loads((run / 'cancel.json').read_text())['reason'] == 'Stopped from dashboard'


def test_log_proxy_rejects_unconfigured_hosts(client):
    assert client.get('/api/jobs/job1/logs?hostname=attacker&rank=0').status_code == 404


def test_storage_reports_controller_without_workers(client):
    result = client.get('/api/storage').json()
    assert result[0]['role'] == 'Controller'
    assert isinstance(result[0]['mounts'], list)
    assert 'torch_version' in result[0]
