"""Log streaming, access boundaries and export fallback regressions."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from optimus.cluster import OptimusConfig, WorkerNodeConfig
from optimus.controller.probing import ProbeManager
from optimus.monitoring import node_logs
from optimus.provisioning.output import NodeOutput


def test_output_redacts_secrets_split_across_writes_and_flushes():
    output = []
    stream = NodeOutput(output.append, ["login-password", "cluster-secret"])
    stream.write("Collecting torch\nlogin-pass")
    stream.flush()
    assert output == ["Collecting torch\n"]
    stream.write("word and cluster-")
    stream.flush()
    stream.write("secret\nERROR: no wheel available")
    stream.finish()
    text = "".join(output)
    assert "login-password" not in text and "cluster-secret" not in text
    assert text.count("[redacted]") == 2
    assert "ERROR: no wheel available" in text


def test_node_logs_lists_training_sources_and_rejects_path_escape(tmp_path):
    (tmp_path / "job-1_rank0.log").write_text("epoch 3 loss .4\n")
    (tmp_path / "private.yaml").write_text("secret")
    (tmp_path / "outside_rank0.log").symlink_to(tmp_path / "private.yaml")
    logs = node_logs(tmp_path, "job-1_rank0.log")
    assert logs["text"] == "epoch 3 loss .4\n"
    assert "outside_rank0.log" not in {s["id"] for s in logs["sources"]}
    for source in ("../private.yaml", "private.yaml", "outside_rank0.log"):
        with pytest.raises(ValueError):
            node_logs(tmp_path, source)


def test_node_log_tail_is_bounded(tmp_path):
    (tmp_path / "optimusd.log").write_text("x" * 70000)
    result = node_logs(tmp_path)
    assert result["truncated"] and len(result["text"]) == 65536


def test_repeated_failed_probes_log_only_state_transitions(caplog):
    client = Mock()
    client.get_resources.side_effect = ConnectionRefusedError("worker refused")
    manager = ProbeManager(
        Mock(get_client=Mock(return_value=client)), failure_threshold=2
    )
    with caplog.at_level(logging.INFO):
        for _ in range(20):
            manager.probe_worker("pi03.local", 45870)
        assert sum("marked UNAVAILABLE" in r.message for r in caplog.records) == 1
        client.get_resources.side_effect = None
        client.get_resources.return_value = SimpleNamespace(
            worker_id="pi03",
            status=1,
            active_jobs=0,
            cpu_percent=0,
            ram_total_mb=1000,
            ram_available_mb=900,
            cache_disk_total_gb=10,
            cache_disk_available_gb=9,
            temperature_c=40,
            temperature_available=True,
        )
        manager.probe_worker("pi03.local", 45870)
        assert sum("recovered" in r.message for r in caplog.records) == 1


def test_storage_fallback_retains_exports_when_api_is_offline(monkeypatch):
    from optimus.dashboard import observability, nfs

    config = OptimusConfig()
    config.controller.hostname = "controller.local"
    config.dataset.nfs_server = "controller.local"
    config.workers = [WorkerNodeConfig(hostname="pi03.local")]
    api = Mock()
    api.request.side_effect = ConnectionRefusedError("offline")
    cluster = SimpleNamespace(
        config=config, client_manager=Mock(get_client=Mock(return_value=api))
    )
    monkeypatch.setattr(
        observability,
        "storage_inventory",
        lambda: dict(mounts=[], exports=[], errors=[]),
    )
    nfs._cache.clear()
    calls = []

    def command(args):
        calls.append(args)
        if args[0] == "showmount":
            return (
                f"Export list for {args[-1]}:\n/srv/checkpoints 192.168.0.0/24\n",
                None,
            )
        return "local mount statistics", None

    monkeypatch.setattr(nfs, "command", command)
    results = asyncio.run(observability.collect_storage(cluster))
    worker = next(n for n in results if n["hostname"] == "pi03.local")
    assert worker["exports"] == [
        dict(path="/srv/checkpoints", clients="192.168.0.0/24")
    ]
    assert worker["exports_source"] == "showmount"
    assert "offline" in worker["error"]
    assert ["nfsstat", "--mounts"] in calls
