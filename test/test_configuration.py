"""Regression coverage for one canonical file across network changes and consumers."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
import sys
from unittest.mock import Mock

import pytest
import yaml

from optimus import discover
from optimus.cluster import OptimusConfig, WorkerNodeConfig
from optimus.configuration import (
    ConfigStore,
    preferred_address,
    save_data,
    worker_settings,
)


@pytest.fixture
def network(monkeypatch):
    state = {
        "subnet": "192.168.0.0/24",
        "address": "192.168.0.106",
        "interface": "enp4s0",
        "gateway": "192.168.0.254",
    }
    monkeypatch.setattr(discover, "detect_network", lambda interface="": dict(state))
    from optimus import configuration

    monkeypatch.setattr(
        configuration,
        "preferred_address",
        lambda ip, name="": {
            "192.168.0.106": "controller.local",
            "192.168.0.110": "pi02.local",
            "192.168.0.254": "router.local",
        }.get(ip, ip),
    )
    monkeypatch.setattr(
        configuration,
        "resolves",
        lambda name: {"192.168.0.109"} if name == "isaac.local" else set(),
    )

    def scan(**kwargs):
        assert kwargs["subnet"] == state["subnet"]
        return discover.DiscoveryResult(
            subnet=state["subnet"],
            port=45870,
            local_ip=state["address"],
            hosts=[
                discover.DiscoveredHost(
                    ip="192.168.0.110",
                    hostname="pi02.local",
                    verified=True,
                    worker_id="worker-pi02",
                )
            ],
            lan_hosts=[
                {"ip": "192.168.0.110", "hostname": "pi02.local", "optimusd": True}
            ],
        )

    monkeypatch.setattr(discover, "run_discovery", scan)
    return state


def test_generation_uses_current_controller_for_nfs_and_preserves_workers(
    tmp_path, network
):
    path = tmp_path / "config.yaml"
    data = asdict(OptimusConfig())
    data["cluster"]["secret"] = "keep-secret"
    data["discovery"]["subnet"] = "192.168.10.0/24"
    data["dataset"]["nfs_server"] = "192.168.10.127"
    data["hosts"] = [{"ip": "192.168.10.127", "hostname": "isaac.local"}]
    data["workers"] = [
        {"hostname": "pi02.local", "worker_id": "worker-pi02", "enabled": False}
    ]
    save_data(path, data)
    report = ConfigStore(path).generate()
    loaded = OptimusConfig.load(path)
    assert loaded.network.gateway == "192.168.0.254"
    assert loaded.discovery.subnet == "192.168.0.0/24"
    assert loaded.discovery.subnet_override == ""
    assert loaded.controller.hostname == "controller.local"
    assert loaded.dataset.nfs_server == "controller.local"
    assert loaded.cluster.secret == "keep-secret"
    assert (
        loaded.workers[0].hostname == "pi02.local"
        and loaded.workers[0].ip_address == "192.168.0.110"
    )
    assert not loaded.workers[0].enabled
    assert "secret" not in json.dumps(
        {k: v for k, v in report.items() if k != "result"}
    )
    network.update(subnet="10.20.0.0/24", address="10.20.0.5", gateway="10.20.0.200")
    ConfigStore(path).generate()
    assert OptimusConfig.load(path).network.subnet == "10.20.0.0/24"


def test_no_nmap_still_creates_config_and_preserves_existing_workers(
    tmp_path, network, monkeypatch
):
    monkeypatch.setattr(
        discover,
        "run_discovery",
        Mock(side_effect=discover.DiscoveryError("nmap unavailable")),
    )
    path = tmp_path / "config.yaml"
    report = ConfigStore(path).generate()
    loaded = OptimusConfig.load(path)
    assert loaded.cluster.secret and loaded.network.gateway == "192.168.0.254"
    assert "nmap unavailable" in report["warnings"]
    assert path.stat().st_mode & 0o777 == 0o600


def test_one_root_drives_repository_nfs_and_runtime_paths(tmp_path, network):
    from optimus.paths import managed_layout

    path = tmp_path / "config.yaml"
    data = asdict(OptimusConfig())
    data["deployment"]["install_root"] = "/opt/lab-optimus"
    data["dataset"]["worker_nfs_mount"] = "/mnt/old-optimus"
    save_data(path, data)
    report = ConfigStore(path).generate()
    config = OptimusConfig.load(path)
    for section, values in managed_layout("/opt/lab-optimus").items():
        for key, value in values.items():
            assert getattr(getattr(config, section), key) == value
    assert config.repository_directory == "/opt/lab-optimus/repo"
    assert worker_settings(config)["REPO_DIR"] == "/opt/lab-optimus/repo"
    assert worker_settings(config)["DATA_MOUNT"] == "/opt/lab-optimus/datasets"
    assert any("Existing data/mounts were not moved" in w for w in report["warnings"])


def test_no_route_does_not_invent_a_gateway(tmp_path, monkeypatch):
    monkeypatch.setattr(
        discover,
        "detect_network",
        Mock(side_effect=discover.DiscoveryError("No LAN interface")),
    )
    path = tmp_path / "config.yaml"
    report = ConfigStore(path).generate()
    assert OptimusConfig.load(path).network.gateway == ""
    assert report["warnings"] == ["No LAN interface"]


def test_detect_network_uses_real_route_and_skips_vpn_defaults(monkeypatch):
    monkeypatch.setattr(
        discover,
        "_local_interfaces",
        lambda: [
            {"iface": "tailscale0", "cidr": "100.64.0.5/24"},
            {"iface": "eth0", "cidr": "10.4.0.7/23"},
            {"iface": "wlan0", "cidr": "192.168.1.8/24"},
        ],
    )
    monkeypatch.setattr(discover, "_which", lambda name: "/usr/bin/ip")
    monkeypatch.setattr(
        discover,
        "_run",
        lambda *args: SimpleNamespace(
            returncode=0,
            stdout="default via 100.64.0.1 dev tailscale0 metric 1\ndefault via 10.4.1.254 dev eth0 metric 10\ndefault via 192.168.1.254 dev wlan0 metric 20\n",
        ),
    )
    assert discover.detect_network() == {
        "interface": "eth0",
        "address": "10.4.0.7",
        "subnet": "10.4.0.0/23",
        "gateway": "10.4.1.254",
    }
    assert discover.detect_network("wlan0")["gateway"] == "192.168.1.254"


def test_hostnames_only_used_when_they_resolve_to_node(monkeypatch):
    from optimus import configuration

    monkeypatch.setattr(discover, "resolve_hostname", lambda ip: "pi02.local")
    monkeypatch.setattr(configuration, "resolves", lambda name: {"10.0.0.2"})
    assert preferred_address("10.0.0.2") == "pi02.local"
    monkeypatch.setattr(configuration, "resolves", lambda name: {"10.0.0.99"})
    assert preferred_address("10.0.0.2") == "10.0.0.2"


def test_installer_and_nfs_share_the_daemon_configuration(tmp_path):
    config = OptimusConfig()
    config.deployment.install_root = "/opt/lab-worker"
    config.deployment.worker_config = "/etc/lab/config.yaml"
    config.training.worker_checkpoint_directory = "/mnt/shared-checkpoints"
    config.logging.directory = "logs"
    settings = worker_settings(config)
    assert settings["WORKER_CONFIG"] == "/etc/lab/config.yaml"
    assert settings["VENV"] == "/opt/lab-worker/venv"
    assert settings["LOG_DIR"] == "/opt/lab-worker/code/logs"
    assert settings["CKPT_MOUNT"] == "/mnt/shared-checkpoints"
    path = tmp_path / "config.yaml"
    save_data(path, asdict(config))
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            'import sys;from optimus.config_cli import main;sys.argv=["config","--config",sys.argv[1]];main();assert "torch" not in sys.modules',
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr
    assert "WORKER_CONFIG=/etc/lab/config.yaml" in process.stdout


def test_sdk_reload_updates_all_live_consumers(tmp_path):
    from optimus.sdk import Optimus

    config = OptimusConfig()
    config.scheduler.output_directory = str(tmp_path / "runs")
    config.dataset.controller_storage = str(tmp_path / "data")
    path = tmp_path / "config.yaml"
    save_data(path, asdict(config))
    cluster = Optimus(str(path), allow_empty=True)
    try:
        shared = cluster.config
        config.dataset.controller_storage = str(tmp_path / "new-data")
        config.communication.probe_interval = 2
        config.controller.tcp_port = 49000
        config.training.worker_checkpoint_directory = "/mnt/checkpoints"
        save_data(path, asdict(config))
        cluster.reload_workers(str(path))
        assert cluster.config is shared
        assert cluster.discovery_manager.config is shared
        assert cluster.dataset_manager.storage_root == str(tmp_path / "new-data")
        assert cluster.probe_manager.probe_interval == 2
        assert cluster.job_manager.worker_checkpoint_dir == "/mnt/checkpoints"
    finally:
        cluster.close()


def test_backend_startup_does_not_generate_scan_or_probe(
    tmp_path, network, monkeypatch
):
    from optimus.dashboard import app as dashboard
    from fastapi.testclient import TestClient

    path = tmp_path / "config.yaml"
    data = asdict(OptimusConfig())
    data["scheduler"]["output_directory"] = str(tmp_path / "runs")
    data["dataset"]["controller_storage"] = str(tmp_path / "data")
    save_data(path, data)
    monkeypatch.setenv("OPTIMUS_CONFIG", str(path))
    monkeypatch.setattr(dashboard, "cluster_instance", None)
    monkeypatch.setattr(
        "optimus.controller.probing.ProbeManager.start_probing_loop", lambda self: None
    )
    before = path.read_bytes()
    scan = Mock(side_effect=AssertionError("Startup must not scan"))
    monkeypatch.setattr(discover, "run_discovery", scan)
    with TestClient(dashboard.app) as client:
        assert dashboard.cluster_instance is None
        assert client.get("/").status_code == 200
        assert dashboard.cluster_instance is None
        loaded = OptimusConfig.load(path)
        assert loaded.network.gateway == ""
        assert path.read_bytes() == before
        scan.assert_not_called()
        response = client.get("/api/config")
        assert response.status_code == 200
        assert "cluster" not in response.json()
        assert response.json()["worker_api_port"] == 45870
        assert (
            client.get("/api/overview").json()["controller_hostname"]
            == loaded.controller.hostname
        )
    monkeypatch.setattr(dashboard, "cluster_instance", None)


def test_worker_deployment_is_the_same_configuration_not_a_role_rewrite(tmp_path):
    from optimus.provisioning.manager import ProvisioningManager

    config = OptimusConfig()
    config.dataset.nfs_server = "storage.local"
    cluster = SimpleNamespace(config=config, config_path=str(tmp_path / "config.yaml"))
    manager = ProvisioningManager(lambda: cluster)
    assert manager._worker_config("storage.local") == asdict(config)


def test_dashboard_launcher_reads_host_and_port_from_config(tmp_path, monkeypatch):
    from optimus import cli
    import uvicorn

    path = tmp_path / "config.yaml"
    config = OptimusConfig()
    config.controller.dashboard_port = 8097
    save_data(path, asdict(config))
    launch = Mock()
    monkeypatch.setattr(uvicorn, "run", launch)
    with pytest.raises(SystemExit) as result:
        cli.main(["dashboard", "--config", str(path)])
    assert result.value.code == 0
    assert launch.call_args.kwargs["port"] == 8097
    assert launch.call_args.kwargs["host"] == "127.0.0.1"


def test_config_generation_button_reloads_the_backend_without_exposing_secrets(
    tmp_path, network, monkeypatch
):
    from optimus.dashboard import app as dashboard
    from optimus.sdk import Optimus
    from fastapi.testclient import TestClient
    from optimus.provisioning.manager import ProvisioningManager

    path = tmp_path / "config.yaml"
    config = OptimusConfig()
    config.cluster.secret = "never-return-this"
    config.scheduler.output_directory = str(tmp_path / "runs")
    config.dataset.controller_storage = str(tmp_path / "data")
    save_data(path, asdict(config))
    cluster = Optimus(str(path), allow_empty=True)
    monkeypatch.setattr(dashboard, "cluster_instance", cluster)
    # The router closes over this module-level manager; isolate its cluster getter.
    manager = dashboard.provisioning_manager
    monkeypatch.setattr(manager, "get_cluster", lambda: cluster)
    monkeypatch.setattr(discover, "scan_port", lambda *args: [])
    response = TestClient(dashboard.app).post("/api/config/generate")
    assert response.status_code == 200, response.text
    assert response.json()["network"]["gateway"] == "192.168.0.254"
    assert cluster.config.network.subnet == "192.168.0.0/24"
    assert "never-return-this" not in response.text
    cluster.close()


def test_topology_uses_actual_gateway_and_can_discover_a_worker_at_dot_one(monkeypatch):
    from optimus.controller.discovery import NodeDiscoveryManager
    from optimus.protocol.messages import StatusResponse

    monkeypatch.setattr(
        discover,
        "detect_network",
        lambda interface="": dict(
            interface="eth0",
            address="10.0.0.5",
            subnet="10.0.0.0/24",
            gateway="10.0.0.254",
        ),
    )
    manager = NodeDiscoveryManager(OptimusConfig())
    monkeypatch.setattr(
        manager, "scan_subnet", lambda subnet: ["10.0.0.1", "10.0.0.254"]
    )
    monkeypatch.setattr(manager, "resolve_ip_to_hostname", lambda ip: ip)
    verify = Mock(return_value=StatusResponse(worker_id="worker-at-dot-one"))
    monkeypatch.setattr(manager, "verify_worker", verify)
    hosts = {host.ip: host for host in manager.scan_lan_topology()}
    assert hosts["10.0.0.254"].is_gateway
    assert not hosts["10.0.0.1"].is_gateway
    assert hosts["10.0.0.1"].is_optimus_worker
    verify.assert_called_once_with("10.0.0.1", 45870, timeout=1.0)
