"""Onboarding without contacting or modifying real worker machines."""

import io
import json
import tarfile
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import paramiko
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from optimus.cluster import OptimusConfig
from optimus.dashboard.onboarding import ProvisionRequest, create_router
from optimus.provisioning import manager as module
from optimus.provisioning.manager import (
    OnboardingError,
    ProvisioningManager,
    STEPS,
    fingerprint,
)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "preferred_address", lambda ip, name="": ip)
    config = OptimusConfig()
    config.cluster.secret = "cluster-secret"
    config.dataset.nfs_server = "isaac.local"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(asdict(config)))
    cluster = SimpleNamespace(config=config, config_path=str(path))

    def reload(path):
        cluster.config = OptimusConfig.load(path)

    cluster.reload_workers = Mock(side_effect=reload)
    manager = ProvisioningManager(lambda: cluster, state_dir=tmp_path / "trust")
    manager.candidates = {
        "10.0.0.2": dict(
            ip="10.0.0.2", hostname="pi02", selectable=True, ssh_available=True
        )
    }
    manager.scanned_at = time.time()
    manager.subnet = "10.0.0.0/24"
    manager.local_ip = "10.0.0.1"
    return manager, cluster


@pytest.fixture
def key():
    return paramiko.RSAKey.generate(2048)


def request(key, **overrides):
    data = dict(
        username="pi",
        password="login-password",
        storage_server="isaac.local",
        nodes=[dict(ip="10.0.0.2", fingerprint=fingerprint(key), trust=True)],
    )
    data.update(overrides)
    return ProvisionRequest(**data)


def inspect(manager, key, monkeypatch):
    monkeypatch.setattr(module, "inspect_host", lambda ip: key)
    return manager.inspect(["10.0.0.2"])


def test_scan_discovers_fresh_ssh_nodes_without_registering(setup, monkeypatch):
    manager, cluster = setup
    result = module.discover.DiscoveryResult(
        subnet="10.0.0.0/24",
        port=45870,
        local_ip="10.0.0.1",
        lan_hosts=[
            {"ip": "10.0.0.2", "hostname": "pi02"},
            {"ip": "10.0.0.1", "hostname": "controller"},
        ],
    )
    monkeypatch.setattr(module.discover, "run_discovery", lambda **kwargs: result)
    monkeypatch.setattr(
        module.discover, "scan_port", lambda *args: ["10.0.0.1", "10.0.0.2"]
    )
    monkeypatch.setattr(
        module.discover,
        "_local_interfaces",
        lambda: [{"iface": "eth0", "cidr": "10.0.0.1/24"}],
    )
    data = manager.scan()
    assert next(h for h in data["hosts"] if h["ip"] == "10.0.0.2")["selectable"]
    assert not next(h for h in data["hosts"] if h["ip"] == "10.0.0.1")["selectable"]
    assert not cluster.config.workers
    cluster.reload_workers.assert_not_called()


def test_host_fingerprints_unknown_known_changed(setup, key, monkeypatch):
    manager, _ = setup
    assert inspect(manager, key, monkeypatch)["hosts"][0]["trust"] == "unknown"
    manager._remember("10.0.0.2", key)
    assert inspect(manager, key, monkeypatch)["hosts"][0]["trust"] == "known"
    assert (
        inspect(manager, paramiko.RSAKey.generate(2048), monkeypatch)["hosts"][0][
            "trust"
        ]
        == "changed"
    )


def test_provision_requires_selection_trust_and_current_fingerprint(
    setup, key, monkeypatch
):
    manager, _ = setup
    with pytest.raises(OnboardingError, match="latest LAN scan"):
        manager.selected(["127.0.0.1"])
    with pytest.raises(OnboardingError, match="Inspect"):
        manager.start(request(key))
    inspect(manager, key, monkeypatch)
    body = request(key)
    body.nodes[0].trust = False
    with pytest.raises(OnboardingError, match="Accept"):
        manager.start(body)
    body.nodes[0].trust = True
    body.nodes[0].fingerprint = "SHA256:wrong"
    with pytest.raises(OnboardingError, match="fingerprint"):
        manager.start(body)
    manager.scanned_at = 0
    with pytest.raises(OnboardingError, match="expired"):
        manager.selected(["10.0.0.2"])


def test_changed_host_never_receives_password(setup, key, monkeypatch):
    manager, _ = setup
    manager._remember("10.0.0.2", paramiko.RSAKey.generate(2048))
    inspect(manager, key, monkeypatch)
    manager.connection_factory = Mock()
    with pytest.raises(OnboardingError, match="changed"):
        manager.start(request(key))
    manager.connection_factory.assert_not_called()


def fake_connection(key, fail=None):
    connection = Mock()
    connection.transport.get_remote_server_key.return_value = key

    def run(command, **kwargs):
        if command == module.PREFLIGHT:
            return SimpleNamespace(
                stdout=json.dumps(
                    {"hostname": "pi02", "architecture": "aarch64", "python": "3.11.2"}
                )
            )
        if command.startswith("pgrep"):
            return SimpleNamespace(ok=False)
        if command.startswith("mktemp"):
            return SimpleNamespace(stdout="/tmp/optimus-setup-AbCd1234\n")
        return SimpleNamespace(stdout="", ok=True)

    def sudo(command, **kwargs):
        if fail and "--stage " + fail in command:
            raise RuntimeError("unexpected failure login-password cluster-secret")

    connection.run.side_effect = run
    connection.sudo.side_effect = sudo
    return connection


def run_operation(manager, key, monkeypatch, fail=None):
    inspect(manager, key, monkeypatch)
    connection = fake_connection(key, fail)
    manager.connection_factory = Mock(return_value=connection)
    monkeypatch.setattr(
        module, "build_bundle", lambda path: path.write_bytes(b"bundle")
    )
    manager._verify = Mock()
    body = request(key)
    data = manager.start(body)
    deadline = time.time() + 5
    while manager.active and time.time() < deadline:
        time.sleep(0.01)
    assert not manager.active
    return manager.operation(data["id"]), connection, body


def test_full_flow_registers_only_verified_worker_and_clears_credentials(
    setup, key, monkeypatch
):
    manager, cluster = setup
    data, connection, body = run_operation(manager, key, monkeypatch)
    assert data["status"] == "completed"
    assert data["nodes"][0]["status"] == "ready"
    assert all(v == "completed" for v in data["nodes"][0]["steps"].values())
    assert cluster.config.workers[0].hostname == "10.0.0.2"
    assert cluster.config.dataset.nfs_server == "isaac.local"
    manager._verify.assert_called_once()
    assert body.password is None and body.sudo_password is None
    assert "login-password" not in json.dumps(data)
    assert "cluster-secret" not in json.dumps(data)
    import shlex

    verification = next(
        shlex.split(c.args[0])
        for c in connection.run.call_args_list
        if "from optimus.provisioning.cpu import verify_cpu_build" in c.args[0]
    )
    assert verification[:2] == [cluster.config.worker_venv + "/bin/python", "-c"]
    connection.close.assert_called_once()
    assert any(
        "rm -rf -- /tmp/optimus-setup-" in c.args[0]
        for c in connection.sudo.call_args_list
    )


def test_backend_restart_cannot_start_over_an_existing_remote_installer(
    setup, key, monkeypatch
):
    manager, _ = setup
    inspect(manager, key, monkeypatch)
    connection = fake_connection(key)

    def sudo(command, **kwargs):
        if command == module.INSTALLER_GUARD:
            raise RuntimeError(
                "Another Optimus installer is still running on this node"
            )

    connection.sudo.side_effect = sudo
    manager.connection_factory = Mock(return_value=connection)
    monkeypatch.setattr(module, "build_bundle", lambda p: p.write_bytes(b"bundle"))
    result = manager.start(request(key))
    deadline = time.time() + 3
    while manager.active and time.time() < deadline:
        time.sleep(0.01)
    assert not manager.active
    node = manager.operation(result["id"])["nodes"][0]
    assert node["steps"]["preflight"] == "failed"
    assert "Another Optimus installer" in node["error"]
    assert not any("--stage " in c.args[0] for c in connection.sudo.call_args_list)


def test_storage_failure_never_registers_and_is_retryable(setup, key, monkeypatch):
    manager, cluster = setup
    data, connection, body = run_operation(manager, key, monkeypatch, fail="storage")
    assert data["status"] == "failed"
    assert data["nodes"][0]["steps"]["storage"] == "failed"
    assert data["nodes"][0]["steps"]["daemon"] == "pending"
    assert not cluster.config.workers
    manager._verify.assert_not_called()
    assert "login-password" not in json.dumps(data)
    assert body.password is None
    retried, _, _ = run_operation(manager, key, monkeypatch)
    assert retried["status"] == "completed"


def prepare_maintenance(manager, cluster, key, monkeypatch, action="uninstall"):
    from optimus.cluster import WorkerNodeConfig
    from optimus.dashboard.onboarding import MaintenanceRequest

    cluster.config.workers = [
        WorkerNodeConfig(hostname="pi02.local", ip_address="10.0.0.2")
    ]
    Path(cluster.config_path).write_text(yaml.safe_dump(asdict(cluster.config)))
    monkeypatch.setattr(
        module.discover, "_local_interfaces", lambda: [dict(cidr="10.0.0.1/24")]
    )
    monkeypatch.setattr(module.socket, "gethostbyname", lambda name: "10.0.0.2")
    monkeypatch.setattr(module, "inspect_host", lambda ip: key)
    plan = manager.plan_maintenance(action, [])
    body = MaintenanceRequest(
        **request(key).model_dump(),
        action=action,
        approval_token=plan["approval_token"],
        confirmation=plan["confirmation"],
    )
    return plan, body


def test_maintenance_requires_exact_one_time_approval(setup, key, monkeypatch):
    manager, cluster = setup
    plan, body = prepare_maintenance(manager, cluster, key, monkeypatch)
    manager.connection_factory = Mock()
    body.confirmation = "yes"
    with pytest.raises(OnboardingError, match="typed approval"):
        manager.start_maintenance(body)
    manager.connection_factory.assert_not_called()
    body.confirmation = plan["confirmation"]
    body.nodes[0].ip = "10.0.0.3"
    with pytest.raises(OnboardingError, match="target nodes"):
        manager.start_maintenance(body)
    manager.connection_factory.assert_not_called()
    body.nodes[0].ip = "10.0.0.2"
    cluster.config.deployment.install_root = "/opt/another-optimus"
    with pytest.raises(OnboardingError, match="Configuration changed"):
        manager.start_maintenance(body)


def test_uninstall_removes_worker_registration_only_after_cleanup(
    setup, key, monkeypatch
):
    manager, cluster = setup
    _, body = prepare_maintenance(manager, cluster, key, monkeypatch)
    connection = fake_connection(key)
    manager.connection_factory = Mock(return_value=connection)
    monkeypatch.setattr(module, "build_bundle", lambda p: p.write_bytes(b"bundle"))
    manager._verify = Mock()
    result = manager.start_maintenance(body)
    deadline = time.time() + 3
    while manager.active and time.time() < deadline:
        time.sleep(0.01)
    assert not manager.active
    operation = manager.operation(result["id"])
    assert operation["status"] == "completed"
    assert operation["action"] == "uninstall"
    assert not cluster.config.workers
    commands = [c.args[0] for c in connection.sudo.call_args_list]
    assert any("--stage uninstall" in c for c in commands)
    assert not any("--stage dependencies" in c for c in commands)
    assert not any(
        "optimus.provisioning.resources" in c.args[0]
        for c in connection.run.call_args_list
    )
    manager._verify.assert_not_called()
    with pytest.raises(OnboardingError, match="expired"):
        manager.start_maintenance(body)


def test_reinitialize_runs_cleanup_then_complete_install(setup, key, monkeypatch):
    manager, cluster = setup
    _, body = prepare_maintenance(
        manager, cluster, key, monkeypatch, action="reinitialize"
    )
    connection = fake_connection(key)
    manager.connection_factory = Mock(return_value=connection)
    monkeypatch.setattr(module, "build_bundle", lambda p: p.write_bytes(b"bundle"))
    manager._verify = Mock()
    result = manager.start_maintenance(body)
    deadline = time.time() + 3
    while manager.active and time.time() < deadline:
        time.sleep(0.01)
    assert not manager.active
    operation = manager.operation(result["id"])
    assert operation["status"] == "completed"
    assert all(s == "completed" for s in operation["nodes"][0]["steps"].values())
    commands = [c.args[0] for c in connection.sudo.call_args_list]
    stages = [
        next(
            stage
            for stage in (
                "reinitialize",
                "dependencies",
                "repository",
                "storage",
                "daemon",
            )
            if "--stage " + stage in c
        )
        for c in commands
        if "--stage " in c
    ]
    assert stages == ["reinitialize", "repository", "dependencies", "storage", "daemon"]
    timeline = [c.args[0] for c in connection.mock_calls if c[0] in ("run", "sudo")]
    cleanup_index = next(
        i for i, c in enumerate(timeline) if "--stage reinitialize" in c
    )
    resources_index = next(
        i for i, c in enumerate(timeline) if "optimus.provisioning.resources" in c
    )
    repository_index = next(
        i for i, c in enumerate(timeline) if "--stage repository" in c
    )
    assert cleanup_index < resources_index < repository_index


def test_dependency_failure_exposes_exact_error_redacts_and_recovers(
    setup, key, monkeypatch
):
    manager, _ = setup
    data, connection, _ = run_operation(manager, key, monkeypatch, fail="dependencies")
    node = data["nodes"][0]
    assert "RuntimeError: unexpected failure" in node["error"]
    assert "[redacted]" in node["error"]
    assert "Dependency installation failed. Check" not in node["error"]
    assert any(
        c.args[0] == "systemctl start optimusd.service"
        for c in connection.sudo.call_args_list
    )
    recorded = manager.log_path(data["id"], node["ip"]).read_text()
    assert "unexpected failure" in recorded
    assert "login-password" not in recorded and "cluster-secret" not in recorded


def test_package_output_is_visible_before_remote_command_finishes(
    setup, key, monkeypatch
):
    import threading

    manager, _ = setup
    inspect(manager, key, monkeypatch)
    connection = fake_connection(key)
    running, finish = threading.Event(), threading.Event()

    def sudo(command, **kwargs):
        if "--stage dependencies" in command:
            assert kwargs["hide"] is False
            kwargs["out_stream"].write("Collecting torch\n")
            kwargs["err_stream"].write("login-pass")
            kwargs["err_stream"].write("word\n")
            running.set()
            finish.wait(5)

    connection.sudo.side_effect = sudo
    manager.connection_factory = Mock(return_value=connection)
    monkeypatch.setattr(module, "build_bundle", lambda p: p.write_bytes(b"bundle"))
    manager._verify = Mock()
    data = manager.start(request(key))
    try:
        assert running.wait(3)
        node = manager.operation(data["id"])["nodes"][0]
        assert node["steps"]["dependencies"] == "running"
        assert "Collecting torch" in node["log_text"]
        assert "login-password" not in node["log_text"]
        assert "[redacted]" in node["log_text"]
    finally:
        finish.set()
    deadline = time.time() + 3
    while manager.active and time.time() < deadline:
        time.sleep(0.01)
    assert not manager.active


def test_stop_interrupts_only_selected_node_and_skips_registration(
    setup, key, monkeypatch
):
    import threading

    manager, cluster = setup
    inspect(manager, key, monkeypatch)
    connection = fake_connection(key)
    running, interrupted = threading.Event(), threading.Event()

    def sudo(command, **kwargs):
        if "--stage dependencies" in command:
            assert "optimus.provisioning.interrupt run" in command
            running.set()
            assert interrupted.wait(5)
            raise RuntimeError("remote installer exited 130")
        if "optimus.provisioning.interrupt signal" in command:
            kwargs["out_stream"].write(
                "Sent SIGINT (Ctrl+C) to installer process group.\n"
            )
            interrupted.set()

    connection.sudo.side_effect = sudo
    manager.connection_factory = Mock(return_value=connection)
    monkeypatch.setattr(module, "build_bundle", lambda p: p.write_bytes(b"bundle"))
    manager._verify = Mock()
    data = manager.start(request(key))
    try:
        assert running.wait(3)
        with pytest.raises(OnboardingError, match="Unknown"):
            manager.stop_node(data["id"], "10.0.0.99")
        assert not interrupted.is_set()
        manager.stop_node(data["id"], "10.0.0.2")
    finally:
        interrupted.set()
    deadline = time.time() + 3
    while manager.active and time.time() < deadline:
        time.sleep(0.01)
    assert not manager.active
    result = manager.operation(data["id"])
    node = result["nodes"][0]
    assert result["status"] == node["status"] == "cancelled"
    assert node["steps"]["dependencies"] == "cancelled"
    assert node["steps"]["daemon"] == node["steps"]["register"] == "skipped"
    assert "Sent SIGINT" in node["log_text"]
    assert not cluster.config.workers
    manager._verify.assert_not_called()
    signal_count = sum(
        "interrupt signal" in c.args[0] for c in connection.sudo.call_args_list
    )
    assert manager.stop_node(data["id"], "10.0.0.2")["status"] == "cancelled"
    assert (
        sum("interrupt signal" in c.args[0] for c in connection.sudo.call_args_list)
        == signal_count
    )


def test_stop_endpoint_requires_local_same_origin_client():
    manager = Mock()
    manager.stop_node.return_value = dict(status="stopping")
    app = FastAPI()
    app.include_router(create_router(manager))
    route = "/api/onboarding/operations/op/nodes/10.0.0.2/stop"
    local = TestClient(app, client=("127.0.0.1", 1234), base_url="http://localhost")
    assert (
        local.post(route, headers={"Origin": "https://evil.example"}).status_code == 403
    )
    lan = TestClient(app, client=("192.0.2.4", 1234), base_url="http://localhost")
    assert lan.post(route).status_code == 403
    manager.stop_node.assert_not_called()
    assert local.post(route).status_code == 202
    manager.stop_node.assert_called_once_with("op", "10.0.0.2")


def test_stopping_queued_node_leaves_other_nodes_untouched(setup):
    import threading

    manager, _ = setup
    manager.operations["queued"] = dict(
        status="running",
        nodes=[
            dict(ip=ip, status="pending", steps={s: "pending" for s in STEPS})
            for ip in ("10.0.0.2", "10.0.0.3")
        ],
    )
    for ip in ("10.0.0.2", "10.0.0.3"):
        manager.controls[("queued", ip)] = dict(cancel=threading.Event())
    result = manager.stop_node("queued", "10.0.0.2")
    assert result["status"] == "stopping"
    assert manager.controls[("queued", "10.0.0.2")]["cancel"].is_set()
    assert not manager.controls[("queued", "10.0.0.3")]["cancel"].is_set()
    assert manager.operation("queued")["nodes"][1]["status"] == "pending"


def test_fabric_connection_rejects_unknown_or_changed_keys(key):
    connection = module.make_connection("192.0.2.4", "pi", "password", "sudo", key)
    assert isinstance(connection.client._policy, paramiko.RejectPolicy)
    assert connection.client.get_host_keys().check("192.0.2.4", key)
    assert not connection.forward_agent


def test_bundle_excludes_repo_secrets_and_ships_installer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("password=secret")
    (tmp_path / "config.yaml").write_text("secret: test")
    (tmp_path / "worker-code").mkdir()
    (tmp_path / "worker-code/model.py").write_text("def build(): pass")
    (tmp_path / "worker-code/secret.env").write_text("secret")
    destination = tmp_path / "worker.tar.gz"
    module.build_bundle(destination)
    with tarfile.open(destination) as archive:
        names = archive.getnames()
    assert "src/optimus/provisioning/installer.sh" in names
    assert "code/model.py" in names
    assert not any(
        n.endswith(".env") or n.endswith("config.yaml") or ".venv" in n for n in names
    )


def test_api_rejects_cross_origin_and_lan_password_submission(setup, key, monkeypatch):
    manager, _ = setup
    app = FastAPI()
    app.include_router(create_router(manager))
    client = TestClient(app)
    assert (
        client.post(
            "/api/onboarding/inspect",
            json={"ips": ["10.0.0.2"]},
            headers={"Origin": "https://evil.example"},
        ).status_code
        == 403
    )
    payload = request(key).model_dump(mode="json")
    payload["password"] = "password"
    lan = TestClient(app, base_url="http://192.0.2.1:8080")
    assert lan.post("/api/onboarding/provision", json=payload).status_code == 403
    assert client.get("/api/onboarding/operations/missing").status_code == 404


def test_registration_preserves_existing_workers(setup):
    manager, cluster = setup
    data = yaml.safe_load(Path(cluster.config_path).read_text())
    data["workers"] = [{"hostname": "old.local"}]
    Path(cluster.config_path).write_text(yaml.safe_dump(data))
    cluster.reload_workers(cluster.config_path)
    manager._register("10.0.0.2", "isaac.local")
    assert {w.hostname for w in cluster.config.workers} == {"old.local", "10.0.0.2"}


def test_storage_reconciliation_is_idempotent_and_preserves_other_mounts(
    tmp_path, monkeypatch
):
    import os, pwd
    from optimus.provisioning import worker_setup

    account = pwd.getpwuid(os.getuid())
    fstab = tmp_path / "fstab"
    fstab.write_text("# keep\n/dev/root / ext4 defaults 0 1\n")
    dataset = tmp_path / "data"
    checkpoints = tmp_path / "checkpoints"
    config = asdict(OptimusConfig())
    config["dataset"].update(nfs_server="isaac.local", worker_nfs_mount=str(dataset))
    config["training"]["checkpoint_directory"] = str(checkpoints)
    config["cache"].update(
        directory=str(tmp_path / "cache"), database=str(tmp_path / "cache/cache.db")
    )
    config["logging"]["directory"] = str(tmp_path / "logs")
    active = {}

    def run(command, **kwargs):
        if command[0] == "findmnt":
            source = active.get(command[3])
            return SimpleNamespace(returncode=0 if source else 1, stdout=(source or ""))
        if command[0] == "mountpoint":
            return SimpleNamespace(returncode=0 if command[2] in active else 1)
        if command[:2] == ["timeout", "45"]:
            target = command[-1]
            active[target] = "isaac.local:" + (
                config["dataset"]["nfs_export"]
                if target == str(dataset)
                else config["training"]["checkpoint_nfs_export"]
            )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker_setup.subprocess, "run", run)
    monkeypatch.setattr(
        worker_setup.subprocess, "check_output", lambda *args, **kwargs: "nfs4\n"
    )
    worker_setup.configure_storage(config, account.pw_name, fstab)
    first = fstab.read_text()
    worker_setup.configure_storage(config, account.pw_name, fstab)
    assert fstab.read_text() == first
    assert first.count("# BEGIN OPTIMUS") == 1
    assert "/dev/root / ext4 defaults 0 1" in first
    assert "rw,hard,_netdev,nofail" in first
    active[str(dataset)] = "other.local:/dataset"
    with pytest.raises(SystemExit, match="refusing to replace"):
        worker_setup.configure_storage(config, account.pw_name, fstab)
    assert fstab.read_text() == first


def test_storage_refuses_to_hide_local_files(tmp_path, monkeypatch):
    import os, pwd
    from optimus.provisioning import worker_setup

    config = asdict(OptimusConfig())
    data = tmp_path / "data"
    data.mkdir()
    (data / "existing").write_text("preserve me")
    config["dataset"].update(nfs_server="isaac.local", worker_nfs_mount=str(data))
    config["training"]["checkpoint_directory"] = str(tmp_path / "checkpoints")
    config["cache"].update(
        directory=str(tmp_path / "cache"), database=str(tmp_path / "cache/cache.db")
    )
    config["logging"]["directory"] = str(tmp_path / "logs")
    fstab = tmp_path / "fstab"
    fstab.write_text("# untouched\n")
    monkeypatch.setattr(
        worker_setup.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout=""),
    )
    with pytest.raises(SystemExit, match="contains local files"):
        worker_setup.configure_storage(config, pwd.getpwuid(os.getuid()).pw_name, fstab)
    assert fstab.read_text() == "# untouched\n"


def test_invalid_request_does_not_echo_credentials(setup):
    manager, _ = setup
    app = FastAPI()
    app.include_router(create_router(manager))
    response = TestClient(app).post(
        "/api/onboarding/provision", json={"password": "do-not-echo-me"}
    )
    assert response.status_code == 422
    assert "do-not-echo-me" not in response.text


def test_daemon_uses_configured_dataset_and_log_paths(tmp_path):
    from optimus.worker.optimusd import OptimusDaemon

    config = OptimusConfig()
    config.cache.directory = str(tmp_path / "cache")
    config.logging.directory = str(tmp_path / "logs")
    config.dataset.worker_nfs_mount = "/mnt/custom-origin"
    daemon = OptimusDaemon("worker-test", "pi-test", config=config)
    assert daemon.server.executor.dataset_root == "/mnt/custom-origin"
    assert daemon.server.executor.logs_dir == str(tmp_path / "logs")


def test_resume_translates_controller_checkpoint_path_for_workers(
    tmp_path, monkeypatch
):
    from optimus.controller import job_manager as jobs

    scheduler = Mock()
    scheduler.schedule.return_value = SimpleNamespace(
        selected_nodes=[
            SimpleNamespace(hostname="pi02", port=45870, rank=0, cache_locality=0)
        ]
    )
    launcher = Mock()
    manager = jobs.JobManager(
        scheduler,
        launcher,
        Mock(),
        Mock(),
        checkpoint_base_dir=str(tmp_path / "mounted"),
        worker_checkpoint_dir="/srv/checkpoints",
        runs_dir=str(tmp_path / "runs"),
    )
    latest = str(tmp_path / "mounted" / "job1" / "checkpoint-2")
    monkeypatch.setattr(
        jobs,
        "CheckpointManager",
        lambda **kwargs: SimpleNamespace(get_latest_checkpoint_dir=lambda: latest),
    )
    monkeypatch.setattr(manager, "_monitor_job_execution", lambda **kwargs: True)
    monkeypatch.setattr(manager, "_finalize_completed_job", lambda *args: None)
    manager.run_training_job(
        "job1", SimpleNamespace(dataset_id="data", version="v1"), max_restarts=0
    )
    assert launcher.launch.call_args.kwargs["checkpoint_dir"] == "/srv/checkpoints"
    assert (
        launcher.launch.call_args.kwargs["resume_checkpoint_path"]
        == "/srv/checkpoints/job1/checkpoint-2"
    )


def test_provision_requires_local_client_even_when_using_ssh_keys(setup, monkeypatch):
    manager, _ = setup
    app = FastAPI()
    app.include_router(create_router(manager))
    payload = {
        "username": "pi",
        "nodes": [{"ip": "10.0.0.2", "fingerprint": "SHA256:test-key", "trust": True}],
    }
    manager.start = Mock(return_value={"id": "safe-local-operation"})
    remote = TestClient(app, base_url="http://localhost", client=("192.0.2.10", 50000))
    assert remote.post("/api/onboarding/provision", json=payload).status_code == 403
    manager.start.assert_not_called()
    local = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))
    assert local.post("/api/onboarding/provision", json=payload).status_code == 202
    manager.start.assert_called_once()


def test_reenrollment_does_not_duplicate_hostname_and_ip(setup):
    manager, cluster = setup
    data = yaml.safe_load(Path(cluster.config_path).read_text())
    data["workers"] = [{"hostname": "pi02.local"}, {"hostname": "unrelated.local"}]
    Path(cluster.config_path).write_text(yaml.safe_dump(data))
    cluster.reload_workers(cluster.config_path)
    manager._register("10.0.0.2", "isaac.local", aliases=["pi02"])
    assert {worker.hostname for worker in cluster.config.workers} == {
        "10.0.0.2",
        "unrelated.local",
    }
