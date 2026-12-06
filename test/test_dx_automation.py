"""Developer-experience automation: code shipping, self-healing mounts, preflight,
controller preparation, cluster invites, and worker take-over."""

import base64
import hashlib
import io
import json
import socket
import sys
import tarfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from optimus.cluster import OptimusConfig, WorkerNodeConfig


# --------------------------------------------------------------- code bundles
def _project(tmp_path, monkeypatch, name="proj"):
    root = tmp_path / name
    (root / "mypkg").mkdir(parents=True)
    (root / "mypkg" / "__init__.py").write_text("")
    (root / "mypkg" / "models.py").write_text("def build_model():\n    return 'v1'\n")
    (root / "helpers.py").write_text("X = 1\n")
    (root / "train.py").write_text("print('script')\n")
    (root / ".venv").mkdir()
    (root / ".venv" / "junk.py").write_text("")
    (root / "data").mkdir()
    (root / "data" / "big.bin").write_bytes(b"0" * 1000)
    monkeypatch.syspath_prepend(str(root))
    for mod in [m for m in sys.modules if m == "mypkg" or m.startswith("mypkg.")]:
        monkeypatch.delitem(sys.modules, mod)
    return root


def test_code_bundle_ships_local_sources_only(tmp_path, monkeypatch):
    from optimus.training.code_bundle import build_code_bundle

    _project(tmp_path, monkeypatch)
    bundle = build_code_bundle(["mypkg.models:build_model", "torchvision.models:resnet18", None])
    assert bundle is not None
    assert bundle.files == ["helpers.py", "mypkg/__init__.py", "mypkg/models.py", "train.py"]
    assert bundle.digest == hashlib.sha256(bundle.archive).hexdigest()
    # Deterministic: same sources, same digest (workers reuse their copy).
    assert build_code_bundle(["mypkg.models:build_model"]).digest == bundle.digest


def test_code_bundle_digest_changes_with_code(tmp_path, monkeypatch):
    from optimus.training.code_bundle import build_code_bundle

    root = _project(tmp_path, monkeypatch)
    first = build_code_bundle(["mypkg.models:build_model"]).digest
    (root / "mypkg" / "models.py").write_text("def build_model():\n    return 'v2'\n")
    assert build_code_bundle(["mypkg.models:build_model"]).digest != first


def test_installed_packages_are_not_shipped():
    from optimus.training.code_bundle import build_code_bundle

    assert build_code_bundle(["optimus.training.factories:mlp", "torchvision.models:resnet18"]) is None


def test_install_code_bundle_verifies_and_rejects_unsafe(tmp_path, monkeypatch):
    from optimus.training.code_bundle import CodeBundleError, build_code_bundle, install_code_bundle

    _project(tmp_path, monkeypatch)
    bundle = build_code_bundle(["mypkg.models:build_model"])
    target = install_code_bundle(bundle.archive, bundle.digest, str(tmp_path / "code"))
    assert (target / "mypkg" / "models.py").read_text().startswith("def build_model")
    with pytest.raises(CodeBundleError, match="mismatch"):
        install_code_bundle(bundle.archive, "0" * 64, str(tmp_path / "code"))
    evil = io.BytesIO()
    with tarfile.open(fileobj=evil, mode="w:gz") as tar:
        info = tarfile.TarInfo("../escape.py")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    data = evil.getvalue()
    with pytest.raises(CodeBundleError, match="unsafe"):
        install_code_bundle(data, hashlib.sha256(data).hexdigest(), str(tmp_path / "code2"))


def test_code_bundle_upload_roundtrip_and_job_runs_from_bundle(tmp_path, monkeypatch):
    """Controller -> real optimusd REST server -> executor launches in the bundle dir."""
    from optimus.controller.communication import WorkerClient
    from optimus.protocol.messages import JobSubmit
    from optimus.training.code_bundle import build_code_bundle
    from optimus.worker.server import WorkerServer

    _project(tmp_path, monkeypatch)
    bundle = build_code_bundle(["mypkg.models:build_model"])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = WorkerServer(
        worker_id="w", hostname="127.0.0.1", port=port, cluster_secret="k",
        cache_dir=str(tmp_path / "cache"), logs_dir=str(tmp_path / "logs"),
        max_message_size=4 * 1024 * 1024,
    )
    launched = {}

    class FakeProc:
        pid = 4242

        def wait(self):
            return 0

        def poll(self):
            return 0

    def fake_popen(cmd, **kwargs):
        launched.update(kwargs)
        return FakeProc()

    from optimus.worker import executor as executor_module

    monkeypatch.setattr(executor_module.subprocess, "Popen", fake_popen)
    server.start()
    try:
        client = WorkerClient("127.0.0.1", port, cluster_secret="k", max_message_size=4 * 1024 * 1024)
        assert client.ensure_code_bundle(bundle) is True
        assert client.ensure_code_bundle(bundle) is False  # cached by digest
        args = {"code_bundle": bundle.describe()}
        resp = client.submit_job(JobSubmit(job_id="j1", rank=0, world_size=1,
                                           training_args_json=json.dumps(args)))
        assert resp.accepted
        code_dir = Path(tmp_path / "cache" / "code" / bundle.digest)
        assert launched["cwd"] == str(code_dir)
        assert launched["env"]["PYTHONPATH"].split(":")[0] == str(code_dir)
        assert launched["env"]["OPTIMUS_CODE_BUNDLE"] == bundle.digest
        # A job referencing code that never arrived is rejected with a reason.
        server.executor.current_job = None
        missing = {"code_bundle": {"digest": "a" * 64}}
        resp = client.submit_job(JobSubmit(job_id="j2", rank=0, world_size=1,
                                           training_args_json=json.dumps(missing)))
        assert not resp.accepted and "not uploaded" in resp.rejection_reason
        # /v1/storage advertises the capability preflight looks for.
        _, storage = client.request("GET", "/v1/storage")
        assert "code_bundle" in storage["features"]
        # Public identity works without the secret.
        anon = WorkerClient("127.0.0.1", port)
        _, ident = anon.request("GET", "/v1/identity")
        assert ident["worker_id"] == "w"
    finally:
        server.stop()


def test_outdated_daemon_error_is_actionable():
    from optimus.controller.communication import WorkerClient, WorkerRequestError

    class Old(WorkerClient):
        def request(self, method, path, **kwargs):
            raise WorkerRequestError(404, "NOT_FOUND", "No route")

    with pytest.raises(WorkerRequestError, match="Sync Code") as info:
        Old("pi02.local", 1).ensure_code_bundle(SimpleNamespace(digest="a" * 64, archive=b""))
    assert info.value.error_code == "OUTDATED_DAEMON"


# ------------------------------------------------------------ mount health
def _monitor(**overrides):
    from optimus.worker.mount_health import MountMonitor

    defaults = dict(
        mounts=["/opt/optimus/datasets", "/opt/optimus/checkpoints"],
        nfs_server="ctl.local",
        prober=lambda path, timeout: None,
        resolver=lambda host: ["192.168.0.117"],
        mount_table=lambda: {
            "/opt/optimus/datasets": {"source": "ctl.local:/d", "options": "ro,addr=192.168.0.114"},
            "/opt/optimus/checkpoints": {"source": "ctl.local:/c", "options": "rw,addr=192.168.0.117"},
        },
    )
    defaults.update(overrides)
    return MountMonitor(**defaults)


def test_mount_monitor_detects_mount_pinned_to_old_ip():
    snapshot = _monitor().check()
    by_path = {m["path"]: m for m in snapshot["mounts"]}
    assert by_path["/opt/optimus/datasets"]["stale"] is True
    assert "pinned to 192.168.0.114" in by_path["/opt/optimus/datasets"]["error"]
    assert by_path["/opt/optimus/checkpoints"]["ok"] is True


def test_mount_monitor_reports_unresponsive_mount():
    monitor = _monitor(
        prober=lambda path, timeout: "not responding after 5s" if "check" in path else None,
        mount_table=lambda: {},
    )
    snapshot = monitor.check()
    assert not monitor.healthy(snapshot)


def test_heal_runs_root_helper_and_rechecks():
    calls = []
    table = {"/opt/optimus/datasets": {"source": "ctl.local:/d", "options": "addr=192.168.0.114"}}

    def runner(cmd, **kwargs):
        calls.append(cmd)
        table["/opt/optimus/datasets"]["options"] = "addr=192.168.0.117"
        return SimpleNamespace(returncode=0, stdout="remounted", stderr="")

    monitor = _monitor(runner=runner, mount_table=lambda: table, mounts=["/opt/optimus/datasets"])
    result = monitor.heal("test")
    assert calls == [["sudo", "-n", "/usr/local/sbin/optimus-remount"]]
    assert result["ok"] is True


def test_storage_problem_fails_fast_and_triggers_heal(monkeypatch):
    monitor = _monitor(prober=lambda path, timeout: "not responding after 2s")
    triggered = []
    monkeypatch.setattr(monitor, "_heal_in_background", lambda reason: triggered.append(reason))
    problem = monitor.storage_problem(["/opt/optimus/datasets"])
    assert "not responding" in problem and "remounting it automatically" in problem
    assert triggered
    assert _monitor().storage_problem(["/opt/optimus/datasets"]) == ""


def test_executor_rejects_job_when_storage_is_dead(tmp_path):
    from optimus.protocol.messages import JobSubmit
    from optimus.worker.executor import TrainingExecutor

    executor = TrainingExecutor(logs_dir=str(tmp_path / "logs"), dataset_root="/opt/optimus/datasets")
    executor.storage_check = lambda paths: "Shared storage is not usable"
    resp = executor.submit_job(JobSubmit(job_id="j", rank=0, world_size=1))
    assert not resp.accepted and "not usable" in resp.rejection_reason


def test_probe_path_times_out_instead_of_hanging(monkeypatch):
    import subprocess
    from optimus.worker import mount_health

    class Hung:
        def communicate(self, timeout):
            raise subprocess.TimeoutExpired("stat", timeout)

        def kill(self):
            pass

        def wait(self):
            return -9

    monkeypatch.setattr(mount_health.subprocess, "Popen", lambda *a, **k: Hung())
    assert "not responding" in mount_health.probe_path("/mnt/x", timeout=0.1)


def test_helper_script_only_touches_configured_paths():
    from optimus.worker.mount_health import helper_script

    script = helper_script(["/opt/optimus/datasets", "/opt/optimus/checkpoints"])
    assert "'/opt/optimus/datasets' '/opt/optimus/checkpoints'" in script
    with pytest.raises(ValueError):
        helper_script(["/opt/x; rm -rf /"])


# ------------------------------------------------------------------ preflight
def _cluster(responses, tmp_path):
    config = OptimusConfig()
    config.training.checkpoint_directory = str(tmp_path / "ckpt")
    config.scheduler.output_directory = str(tmp_path / "runs")
    config.workers = [WorkerNodeConfig(hostname=h) for h in responses]

    class Client:
        def __init__(self, host):
            self.host = host

        def request(self, method, path, timeout=None):
            value = responses[self.host]
            if isinstance(value, Exception):
                raise value
            return 200, value

    manager = SimpleNamespace(get_client=lambda host, port: Client(host))
    return SimpleNamespace(config=config, client_manager=manager)


def _healthy(torch="2.14.1+cpu"):
    return {"torch_version": torch, "features": ["code_bundle"],
            "mount_health": {"mounts": [{"path": "/d", "ok": True}]}, "mounts": []}


def test_preflight_lists_every_problem(tmp_path, monkeypatch):
    from optimus import preflight

    monkeypatch.setattr(preflight, "_controller_torch", lambda: "2.14.1+cpu")
    cluster = _cluster({
        "pi02": OSError("No route to host"),
        "pi03": dict(_healthy("2.13.0"), features=[],
                     mount_health={"mounts": [{"path": "/d", "ok": False, "error": "not responding"}]}),
    }, tmp_path)
    with pytest.raises(preflight.PreflightError) as info:
        preflight.require_ready(cluster, world_size=2, needs_code_bundle=True)
    text = str(info.value)
    assert "only 0 of 2" in text
    assert "pi02: unreachable" in text
    assert "2.13.0 differs" in text
    assert "outdated" in text
    assert "/d is not usable: not responding" in text


def test_preflight_passes_with_enough_healthy_workers(tmp_path, monkeypatch):
    from optimus import preflight

    monkeypatch.setattr(preflight, "_controller_torch", lambda: "2.14.1")
    cluster = _cluster({"pi02": _healthy(), "pi03": OSError("down")}, tmp_path)
    report = preflight.require_ready(cluster, world_size=1, needs_code_bundle=True)
    assert [w.hostname for w in report.healthy_workers] == ["pi02"]
    assert report.warnings() == ["pi03: unreachable (OSError: down)"]


def test_preflight_flags_unwritable_controller_storage(tmp_path, monkeypatch):
    from optimus import preflight

    cluster = _cluster({"pi02": _healthy()}, tmp_path)
    monkeypatch.setattr(preflight, "_writable", lambda path: False)
    with pytest.raises(preflight.PreflightError, match="prepare-controller"):
        preflight.require_ready(cluster, world_size=1)


# ------------------------------------------------------- controller preparation
def _config(**dataset):
    config = OptimusConfig()
    config.network.subnet = "192.168.0.0/24"
    for key, value in dataset.items():
        setattr(config.dataset, key, value)
    return config


def test_prepare_script_host_mode_exports_storage(monkeypatch):
    from optimus import controller_setup

    monkeypatch.setattr(controller_setup, "is_storage_host", lambda config: True)
    script = controller_setup.prepare_script(_config(), user="dev")
    assert "/opt/optimus/datasets 192.168.0.0/24(ro," in script
    assert "/opt/optimus/checkpoints 192.168.0.0/24(rw," in script
    assert "install -d -m 0755 -o dev" in script
    assert "exportfs -ra" in script


def test_prepare_script_join_mode_mounts_remote_storage(monkeypatch):
    from optimus import controller_setup

    monkeypatch.setattr(controller_setup, "is_storage_host", lambda config: False)
    script = controller_setup.prepare_script(_config(nfs_server="rana.local"), user="dev")
    assert "rana.local:/opt/optimus/datasets /opt/optimus/datasets nfs" in script
    assert "exportfs" not in script


def test_prepare_script_rejects_injection(monkeypatch):
    from optimus import controller_setup

    monkeypatch.setattr(controller_setup, "is_storage_host", lambda config: True)
    config = _config()
    config.network.subnet = "0.0.0.0/0 *(rw,no_root_squash)"
    with pytest.raises(ValueError):
        controller_setup.prepare_script(config, user="dev")
    with pytest.raises(ValueError):
        controller_setup.prepare_script(_config(), user="root")


def test_run_prepare_reports_wrong_password_without_leaking_it(monkeypatch):
    from optimus import controller_setup

    monkeypatch.setattr(controller_setup, "is_storage_host", lambda config: True)
    monkeypatch.setattr(
        controller_setup.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="hunter2 Sorry, try again.\n"),
    )
    result = controller_setup.run_prepare(_config(), sudo_password="hunter2")
    assert result["error"] == "Incorrect sudo password." and "hunter2" not in result["output"]


def test_controller_status_reports_missing_folders(tmp_path, monkeypatch):
    from optimus import controller_setup

    monkeypatch.setattr(controller_setup, "is_storage_host", lambda config: True)
    config = _config()
    config.dataset.controller_storage = str(tmp_path / "datasets")
    status = controller_setup.controller_status(config)
    assert status["mode"] == "host" and not status["ready"]
    assert any(c["id"] == "dir:datasets" and c["detail"] == "missing" for c in status["checks"])


# ------------------------------------------------------------- invite / join
def test_invite_roundtrip_writes_joinable_config(tmp_path, monkeypatch):
    from optimus import cluster_invite, discover

    source = OptimusConfig()
    source.cluster.secret = "s3cret"
    source.controller.hostname = "rana.local"
    source.dataset.nfs_server = "rana.local"
    source.workers = [WorkerNodeConfig(hostname="pi02.local", worker_id="worker-pi02")]
    token = cluster_invite.make_invite(source)
    assert token.startswith("optimus1.")
    monkeypatch.setattr(discover, "detect_network", lambda iface="": {
        "interface": "eth0", "address": "", "subnet": "192.168.0.0/24", "gateway": ""})
    target = tmp_path / "joined.yaml"
    summary = cluster_invite.join(token, str(target))
    assert summary["workers"] == ["pi02.local"]
    joined = OptimusConfig.load(str(target))
    assert joined.cluster.secret == "s3cret"
    assert joined.dataset.nfs_server == "rana.local"
    assert [w.hostname for w in joined.workers] == ["pi02.local"]
    # Never silently replace a different cluster.
    other = OptimusConfig()
    other.cluster.secret = "different"
    other.workers = [WorkerNodeConfig(hostname="x.local")]
    with pytest.raises(cluster_invite.InviteError, match="different cluster"):
        cluster_invite.join(cluster_invite.make_invite(other), str(target))


def test_damaged_invite_is_rejected():
    from optimus.cluster_invite import InviteError, decode_invite

    with pytest.raises(InviteError):
        decode_invite("optimus1.not-base64!!")
    with pytest.raises(InviteError, match="should start"):
        decode_invite("hello")


# ------------------------------------------------------------------ take-over
def test_storage_takeover_detaches_old_controller_share(tmp_path, monkeypatch):
    import os
    import pwd
    from optimus.provisioning import worker_setup

    account = pwd.getpwuid(os.getuid())
    fstab = tmp_path / "fstab"
    fstab.write_text("/dev/root / ext4 defaults 0 1\n")
    config = asdict(OptimusConfig())
    config["dataset"].update(nfs_server="isaac.local", worker_nfs_mount=str(tmp_path / "data"))
    config["training"]["checkpoint_directory"] = str(tmp_path / "ckpt")
    config["cache"].update(directory=str(tmp_path / "cache"), database=str(tmp_path / "cache/c.db"))
    config["logging"]["directory"] = str(tmp_path / "logs")
    active = {
        str(tmp_path / "data"): "rana.local:/opt/optimus/datasets",
        str(tmp_path / "ckpt"): "rana.local:/opt/optimus/checkpoints",
    }
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[0] == "findmnt":
            source = active.get(command[3])
            return SimpleNamespace(returncode=0 if source else 1, stdout=source or "")
        if command[0] == "umount":
            active.pop(command[-1], None)
        if command[:2] == ["timeout", "45"]:
            active[command[-1]] = "isaac.local:/x"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker_setup.subprocess, "run", run)
    monkeypatch.setattr(worker_setup.subprocess, "check_output", lambda *a, **k: "nfs4\n")
    with pytest.raises(SystemExit, match="Take over"):
        worker_setup.configure_storage(config, account.pw_name, fstab)
    worker_setup.configure_storage(config, account.pw_name, fstab, replace_storage=True)
    assert ["umount", "-lf", str(tmp_path / "data")] in commands
    assert "isaac.local:" in fstab.read_text()
    assert not any(c[0] == "mountpoint" for c in commands)  # never stat a dead mount
