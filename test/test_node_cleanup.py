"""Cleanup must not traverse active NFS mounts or purge unrelated packages."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import pwd
import subprocess
from types import SimpleNamespace

import pytest
import yaml

from optimus.cluster import OptimusConfig
from optimus.provisioning import lifecycle


@pytest.fixture
def cleanup_fixture(tmp_path, monkeypatch):
    real_account = pwd.getpwuid(os.getuid())
    monkeypatch.setattr(
        lifecycle.pwd,
        "getpwnam",
        lambda name: SimpleNamespace(
            pw_dir=str(tmp_path / "home/user"),
            pw_uid=real_account.pw_uid,
            pw_gid=real_account.pw_gid,
        ),
    )
    monkeypatch.setattr(lifecycle, "INSTALL_BASES", (tmp_path,))
    units = tmp_path / "units"
    units.mkdir()
    monkeypatch.setattr(lifecycle, "UNIT_DIRECTORY", units)
    monkeypatch.setattr(lifecycle, "EXPORT_TABLE", tmp_path / "exports")
    cfg = tmp_path / "etc/config.yaml"
    cfg.parent.mkdir()
    monkeypatch.setattr(lifecycle, "WORKER_CONFIG_PATH", cfg)
    monkeypatch.setattr(lifecycle, "REMOUNT_HELPER_FILES", (tmp_path / "optimus-remount",))
    root = tmp_path / "optimus"
    root.mkdir()
    config = OptimusConfig.from_dict(
        {
            "deployment": dict(
                install_root=str(root),
                worker_config=str(cfg),
                service_unit=str(units / "optimusd.service"),
            )
        }
    )
    cfg.write_text(yaml.safe_dump(asdict(config)))
    (root / lifecycle.MANIFEST).write_text(
        json.dumps(dict(root=str(root), apt_packages=["nfs-common"]))
    )
    (root / "venv").mkdir()
    (root / "cache").mkdir()
    (root / "cache/cache.db").write_text("private cache")
    (units / "optimusd.service").write_text(
        f"[Service]\nWorkingDirectory={root}/code\nExecStart=/bin/false -m optimus.worker.optimusd --config {cfg}\n"
    )
    mount = root / "datasets"
    mount.mkdir()
    (mount / "shared.txt").write_text("server data")
    fstab = tmp_path / "fstab"
    fstab.write_text(
        f"/dev/root / ext4 defaults 0 1\n# BEGIN OPTIMUS\ncontroller:/datasets {mount} nfs ro 0 0\n# END OPTIMUS\n"
    )
    mounts = [dict(target=str(mount), filesystem="nfs4")]
    monkeypatch.setattr(lifecycle, "mount_inventory", lambda: list(mounts))
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[0] == "systemctl":
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "loaded"
                    if len(command) > 2 and command[2] == "optimusd.service"
                    else "not-found"
                ),
            )
        if command[0] == "pgrep":
            return SimpleNamespace(returncode=1)
        if command[0] == "umount":
            mount.rename(tmp_path / "shared-server-data")
            mount.mkdir()
            mounts.clear()
            return SimpleNamespace(returncode=0)
        if command[0] == "dpkg-query":
            return SimpleNamespace(stdout="nfs-common\tinstalled\npython3\tinstalled\n")
        if command[:2] == ["apt-get", "--simulate"]:
            return SimpleNamespace(stdout="Remv nfs-common [1.0]\n")
        if command[:2] == ["apt-get", "remove"]:
            return SimpleNamespace(returncode=0)
        raise AssertionError(f"Unexpected system command: {command}")

    monkeypatch.setattr(lifecycle.subprocess, "run", run)
    return config, root, fstab, mounts, commands, run


def test_uninstall_unmounts_before_removing_local_files(cleanup_fixture, tmp_path):
    config, root, fstab, _, commands, _ = cleanup_fixture
    lifecycle.cleanup(config, pwd.getpwuid(os.getuid()).pw_name, fstab_path=fstab)
    assert not root.exists()
    assert (tmp_path / "shared-server-data/shared.txt").read_text() == "server data"
    assert "# BEGIN OPTIMUS" not in fstab.read_text()
    assert "/dev/root / ext4" in fstab.read_text()
    assert not (tmp_path / "units/optimusd.service").exists()
    assert not (tmp_path / "etc/config.yaml").exists()
    assert ["apt-get", "remove", "-y", "--no-auto-remove", "nfs-common"] in commands
    assert not any("python3" in c for c in commands if c[:2] == ["apt-get", "remove"])


def test_busy_mount_aborts_without_deleting_data(cleanup_fixture, monkeypatch):
    config, root, fstab, _, commands, run = cleanup_fixture

    def busy(command, **kwargs):
        if command[0] == "umount":
            raise subprocess.CalledProcessError(32, command)
        return run(command, **kwargs)

    monkeypatch.setattr(lifecycle.subprocess, "run", busy)
    with pytest.raises(subprocess.CalledProcessError):
        lifecycle.cleanup(config, pwd.getpwuid(os.getuid()).pw_name, fstab_path=fstab)
    assert (root / "datasets/shared.txt").read_text() == "server data"
    assert (root / "cache/cache.db").exists()
    assert "# BEGIN OPTIMUS" in fstab.read_text()


def test_pre_manifest_partial_venv_can_be_reinitialized(
    cleanup_fixture, tmp_path, capsys
):
    config, root, fstab, _, _, _ = cleanup_fixture
    (root / lifecycle.MANIFEST).unlink()
    legacy = tmp_path / "home/user/OptimusDL"
    (legacy / "src/optimus").mkdir(parents=True)
    (tmp_path / "units/optimusd.service").write_text(
        f"[Service]\nWorkingDirectory={legacy}\nExecStart=/bin/false -m optimus.worker.optimusd\n"
    )
    (root / "venv/pyvenv.cfg").write_text(
        f"home = /usr/bin\nversion = 3.11.2\ncommand = /usr/bin/python3 -m venv {root}/venv\n"
    )
    lifecycle.cleanup(
        config,
        pwd.getpwuid(os.getuid()).pw_name,
        remove_packages=False,
        fstab_path=fstab,
    )
    assert not (root / "venv").exists()
    assert (root / lifecycle.MANIFEST).is_file()
    assert "legacy partial Optimus installation" in capsys.readouterr().out
    assert (tmp_path / "shared-server-data/shared.txt").read_text() == "server data"


def test_partial_venv_does_not_authorize_deleting_unidentified_files(
    cleanup_fixture, tmp_path
):
    config, root, fstab, _, commands, _ = cleanup_fixture
    (root / lifecycle.MANIFEST).unlink()
    (tmp_path / "units/optimusd.service").unlink()
    (root / "venv/pyvenv.cfg").write_text(
        f"home = /usr/bin\nversion = 3.11.2\ncommand = /usr/bin/python3 -m venv {root}/venv\n"
    )
    (root / "personal.txt").write_text("preserve")
    with pytest.raises(ValueError, match="unidentified files"):
        lifecycle.cleanup(config, pwd.getpwuid(os.getuid()).pw_name, fstab_path=fstab)
    assert (root / "personal.txt").read_text() == "preserve"
    assert not commands


def test_reinitialize_preserves_package_ownership_for_reinstall(
    cleanup_fixture, tmp_path
):
    config, root, fstab, _, commands, _ = cleanup_fixture
    previous = tmp_path / "previous.json"
    lifecycle.cleanup(
        config,
        pwd.getpwuid(os.getuid()).pw_name,
        remove_packages=False,
        fstab_path=fstab,
        previous=previous,
    )
    assert json.loads(previous.read_text())["apt_packages"] == ["nfs-common"]
    assert not any(c[0] == "apt-get" for c in commands)
    assert not (root / "venv").exists()
    assert (root / lifecycle.MANIFEST).is_file()


def test_shared_package_dependencies_are_not_removed(monkeypatch):
    calls = []
    monkeypatch.setattr(lifecycle, "installed_packages", lambda: {"git", "other-app"})

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="Remv git [1]\nRemv other-app [1]\n")

    monkeypatch.setattr(lifecycle.subprocess, "run", run)
    lifecycle.remove_owned_packages(["git"])
    assert len(calls) == 1 and "--simulate" in calls[0]


def test_refuses_critical_or_symlinked_roots(tmp_path):
    for root in ("/", "/etc", "/usr/local", "/home/someone", "/etc/ssh"):
        with pytest.raises(ValueError):
            lifecycle.safe_root(root, deployment=True)
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        lifecycle.safe_root(str(link))


def test_local_nfs_export_blocks_cleanup_before_service_changes(
    cleanup_fixture, tmp_path
):
    config, root, fstab, _, commands, _ = cleanup_fixture
    (tmp_path / "exports").write_text(f"{root}/datasets 192.168.0.0/24(rw)\n")
    with pytest.raises(ValueError, match="active NFS export"):
        lifecycle.cleanup(config, pwd.getpwuid(os.getuid()).pw_name, fstab_path=fstab)
    assert not commands
    assert (root / "datasets/shared.txt").exists()


def test_non_nfs_mount_blocks_filesystem_deletion(cleanup_fixture):
    config, root, fstab, mounts, _, _ = cleanup_fixture
    mounts[0]["filesystem"] = "ext4"
    with pytest.raises(ValueError, match="non-NFS"):
        lifecycle.cleanup(config, pwd.getpwuid(os.getuid()).pw_name, fstab_path=fstab)
    assert (root / "datasets/shared.txt").exists()
