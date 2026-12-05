"""Installation gates report real resources on the deployment filesystem."""

from types import SimpleNamespace
import pytest
from optimus.provisioning import resources


def test_resource_check_uses_install_filesystem_and_reports_available_space(
    tmp_path, monkeypatch
):
    memory = tmp_path / "meminfo"
    memory.write_text("MemAvailable: 1048576 kB\n")
    observed = []

    def disk(path):
        observed.append(path)
        return SimpleNamespace(free=512 * 1024**2)

    monkeypatch.setattr(resources.shutil, "disk_usage", disk)
    with pytest.raises(
        RuntimeError, match="0.50 GiB available; installation requires 2 GiB"
    ):
        resources.check_resources(tmp_path / "missing/optimus", memory)
    assert observed == [tmp_path]


def test_resource_check_accepts_exact_minimums(tmp_path, monkeypatch):
    memory = tmp_path / "meminfo"
    memory.write_text("MemAvailable: 524288 kB\n")
    monkeypatch.setattr(
        resources.shutil, "disk_usage", lambda p: SimpleNamespace(free=2 * 1024**3)
    )
    resources.check_resources(tmp_path, memory)


def test_resource_check_reports_low_memory(tmp_path, monkeypatch):
    memory = tmp_path / "meminfo"
    memory.write_text("MemAvailable: 1024 kB\n")
    monkeypatch.setattr(
        resources.shutil, "disk_usage", lambda p: SimpleNamespace(free=3 * 1024**3)
    )
    with pytest.raises(RuntimeError, match="1 MiB available"):
        resources.check_resources(tmp_path, memory)
