"""Exercise the same access probe executed as the worker service user."""

import os
import subprocess
import sys
import tempfile
from unittest.mock import Mock

import pytest

from optimus.provisioning.worker_setup import STORAGE_ACCESS_CHECK


@pytest.mark.parametrize("mode", ["ro", "rw"])
def test_access_probe_checks_files_and_cleans_up_write_probe(tmp_path, mode):
    (tmp_path / "data").write_bytes(b"sample")
    result = subprocess.run(
        [sys.executable, "-c", STORAGE_ACCESS_CHECK, str(tmp_path), mode],
        text=True,
        capture_output=True,
        check=True,
    )
    assert f"uid={os.getuid()}" in result.stdout
    assert "directory owner=" in result.stdout
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data"]


def test_access_denial_reports_worker_identity_and_server_fix(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["probe", str(tmp_path), "rw"])
    monkeypatch.setattr(
        tempfile,
        "NamedTemporaryFile",
        Mock(side_effect=PermissionError(13, "Permission denied", str(tmp_path))),
    )
    with pytest.raises(SystemExit) as exc:
        exec(STORAGE_ACCESS_CHECK, {})
    message = str(exc.value)
    assert "NFS rw access denied" in message
    assert f"uid={os.getuid()}" in message
    assert "directory owner=" in message
    assert "On the NFS server" in message
    assert "checkpoint write permission" in message
