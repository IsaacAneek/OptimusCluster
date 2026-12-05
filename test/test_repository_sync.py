"""Use local Git fixtures to verify updates and offline behavior without LAN access."""

import os
from pathlib import Path
import pwd
import subprocess

import pytest

from optimus.cluster import OptimusConfig
from optimus.provisioning import lifecycle, repository


def git(*args):
    return subprocess.run(
        ["git", *map(str, args)], check=True, capture_output=True, text=True
    )


@pytest.fixture
def repo_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(lifecycle, "INSTALL_BASES", (tmp_path,))
    remote, author = tmp_path / "remote.git", tmp_path / "author"
    git("init", "--bare", "--initial-branch=main", remote)
    git("init", "--initial-branch=main", author)
    git("-C", author, "config", "user.name", "Test")
    git("-C", author, "config", "user.email", "test@example.test")
    git("-C", author, "remote", "add", "origin", remote)

    def commit(text):
        (author / "version.txt").write_text(text)
        git("-C", author, "add", "version.txt")
        git("-C", author, "commit", "-m", text)
        git("-C", author, "push", "origin", "main")

    commit("first")
    url = "https://optimus.test/repo.git"
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{remote.as_uri()}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", url)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    config = OptimusConfig.from_dict(
        {
            "deployment": {
                "install_root": str(tmp_path / "optimus"),
                "repository_url": url,
            }
        }
    )
    source = tmp_path / "bundle"
    (source / "src/optimus").mkdir(parents=True)
    (source / "src/optimus/__init__.py").write_text("")
    (source / "pyproject.toml").write_text(
        '[project]\nname="optimus"\nversion="0.1.0"\n'
    )
    return config, source, pwd.getpwuid(os.getuid()).pw_name, commit


def test_checkout_updates_and_preserves_local_edits(repo_fixture):
    config, source, user, commit = repo_fixture
    root = repository.sync_repository(config, source, user, online=True)
    assert (root / "version.txt").read_text() == "first"
    commit("second")
    repository.sync_repository(config, source, user, online=True)
    assert (root / "version.txt").read_text() == "second"
    (root / "version.txt").write_text("local changes")
    commit("third")
    with pytest.raises(subprocess.CalledProcessError):
        repository.sync_repository(config, source, user, online=True)
    assert (root / "version.txt").read_text() == "local changes"


def test_offline_snapshot_is_promoted_to_checkout_when_online(repo_fixture):
    config, source, user, _ = repo_fixture
    root = repository.sync_repository(config, source, user, online=False)
    assert (root / ".optimus-offline-snapshot").is_file()
    assert (root / "src/optimus/__init__.py").is_file()
    repository.sync_repository(config, source, user, online=True)
    assert (root / ".git").is_dir() and (root / "version.txt").read_text() == "first"
    assert not (root / ".optimus-offline-snapshot").exists()


def test_offline_retains_current_checkout(repo_fixture):
    config, source, user, commit = repo_fixture
    root = repository.sync_repository(config, source, user, online=True)
    commit("not fetched offline")
    repository.sync_repository(config, source, user, online=False)
    assert (root / "version.txt").read_text() == "first"


def test_never_overwrites_an_unowned_directory(repo_fixture):
    config, source, user, _ = repo_fixture
    root = Path(config.repository_directory)
    root.mkdir(parents=True)
    (root / "personal.txt").write_text("preserve me")
    with pytest.raises(ValueError, match="nonempty"):
        repository.sync_repository(config, source, user, online=False)
    assert (root / "personal.txt").read_text() == "preserve me"
