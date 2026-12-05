"""Synchronize a worker's canonical checkout, with a bundled offline snapshot."""

import argparse
import json
import os
from pathlib import Path
import pwd
import shutil
import socket
import subprocess
import tempfile
from urllib.parse import urlsplit

from optimus.cluster import OptimusConfig
from optimus.provisioning.lifecycle import safe_root, MANIFEST


def reachable(url):
    parsed = urlsplit(url)
    try:
        with socket.create_connection((parsed.hostname, parsed.port or 443), timeout=4):
            return True
    except OSError as exc:
        print(
            f"Git remote unavailable; skipping network sync: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return False


def sync_repository(config, source, user, online=None):
    safe_root(config.deployment.install_root, deployment=True)
    repo = Path(config.repository_directory)
    url, ref = config.deployment.repository_url, config.deployment.repository_ref
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError(
            "deployment.repository_url must be an HTTPS Git URL without embedded credentials."
        )
    if not ref or ref.startswith("-") or any(c.isspace() for c in ref):
        raise ValueError("deployment.repository_ref must be a Git branch name.")
    account = pwd.getpwnam(user)
    repo.parent.mkdir(parents=True, exist_ok=True)
    if repo.is_symlink():
        raise ValueError(f"Refusing a symlink at the canonical checkout: {repo}")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")

    def claim_root():
        manifest = repo.parent / MANIFEST
        if not manifest.exists():
            manifest.write_text(
                json.dumps(dict(root=str(repo.parent), apt_packages=[]))
            )
            manifest.chmod(0o600)

    def git(*args, check=True):
        command = ["git", *map(str, args)]
        if os.geteuid() == 0:
            command = ["runuser", "-u", user, "--", *command]
        print("$ " + " ".join(command), flush=True)
        return subprocess.run(command, env=env, text=True, check=check, timeout=120)

    network = reachable(url) if online is None else online
    if network and not shutil.which("git"):
        from optimus.provisioning.lifecycle import snapshot as package_snapshot, record

        before = Path(source) / "git-packages-before.json"
        package_snapshot(config, before, Path(source) / "previous-installation.json")
        subprocess.run(["apt-get", "update"], check=True)
        subprocess.run(["apt-get", "install", "-y", "git"], check=True)
        record(config, before)
    snapshot = repo / ".optimus-offline-snapshot"
    if (repo / ".git").exists():
        # Use only this configured remote; do not silently repoint an existing checkout.
        origin = subprocess.check_output(
            (["runuser", "-u", user, "--"] if os.geteuid() == 0 else [])
            + ["git", "-C", str(repo), "config", "--get", "remote.origin.url"],
            text=True,
        ).strip()
        if (
            origin.rstrip("/").removesuffix(".git").lower()
            != url.rstrip("/").removesuffix(".git").lower()
        ):
            raise ValueError(
                f"{repo} has a different Git origin; refusing to change it."
            )
        if network:
            git(
                "-C",
                repo,
                "fetch",
                "--prune",
                "origin",
                f"refs/heads/{ref}:refs/remotes/origin/{ref}",
            )
            git("-C", repo, "checkout", ref)
            git("-C", repo, "merge", "--ff-only", f"origin/{ref}")
        else:
            print(f"Using existing checkout at {repo}; no fetch performed.", flush=True)
        claim_root()
        return repo
    if repo.exists() and any(repo.iterdir()) and not snapshot.is_file():
        raise ValueError(
            f"{repo} is nonempty and is not an Optimus checkout/snapshot; preserve or move it first."
        )
    if network:
        temporary = Path(tempfile.mkdtemp(prefix=".optimus-clone-", dir=repo.parent))
        os.chown(temporary, account.pw_uid, account.pw_gid)
        try:
            git("clone", "--branch", ref, "--single-branch", "--", url, temporary)
            if repo.exists():
                shutil.rmtree(repo)
            temporary.replace(repo)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    elif not repo.exists() or not any(repo.iterdir()):
        repo.mkdir(exist_ok=True)
        shutil.copytree(Path(source) / "src", repo / "src", dirs_exist_ok=True)
        shutil.copy2(Path(source) / "pyproject.toml", repo / "pyproject.toml")
        snapshot.write_text(json.dumps(dict(origin=url, ref=ref)))
        print(
            f"Offline: installed controller-supplied source snapshot at {repo}.",
            flush=True,
        )
    else:
        print(f"Offline: retaining source snapshot at {repo}.", flush=True)
    for directory, subdirs, files in os.walk(repo):
        os.chown(directory, account.pw_uid, account.pw_gid)
        for name in files:
            if not Path(directory, name).is_symlink():
                os.chown(Path(directory, name), account.pw_uid, account.pw_gid)
    claim_root()
    return repo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--user", required=True)
    args = parser.parse_args()
    print(
        sync_repository(OptimusConfig.load(args.config), args.source, args.user),
        flush=True,
    )


if __name__ == "__main__":
    main()
