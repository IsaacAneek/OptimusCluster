"""Operational helpers shared by the CLI (`optimus doctor/sync/remount`) and dashboard."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import subprocess
import tarfile
import tempfile
from typing import Any, Dict, List, Optional

from optimus.dashboard.observability import _annotate_stale_mounts, _current_controller_ips


def _known_hosts_args(config_path: str) -> List[str]:
    base = Path(config_path).resolve().parent
    kh = base / ".optimus" / "known_hosts"
    if kh.is_file():
        return ["-o", f"UserKnownHostsFile={kh}"]
    return []


def _ssh_base_args(config_path: str, timeout: int = 8) -> List[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={timeout}",
        *_known_hosts_args(config_path),
    ]


def _scp_base_args(config_path: str, timeout: int = 10) -> List[str]:
    return [
        "scp",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={timeout}",
        *_known_hosts_args(config_path),
    ]


def _check_dir_writable(path: str) -> Dict[str, Any]:
    target = Path(path)
    exists = target.is_dir()
    writable = os.access(str(target), os.W_OK) if exists else os.access(str(target.parent), os.W_OK)
    return {
        "path": str(target),
        "exists": exists,
        "writable": writable,
        "ok": exists and writable,
    }


def preflight_report(cluster) -> Dict[str, Any]:
    """Checks controller storage permissions, mDNS/IP consistency, and worker NFS health."""
    cfg = cluster.config
    dirs = {
        "datasets": _check_dir_writable(cfg.dataset.controller_storage),
        "checkpoints": _check_dir_writable(cfg.training.checkpoint_directory),
        "runs": _check_dir_writable(cfg.scheduler.output_directory),
        "logs": _check_dir_writable(cfg.logging.directory),
        "cache": _check_dir_writable(cfg.cache.directory),
    }

    live_ips = sorted(_current_controller_ips(cluster))
    configured_ip = cfg.network.address or ""
    ip_drifted = bool(configured_ip and live_ips and configured_ip not in live_ips)

    nfs_server = cfg.dataset.nfs_server or cfg.controller.hostname
    nfs_resolved: List[str] = []
    if nfs_server:
        try:
            nfs_resolved = sorted(
                {
                    info[4][0]
                    for info in socket.getaddrinfo(
                        nfs_server, None, socket.AF_INET, socket.SOCK_STREAM
                    )
                }
            )
        except OSError:
            nfs_resolved = []

    worker_checks: List[Dict[str, Any]] = []
    stale_workers: List[str] = []
    for w in cfg.workers:
        if not w.enabled:
            continue
        entry: Dict[str, Any] = {
            "hostname": w.hostname,
            "port": w.port,
            "reachable": False,
            "stale_mounts": [],
            "errors": [],
        }
        try:
            client = cluster.client_manager.get_client(w.hostname, w.port)
            _, data = client.request("GET", "/v1/storage", timeout=2.5)
            data = dict(data, hostname=w.hostname, role="Worker", errors=list(data.get("errors") or []))
            _annotate_stale_mounts(data, nfs_server, set(live_ips))
            entry["reachable"] = True
            entry["stale_mounts"] = data.get("stale_mounts") or []
            entry["errors"] = data.get("errors") or []
            if entry["stale_mounts"]:
                stale_workers.append(w.hostname)
        except Exception as exc:
            entry["errors"].append(str(exc))
        worker_checks.append(entry)

    issues: List[str] = []
    missing_or_ro = [info["path"] for info in dirs.values() if not info["ok"]]
    if missing_or_ro:
        issues.append(
            "Controller directories missing or not writable: "
            + ", ".join(missing_or_ro)
            + ". Run `optimus prepare-controller` or click 'Prepare this PC' in the dashboard."
        )
    if ip_drifted:
        issues.append(
            f"Controller IP changed from {configured_ip} (config.yaml) to {', '.join(live_ips)}. "
            "Run 'Generate config.yaml' or 'optimus discover' and remount stale worker NFS shares."
        )
    if nfs_server and not nfs_resolved:
        issues.append(
            f"NFS server '{nfs_server}' could not be resolved via mDNS/DNS. Check avahi-daemon."
        )
    if stale_workers:
        issues.append(
            f"Stale NFS mounts detected on: {', '.join(stale_workers)}. Run 'optimus remount' or use Storage & data -> Remount."
        )

    return {
        "ok": not issues,
        "directories": dirs,
        "controller_hostname": cfg.controller.hostname,
        "nfs_server": nfs_server,
        "nfs_resolved_ips": nfs_resolved,
        "configured_ip": configured_ip,
        "live_ips": live_ips,
        "ip_drifted": ip_drifted,
        "workers": worker_checks,
        "stale_workers": stale_workers,
        "issues": issues,
    }


def remount_workers(
    cluster,
    hostnames: Optional[List[str]] = None,
    user: str = "pi",
    timeout: int = 45,
) -> List[Dict[str, Any]]:
    """Remounts configured NFS dataset and checkpoint shares on workers via mDNS hostnames."""
    cfg = cluster.config
    targets = [w for w in cfg.workers if w.enabled and (not hostnames or w.hostname in hostnames)]
    mounts = [cfg.dataset.worker_nfs_mount, cfg.worker_checkpoint_root]
    mount_args = " ".join(mounts)
    remote_cmd = (
        f"sudo umount -lf {mount_args} 2>/dev/null || true; "
        + " && ".join(f"sudo timeout {timeout} mount {m}" for m in mounts)
    )
    results: List[Dict[str, Any]] = []
    for w in targets:
        # Current daemons heal themselves through their root helper; no SSH needed.
        try:
            client = cluster.client_manager.get_client(w.hostname, w.port)
            _, data = client.request("POST", "/v1/mounts/remount", body={}, timeout=timeout + 75)
            results.append(
                {
                    "hostname": w.hostname,
                    "ok": bool(data.get("ok")),
                    "stdout": data.get("output", ""),
                    "stderr": "" if data.get("ok") else (data.get("output") or "remount failed"),
                    "via": "optimusd",
                }
            )
            continue
        except Exception:
            pass  # older daemon or API unreachable: fall back to SSH
        cmd = [*_ssh_base_args(cluster.config_path), f"{user}@{w.hostname}", remote_cmd]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 15)
            results.append(
                {
                    "hostname": w.hostname,
                    "ok": proc.returncode == 0,
                    "stdout": (proc.stdout or "").strip(),
                    "stderr": (proc.stderr or "").strip(),
                }
            )
        except Exception as exc:
            results.append({"hostname": w.hostname, "ok": False, "stdout": "", "stderr": str(exc)})
    return results


def sync_worker_code(
    cluster,
    hostnames: Optional[List[str]] = None,
    user: str = "pi",
    include_package: bool = True,
    repo_root: Optional[str] = None,
    timeout: int = 120,
) -> List[Dict[str, Any]]:
    """Fast code-only sync of worker-code/, examples/, and optionally the optimus package."""
    cfg = cluster.config
    root = Path(repo_root) if repo_root else Path(cluster.config_path).resolve().parent
    targets = [w for w in cfg.workers if w.enabled and (not hostnames or w.hostname in hostnames)]
    if not targets:
        return []

    install_root = cfg.deployment.install_root.rstrip("/")
    venv_python = f"{install_root}/venv/bin/python"
    code_dir = f"{install_root}/code"

    with tempfile.TemporaryDirectory(prefix="optimus-sync-") as tmp:
        archive = Path(tmp) / "sync.tar.gz"
        included_paths: List[str] = []
        with tarfile.open(archive, "w:gz") as tar:
            if include_package and (root / "pyproject.toml").is_file() and (root / "src").is_dir():
                tar.add(root / "pyproject.toml", arcname="pyproject.toml")
                if (root / "README.md").is_file():
                    tar.add(root / "README.md", arcname="README.md")
                tar.add(root / "src", arcname="src")
                included_paths.append("optimus package")
            if (root / "examples").is_dir():
                tar.add(root / "examples", arcname="examples")
                included_paths.append("examples/")
            if (root / "worker-code").is_dir():
                tar.add(root / "worker-code", arcname="worker-code")
                included_paths.append("worker-code/")

        if not included_paths:
            raise FileNotFoundError(
                f"Nothing to sync under '{root}' (expected src/, examples/, or worker-code/)."
            )

        steps = [
            "sudo rm -rf /tmp/optimus-sync",
            "mkdir -p /tmp/optimus-sync",
            "tar -xzf /tmp/optimus-sync.tar.gz -C /tmp/optimus-sync",
        ]
        if include_package and "optimus package" in included_paths:
            steps.append(
                f"sudo {venv_python} -m pip install --no-cache-dir --disable-pip-version-check --no-deps --force-reinstall /tmp/optimus-sync"
            )
        steps.append(f"sudo install -d -m 0755 {code_dir}")
        if "examples/" in included_paths:
            steps.append(
                f"sudo install -d -m 0755 {code_dir}/examples && sudo cp -a /tmp/optimus-sync/examples/. {code_dir}/examples/"
            )
        if "worker-code/" in included_paths:
            steps.append(f"sudo cp -a /tmp/optimus-sync/worker-code/. {code_dir}/")
        steps.append("sudo systemctl restart optimusd.service")
        steps.append("sudo systemctl is-active optimusd.service")
        steps.append("sudo rm -rf /tmp/optimus-sync /tmp/optimus-sync.tar.gz")
        remote_cmd = " && ".join(steps)

        results: List[Dict[str, Any]] = []
        for w in targets:
            try:
                cp = subprocess.run(
                    [*_scp_base_args(cluster.config_path), str(archive), f"{user}@{w.hostname}:/tmp/optimus-sync.tar.gz"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if cp.returncode != 0:
                    results.append(
                        {
                            "hostname": w.hostname,
                            "ok": False,
                            "synced": included_paths,
                            "stdout": (cp.stdout or "").strip(),
                            "stderr": (cp.stderr or "").strip(),
                        }
                    )
                    continue
                proc = subprocess.run(
                    [*_ssh_base_args(cluster.config_path), f"{user}@{w.hostname}", remote_cmd],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                results.append(
                    {
                        "hostname": w.hostname,
                        "ok": proc.returncode == 0,
                        "synced": included_paths,
                        "stdout": (proc.stdout or "").strip(),
                        "stderr": (proc.stderr or "").strip(),
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "hostname": w.hostname,
                        "ok": False,
                        "synced": included_paths,
                        "stdout": "",
                        "stderr": str(exc),
                    }
                )
        return results
