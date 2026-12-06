"""
Pre-training readiness check run by ``Trainer.fit()``.

Everything that would otherwise surface minutes into a run (or never, as a hang)
is checked up front and reported as one readable list: unreachable workers,
PyTorch version drift (Gloo requires identical builds), dead or stale NFS
mounts, daemons too old for the requested job, and an unprepared controller.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger("optimus.preflight")


class PreflightError(RuntimeError):
    """The cluster cannot run this job; ``problems`` lists every reason."""

    def __init__(self, problems: List[str], report: "PreflightReport"):
        self.problems = problems
        self.report = report
        super().__init__(
            "Cluster is not ready to train:\n"
            + "\n".join(f"  • {p}" for p in problems)
            + "\nRun `optimus doctor` for a full report."
        )


@dataclass
class WorkerReadiness:
    hostname: str
    reachable: bool = False
    torch_version: Optional[str] = None
    problems: List[str] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return self.reachable and not self.problems


@dataclass
class PreflightReport:
    controller_problems: List[str] = field(default_factory=list)
    workers: List[WorkerReadiness] = field(default_factory=list)
    world_size: int = 1

    @property
    def healthy_workers(self) -> List[WorkerReadiness]:
        return [w for w in self.workers if w.healthy]

    def fatal_problems(self) -> List[str]:
        problems = list(self.controller_problems)
        if len(self.healthy_workers) < self.world_size:
            problems.append(
                f"Job needs {self.world_size} worker(s) but only {len(self.healthy_workers)} "
                f"of {len(self.workers)} configured worker(s) are ready."
            )
            for w in self.workers:
                problems.extend(f"{w.hostname}: {p}" for p in w.problems)
        return problems

    def warnings(self) -> List[str]:
        if len(self.healthy_workers) < self.world_size:
            return []
        return [f"{w.hostname}: {p}" for w in self.workers for p in w.problems]


def _base_version(value: Optional[str]) -> Optional[str]:
    return value.split("+", 1)[0] if value else value


def _controller_torch() -> Optional[str]:
    try:
        return version("torch")
    except PackageNotFoundError:
        return None


def _writable(path: str) -> bool:
    probe = path
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return os.access(probe, os.W_OK)


def check_worker(cluster, worker, controller_torch, needs_code_bundle) -> WorkerReadiness:
    from optimus.dashboard.observability import _annotate_stale_mounts, _current_controller_ips

    result = WorkerReadiness(hostname=worker.hostname)
    try:
        client = cluster.client_manager.get_client(worker.hostname, worker.port)
        _, data = client.request("GET", "/v1/storage", timeout=4.0)
    except Exception as exc:
        result.problems.append(f"unreachable ({type(exc).__name__}: {exc})")
        return result
    result.reachable = True
    result.torch_version = data.get("torch_version")
    if controller_torch and result.torch_version and (
        _base_version(controller_torch) != _base_version(result.torch_version)
    ):
        result.problems.append(
            f"PyTorch {result.torch_version} differs from the controller's {controller_torch}; "
            "Gloo needs identical versions. Dashboard → Nodes → Re-initialize to align."
        )
    features = data.get("features") or []
    if needs_code_bundle and "code_bundle" not in features:
        result.problems.append(
            "optimusd is outdated and cannot receive training code. "
            "Dashboard → Nodes → Sync Code (or `optimus sync`)."
        )
    health = data.get("mount_health")
    if health:
        for mount in health.get("mounts", []):
            if not mount.get("ok"):
                result.problems.append(
                    f"shared storage {mount.get('path')} is not usable: {mount.get('error')}"
                )
    else:
        # Older daemons: still detect NFS pinned to an old controller address.
        cfg = cluster.config
        nfs_server = cfg.dataset.nfs_server or cfg.controller.hostname
        data = dict(
            data, hostname=worker.hostname, role="Worker", errors=list(data.get("errors") or [])
        )
        try:
            _annotate_stale_mounts(data, nfs_server, set(_current_controller_ips(cluster)))
        except Exception:
            pass
        for stale in data.get("stale_mounts") or []:
            target = stale.get("target") if isinstance(stale, dict) else stale
            result.problems.append(
                f"NFS mount {target} points at an old controller address. "
                "Dashboard → Storage & data → Remount (or `optimus remount`)."
            )
    return result


def run_preflight(cluster, world_size: int, needs_code_bundle: bool = False) -> PreflightReport:
    cfg = cluster.config
    report = PreflightReport(world_size=world_size)
    for label, path in (
        ("checkpoints", cfg.training.checkpoint_directory),
        ("runs", cfg.scheduler.output_directory),
    ):
        if not _writable(path):
            report.controller_problems.append(
                f"Controller {label} directory {path} is not writable. "
                "Run `optimus prepare-controller` or click 'Prepare this PC' in the dashboard."
            )
    workers = [w for w in cfg.workers if w.enabled]
    if not workers:
        report.controller_problems.append(
            "No workers are configured. Dashboard → LAN discovery → Configure selected."
        )
        return report
    controller_torch = _controller_torch()
    with ThreadPoolExecutor(max_workers=min(8, len(workers))) as pool:
        report.workers = list(
            pool.map(
                lambda w: check_worker(cluster, w, controller_torch, needs_code_bundle),
                workers,
            )
        )
    return report


def require_ready(cluster, world_size: int, needs_code_bundle: bool = False) -> PreflightReport:
    report = run_preflight(cluster, world_size, needs_code_bundle)
    for warning in report.warnings():
        logger.warning(f"Preflight: {warning}")
    problems = report.fatal_problems()
    if problems:
        raise PreflightError(problems, report)
    logger.info(
        f"Preflight passed: {len(report.healthy_workers)} worker(s) ready for world size {world_size}"
    )
    return report
