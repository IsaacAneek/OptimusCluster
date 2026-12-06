"""
Optimus Cluster Configuration Manager.
Parses, validates, and manages cluster-wide configuration settings.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from optimus.paths import DEFAULT_ROOT, DEFAULT_PATHS, managed_layout

DISCOVER_HINT = (
    "Open the dashboard (`optimus dashboard`) → LAN discovery → Configure selected "
    "to add workers, or run `optimus discover`."
)


class ConfigError(ValueError):
    """Configuration is missing or unusable; the message says how to fix it."""


class ConfigFileNotFoundError(ConfigError, FileNotFoundError):
    """No config.yaml was found; the message lists where Optimus looked."""


@dataclass
class ClusterMetadata:
    name: str = "optimus"
    protocol_version: int = 1
    secret: str = ""


@dataclass
class ControllerConfig:
    hostname: str = "localhost"
    tcp_port: int = 45870
    dashboard_port: int = 8080
    dashboard_host: str = "127.0.0.1"


@dataclass
class DiscoveryConfig:
    method: str = "mdns_nmap"
    scan_interval: int = 30  # reserved; LAN sweeps are startup/button initiated
    subnet: str = ""  # last scanned subnet, generated; never an implicit override
    subnet_override: str = ""  # optional explicit scan target
    interface: str = ""  # optional explicit LAN interface
    use_configured_hosts: bool = True


@dataclass
class NetworkConfig:
    interface: str = ""
    address: str = ""
    subnet: str = ""
    gateway: str = ""
    gateway_hostname: str = ""
    detected_at: str = ""


@dataclass
class DeploymentConfig:
    install_root: str = DEFAULT_ROOT
    repository_url: str = "https://github.com/ISaacaneek/OptimusCluster.git"
    repository_ref: str = "main"
    worker_config: str = "/etc/optimus/config.yaml"
    service_unit: str = "/etc/systemd/system/optimusd.service"


@dataclass
class WorkerNodeConfig:
    hostname: str
    port: int = 45870
    enabled: bool = True
    worker_id: Optional[str] = None
    ip_address: str = ""


@dataclass
class CommunicationConfig:
    request_timeout: float = 3.0
    probe_interval: float = 1.0
    failure_threshold: int = 3
    max_message_size: int = 4194304  # 4 MiB


@dataclass
class DatasetConfig:
    controller_storage: str = DEFAULT_PATHS["dataset"]["controller_storage"]
    nfs_server: str = ""  # generated storage identity; consumed by API and worker setup
    nfs_export: str = DEFAULT_PATHS["dataset"]["nfs_export"]
    worker_nfs_mount: str = DEFAULT_PATHS["dataset"]["worker_nfs_mount"]
    fuse_mount: str = DEFAULT_PATHS["dataset"]["fuse_mount"]


@dataclass
class CacheConfig:
    directory: str = DEFAULT_PATHS["cache"]["directory"]
    database: str = DEFAULT_PATHS["cache"]["database"]
    max_capacity_gb: int = 50


@dataclass
class TrainingConfig:
    backend: str = "gloo"
    checkpoint_directory: str = DEFAULT_PATHS["training"]["checkpoint_directory"]
    checkpoint_nfs_export: str = DEFAULT_PATHS["training"]["checkpoint_nfs_export"]
    # Optional override when the dashboard mounts checkpoints at another path.
    worker_checkpoint_directory: str = ""
    max_restarts: int = 3


@dataclass
class SchedulerConfig:
    output_directory: str = DEFAULT_PATHS["scheduler"]["output_directory"]
    default_workers: int = 2


@dataclass
class LoggingConfig:
    level: str = "INFO"
    directory: str = DEFAULT_PATHS["logging"]["directory"]


@dataclass
class OptimusConfig:
    cluster: ClusterMetadata = field(default_factory=ClusterMetadata)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    deployment: DeploymentConfig = field(default_factory=DeploymentConfig)
    hosts: List[Dict[str, Any]] = field(default_factory=list)
    workers: List[WorkerNodeConfig] = field(default_factory=list)
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OptimusConfig":
        layout = managed_layout(
            data.get("deployment", {}).get("install_root", DEFAULT_ROOT)
        )
        cluster_data = data.get("cluster", {})
        controller_data = data.get("controller", {})
        discovery_data = data.get("discovery", {})
        workers_data = data.get("workers", [])
        communication_data = data.get("communication", {})
        dataset_data = dict(layout["dataset"], **data.get("dataset", {}))
        cache_data = dict(layout["cache"], **data.get("cache", {}))
        training_data = dict(layout["training"], **data.get("training", {}))
        # The worker root follows an explicitly configured controller root unless overridden.
        if "worker_checkpoint_directory" not in data.get("training", {}):
            training_data["worker_checkpoint_directory"] = ""
        scheduler_data = dict(layout["scheduler"], **data.get("scheduler", {}))
        logging_data = dict(layout["logging"], **data.get("logging", {}))

        workers = []
        for w in workers_data:
            if isinstance(w, dict) and "hostname" in w:
                workers.append(
                    WorkerNodeConfig(
                        hostname=w["hostname"],
                        port=w.get("port", controller_data.get("tcp_port", 45870)),
                        enabled=w.get("enabled", True),
                        worker_id=w.get("worker_id"),
                        ip_address=w.get("ip_address", ""),
                    )
                )

        config = cls(
            cluster=ClusterMetadata(**cluster_data),
            controller=ControllerConfig(**controller_data),
            discovery=DiscoveryConfig(**discovery_data),
            network=NetworkConfig(**data.get("network", {})),
            deployment=DeploymentConfig(**data.get("deployment", {})),
            hosts=data.get("hosts", []),
            workers=workers,
            communication=CommunicationConfig(**communication_data),
            dataset=DatasetConfig(**dataset_data),
            cache=CacheConfig(**cache_data),
            training=TrainingConfig(**training_data),
            scheduler=SchedulerConfig(**scheduler_data),
            logging=LoggingConfig(**logging_data),
        )
        config.validate()
        return config

    @classmethod
    def load(cls, config_path: str = None) -> "OptimusConfig":
        from optimus.configuration import (
            config_path as canonical_path,
            missing_config_message,
        )

        path = canonical_path(config_path)
        if not path.is_file():
            raise ConfigFileNotFoundError(missing_config_message(config_path))

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        return cls.from_dict(data)

    @property
    def worker_checkpoint_root(self) -> str:
        return (
            self.training.worker_checkpoint_directory
            or self.training.checkpoint_directory
        )

    @property
    def worker_code_root(self) -> str:
        return str(Path(self.deployment.install_root) / "code")

    @property
    def worker_venv(self) -> str:
        return str(Path(self.deployment.install_root) / "venv")

    @property
    def repository_directory(self) -> str:
        return str(Path(self.deployment.install_root) / "repo")

    @property
    def worker_log_root(self) -> str:
        path = Path(self.logging.directory)
        return str(path if path.is_absolute() else Path(self.worker_code_root) / path)

    def require_workers(self) -> None:
        """Errors clearly when the generated host list is missing or empty."""
        if not any(w.enabled for w in self.workers):
            raise ConfigError(
                "No workers are configured (config 'workers' is missing or empty). "
                + DISCOVER_HINT
            )

    def validate(self) -> None:
        """Validates configuration sanity and thresholds."""
        root = Path(self.deployment.install_root)
        if not root.is_absolute() or ".." in root.parts or len(root.parts) < 3:
            raise ValueError(
                "deployment.install_root must be an absolute, dedicated directory."
            )
        if not self.controller.hostname:
            raise ValueError("Controller hostname cannot be empty.")
        if not (1024 <= self.controller.tcp_port <= 65535):
            raise ValueError(f"Invalid controller TCP port: {self.controller.tcp_port}")
        if self.communication.request_timeout <= 0:
            raise ValueError("communication.request_timeout must be greater than 0.")
        if self.communication.probe_interval <= 0:
            raise ValueError("communication.probe_interval must be greater than 0.")
        if self.communication.failure_threshold < 1:
            raise ValueError("communication.failure_threshold must be >= 1.")
        if self.communication.max_message_size < 1024:
            raise ValueError("communication.max_message_size must be >= 1024 bytes.")
        if self.scheduler.default_workers < 1:
            raise ValueError("scheduler.default_workers must be >= 1.")


def load_config(path: str = None) -> OptimusConfig:
    return OptimusConfig.load(path)
