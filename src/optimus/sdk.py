"""
Optimus SDK Entrypoint.
Provides the primary developer-facing interface to interact with the Optimus cluster.
"""

import logging
import os
from typing import Optional, Union

from optimus.cluster import OptimusConfig
from optimus.configuration import config_path as canonical_path
from optimus.controller.cache_registry import ClusterCacheCoordinator
from optimus.controller.communication import WorkerClientManager
from optimus.controller.dataset_manager import DatasetManager
from optimus.controller.discovery import NodeDiscoveryManager
from optimus.controller.job_manager import JobManager
from optimus.controller.launcher import DDPLauncher
from optimus.controller.probing import ProbeManager
from optimus.controller.scheduler import ScheduleResult, Scheduler

logger = logging.getLogger("optimus.sdk")


class Optimus:
    """
    Optimus Cluster Controller SDK.
    Coordinates worker discovery, status/resource probing, dataset distribution,
    caching registries, scheduling, and distributed training execution.
    """

    def __init__(self, config: Union[str, OptimusConfig, None] = None, allow_empty: bool = False):
        """
        ``config`` is optional: by default the generated config is found
        automatically ($OPTIMUS_CONFIG, ./config.yaml, ~/.config/optimus/config.yaml,
        /etc/optimus/config.yaml), so scripts run from any directory.
        Raises ConfigFileNotFoundError / ConfigError with a setup hint when the file
        or its worker list is missing, unless ``allow_empty`` (used by the dashboard,
        which can run discovery itself).
        """
        if isinstance(config, OptimusConfig):
            self.config_path = str(canonical_path())
            self.config = config
        else:
            requested = config
            config = str(canonical_path(config))
            self.config_path = config
            if allow_empty and not os.path.isfile(config):
                self.config = OptimusConfig()
            else:
                # Pass the caller's value so a missing-config error lists every
                # location searched, not just the resolved fallback.
                self.config = OptimusConfig.load(requested)
        if not allow_empty:
            self.config.require_workers()

        # 1. TCP Client Manager
        self.client_manager = WorkerClientManager(
            default_timeout=self.config.communication.request_timeout,
            cluster_secret=self.config.cluster.secret,
            controller_id=self.config.controller.hostname,
            max_message_size=self.config.communication.max_message_size,
        )

        # 2. Probing Manager
        self.probe_manager = ProbeManager(
            client_manager=self.client_manager,
            failure_threshold=self.config.communication.failure_threshold,
            probe_interval=self.config.communication.probe_interval,
        )

        # 3. Discovery Manager
        self.discovery_manager = NodeDiscoveryManager(config=self.config)

        # 4. Cache Coordinator
        self.cache_coordinator = ClusterCacheCoordinator(
            client_manager=self.client_manager
        )

        # 5. Dataset Manager
        self.dataset_manager = DatasetManager(
            storage_root=self.config.dataset.controller_storage
        )

        # 6. Scheduler
        self.scheduler = Scheduler(
            probe_manager=self.probe_manager,
            cache_coordinator=self.cache_coordinator,
            runs_dir=self.config.scheduler.output_directory,
        )

        # 7. DDP Launcher & Job Manager
        self.launcher = DDPLauncher(client_manager=self.client_manager)
        self.job_manager = JobManager(
            scheduler=self.scheduler,
            launcher=self.launcher,
            probe_manager=self.probe_manager,
            client_manager=self.client_manager,
            checkpoint_base_dir=self.config.training.checkpoint_directory,
            worker_checkpoint_dir=self.config.worker_checkpoint_root,
            runs_dir=self.config.scheduler.output_directory,
        )

        # Register configured worker nodes
        self._register_configured_workers()

    def _register_configured_workers(self) -> None:
        for w in self.config.workers:
            if w.enabled:
                self.probe_manager.register_worker(
                    hostname=w.hostname,
                    port=w.port,
                    worker_id=w.worker_id,
                )

    def reload_workers(self, config_path: Optional[str] = None) -> None:
        """Re-reads the worker list from config.yaml (e.g. after discovery)."""
        path = config_path or self.config_path
        updated = OptimusConfig.load(path)
        # Mutate the shared object so runtime services retain the same authority.
        self.config.__dict__.update(updated.__dict__)
        self.config_path = path
        self.discovery_manager.config = self.config
        self.discovery_manager._cached_lan_hosts = []
        self.client_manager.default_timeout = self.config.communication.request_timeout
        self.client_manager.cluster_secret = self.config.cluster.secret
        self.client_manager.controller_id = self.config.controller.hostname
        self.client_manager.max_message_size = self.config.communication.max_message_size
        self.client_manager.close_all()
        self.probe_manager.probe_interval = self.config.communication.probe_interval
        self.probe_manager.failure_threshold = self.config.communication.failure_threshold
        self.dataset_manager.storage_root = os.path.abspath(self.config.dataset.controller_storage)
        runs_dir = os.path.abspath(self.config.scheduler.output_directory)
        self.scheduler.runs_dir = runs_dir
        self.job_manager.runs_dir = runs_dir
        self.job_manager.checkpoint_base_dir = self.config.training.checkpoint_directory
        self.job_manager.worker_checkpoint_dir = self.config.worker_checkpoint_root
        wanted = {(w.hostname, w.port) for w in self.config.workers if w.enabled}
        for state in list(self.probe_manager.get_all_states()):
            if (state.hostname, state.port) not in wanted:
                self.probe_manager.unregister_worker(state.hostname, state.port)
        self._register_configured_workers()

    def discover_nodes(self) -> None:
        """Runs Avahi mDNS resolution and protocol checks to discover live workers."""
        discovered = self.discovery_manager.discover()
        for node in discovered:
            self.probe_manager.register_worker(
                hostname=node.hostname,
                port=node.port,
                worker_id=node.worker_id,
            )

    def schedule(
        self,
        dataset_id: str,
        dataset_version: str = "v1",
        workers: Optional[int] = None,
        job_id: Optional[str] = None,
    ) -> ScheduleResult:
        """
        Public scheduler interface invoked via SDK or dashboard.
        """
        manifest = self.dataset_manager.load_manifest(dataset_id, dataset_version)
        if not manifest:
            raise FileNotFoundError(
                f"Manifest for dataset '{dataset_id}:{dataset_version}' not found. "
                "Ensure dataset is prepared before scheduling."
            )

        target_workers = workers or self.config.scheduler.default_workers
        effective_job_id = job_id or f"sched_{dataset_id}_{dataset_version}"

        return self.scheduler.schedule(
            job_id=effective_job_id,
            manifest=manifest,
            world_size=target_workers,
        )

    def probe(self) -> str:
        """Executes fresh status/resource probes and returns the formatted worker table."""
        self.probe_manager.probe_all_resources()
        return self.probe_manager.format_worker_table()

    def warm_cache(
        self,
        dataset_id: str,
        dataset_version: str = "v1",
        timeout: float = 300.0,
    ) -> dict:
        """Warms the local dataset cache on all enabled workers in parallel."""
        from concurrent.futures import ThreadPoolExecutor

        workers = [w for w in self.config.workers if w.enabled]
        if not workers:
            return {}

        def _warm(w):
            return w.hostname, self.cache_coordinator.warm_cache(
                w.hostname, w.port, dataset_id, dataset_version, timeout=timeout
            )

        results = {}
        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            for hostname, summary in pool.map(_warm, workers):
                results[hostname] = summary
        return results

    def close(self) -> None:
        """Closes all network connections and stops probing loops."""
        self.probe_manager.stop_probing_loop()
        self.client_manager.close_all()
