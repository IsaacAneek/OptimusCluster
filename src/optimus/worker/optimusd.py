"""
optimusd: the Optimus worker daemon.
Lightweight background process running on each worker node. Serves the
control-plane REST API for the controller and executes training workloads.

Run with ``optimusd --config config.yaml`` or ``python -m optimus.worker.optimusd``.
"""

import argparse
import logging
import os
import signal
import sys
import time

from optimus.cluster import OptimusConfig
from optimus.configuration import config_path
from optimus.worker.server import WorkerServer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
)
logger = logging.getLogger("optimusd")


class OptimusDaemon:
    def __init__(
        self,
        worker_id: str,
        hostname: str,
        port: int = None,
        cluster_secret: str = "",
        config: OptimusConfig = None,
    ):
        from optimus.monitoring import install_worker_file
        self.log_handler = install_worker_file(
            config.worker_log_root if config else OptimusConfig().worker_log_root
        )
        self.worker_id = worker_id
        self.hostname = hostname
        self.port = port or (config or OptimusConfig()).controller.tcp_port
        self.cluster_secret = cluster_secret
        self.config = config

        self.server = WorkerServer(
            worker_id=self.worker_id,
            hostname=self.hostname,
            port=self.port,
            cluster_secret=self.cluster_secret,
            max_message_size=(
                config.communication.max_message_size if config else 4194304
            ),
            logs_dir=(config.worker_log_root if config else OptimusConfig().worker_log_root),
            dataset_root=(config.dataset.worker_nfs_mount if config else OptimusConfig().dataset.worker_nfs_mount),
            checkpoint_root=(config.worker_checkpoint_root if config else OptimusConfig().worker_checkpoint_root),
            cache_dir=(
                config.cache.directory if config else OptimusConfig().cache.directory
            ),
        )
        self.server.on_shutdown = self._request_exit
        self._running = False
        self.mount_monitor = None
        if config is not None:
            self.server.cluster_name = config.cluster.name
            self.server.controller_hostname = config.controller.hostname
            if config.dataset.nfs_server:
                from optimus.worker.mount_health import MountMonitor

                self.mount_monitor = MountMonitor(
                    mounts=[config.dataset.worker_nfs_mount, config.worker_checkpoint_root],
                    nfs_server=config.dataset.nfs_server,
                )
                self.server.mount_monitor = self.mount_monitor
                self.server.executor.storage_check = self.mount_monitor.storage_problem

    def _request_exit(self) -> None:
        logger.info("Shutdown requested via REST API, exiting...")
        self._running = False

    def start(self) -> None:
        from optimus.provisioning.cpu import verify_cpu_build
        build = verify_cpu_build()
        logger.info("Verified CPU-only PyTorch %s (Gloo available)", build["torch"])
        logger.info(f"Starting optimusd '{self.worker_id}' on {self.hostname}:{self.port}")
        self.server.start()
        if self.mount_monitor is not None:
            self.mount_monitor.start()
        self._running = True

        def _sig_handler(signum, frame):
            logger.info(f"Received signal {signum}, initiating shutdown...")
            self.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, _sig_handler)
        signal.signal(signal.SIGTERM, _sig_handler)

        while self._running:
            time.sleep(1.0)
        self.stop()

    def stop(self) -> None:
        self._running = False
        if self.mount_monitor is not None:
            self.mount_monitor.stop()
        self.server.stop()
        logger.info("optimusd stopped successfully.")


# Backwards-compatible alias
WorkerDaemon = OptimusDaemon


def main():
    parser = argparse.ArgumentParser(prog="optimusd", description="optimusd: Optimus worker daemon (REST control-plane API)")
    parser.add_argument("--config", type=str, default=str(config_path()), help="Path to config.yaml")
    parser.add_argument("--worker-id", type=str, default=None, help="Worker ID (defaults to hostname)")
    parser.add_argument("--hostname", type=str, default=None, help="Worker hostname")
    parser.add_argument("--port", type=int, default=None, help="HTTP port for the REST API")
    args = parser.parse_args()

    config = OptimusConfig.load(args.config)

    import socket
    local_hostname = args.hostname or socket.gethostname()
    worker_id = args.worker_id or f"worker-{local_hostname}"
    port = args.port or (config.controller.tcp_port if config else 45870)
    secret = config.cluster.secret if config else ""

    daemon = OptimusDaemon(
        worker_id=worker_id,
        hostname=local_hostname,
        port=port,
        cluster_secret=secret,
        config=config,
    )
    daemon.start()


if __name__ == "__main__":
    main()
