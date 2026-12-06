"""Fabric orchestrates selected hosts; installer.sh owns each worker's state.

Only addresses from a recent LAN scan can be enrolled. Host keys are pinned before
any credentials are sent. Credentials live only in the background operation's memory.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import logging
from logging.handlers import RotatingFileHandler
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import socket
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from importlib.metadata import version
from typing import Callable

import yaml

from optimus import discover
from optimus.configuration import (
    ConfigStore,
    update_data,
    preferred_address,
    worker_settings,
)
from optimus.controller.communication import WorkerClient
from optimus.cluster import OptimusConfig
from optimus.cluster import managed_layout
from optimus.provisioning.output import NodeOutput, redact, failure_message

STEPS = (
    "ssh",
    "preflight",
    "resources",
    "repository",
    "dependencies",
    "storage",
    "daemon",
    "verify",
    "register",
)
SCAN_TTL = 900
MAX_NODES = 16


class OnboardingError(ValueError):
    pass


class InstallationCancelled(Exception):
    pass


def fingerprint(key):
    return "SHA256:" + base64.b64encode(
        hashlib.sha256(key.asbytes()).digest()
    ).decode().rstrip("=")


def inspect_host(ip, port=22):
    import paramiko

    with socket.create_connection((ip, port), timeout=5) as sock:
        transport = paramiko.Transport(sock)
        try:
            transport.start_client(timeout=5)
            return transport.get_remote_server_key()
        finally:
            transport.close()


def make_connection(ip, username, password, sudo_password, key):
    from fabric import Connection, Config
    import paramiko

    config = Config(
        overrides={"load_ssh_configs": False, "sudo": {"password": sudo_password}}
    )
    connection = Connection(
        ip,
        user=username,
        port=22,
        config=config,
        forward_agent=False,
        connect_timeout=8,
        connect_kwargs={
            "password": password or None,
            "allow_agent": not bool(password),
            "look_for_keys": not bool(password),
            "auth_timeout": 8,
            "banner_timeout": 8,
        },
    )
    # Fabric normally accepts unknown hosts. Enforce the explicitly inspected key.
    connection.client.get_host_keys().clear()
    connection.client.get_host_keys().add(ip, key.get_name(), key)
    connection.client.set_missing_host_key_policy(paramiko.RejectPolicy())
    return connection


def build_bundle(destination):
    """Package installed Optimus code and explicit training code, never repo secrets."""
    import optimus

    package = Path(optimus.__file__).parent
    with tarfile.open(destination, "w:gz") as archive:
        for path in sorted(package.rglob("*")):
            if (
                path.is_file()
                and path.suffix in (".py", ".sh")
                and "__pycache__" not in path.parts
            ):
                archive.add(
                    path,
                    arcname="src/optimus/" + str(path.relative_to(package)),
                    recursive=False,
                )
        metadata = b'[build-system]\nrequires=["setuptools>=61"]\nbuild-backend="setuptools.build_meta"\n[project]\nname="optimus"\nversion="0.1.0"\n[tool.setuptools.packages.find]\nwhere=["src"]\n'
        info = tarfile.TarInfo("pyproject.toml")
        info.size = len(metadata)
        archive.addfile(info, io.BytesIO(metadata))
        # The optional directory contains developer-selected importable training code.
        # Shipping arbitrary repository contents would include credentials and data.
        code = Path.cwd() / "worker-code"
        if code.is_dir():
            for path in sorted(code.rglob("*.py")):
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and "__pycache__" not in path.parts
                ):
                    archive.add(
                        path,
                        arcname="code/" + str(path.relative_to(code)),
                        recursive=False,
                    )
        # Bundled examples make the documented example factories importable.
        examples = package.parent.parent / "examples"
        if examples.is_dir():
            for path in sorted(examples.rglob("*.py")):
                if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts:
                    archive.add(
                        path,
                        arcname="code/examples/" + str(path.relative_to(examples)),
                        recursive=False,
                    )


PREFLIGHT = """python3 - <<'PY'
import json, os, platform, shutil, socket, sys
assert sys.version_info >= (3,9), 'Python 3.9+ is required'
assert os.geteuid() != 0, 'Use a non-root service account'
assert shutil.which('pgrep'), 'procps (pgrep) is required for active-job checks'
assert platform.system() == 'Linux' and platform.architecture()[0] == '64bit', '64-bit Linux is required'
assert os.path.isdir('/run/systemd/system'), 'systemd must be running'
assert shutil.which('apt-get'), 'Debian/Raspberry Pi OS/Ubuntu with apt is required'
print(json.dumps({'hostname': socket.gethostname(), 'architecture': platform.machine(), 'python': platform.python_version()}))
PY"""

INSTALLER_GUARD = """python3 - <<'PY'
import subprocess
result = subprocess.run(['pgrep', '-f', '[o]ptimus[.]provisioning[.]interrupt run'])
if result.returncode == 0:
    raise RuntimeError('Another Optimus installer is still running on this node, possibly after a backend restart. Let it finish or interrupt it on the node before retrying.')
if result.returncode != 1:
    raise RuntimeError(f'Cannot check existing installer processes: pgrep exited {result.returncode}')
PY"""


def default_state_dir():
    """Host trust and install logs live next to config.yaml (ops.py reads them there)."""
    from optimus.configuration import config_path

    folder = Path(config_path()).parent
    if os.access(folder, os.W_OK) or not folder.exists():
        return folder / ".optimus"
    return Path.cwd() / ".optimus"


class ProvisioningManager:
    def __init__(
        self,
        cluster_getter: Callable,
        state_dir=None,
        connection_factory=make_connection,
    ):
        self.get_cluster = cluster_getter
        self.state_dir = Path(state_dir or default_state_dir())
        self.connection_factory = connection_factory
        self.lock = threading.RLock()
        self.candidates = {}
        self.inspections = {}
        self.operations = {}
        self.scanned_at = 0.0
        self.subnet = ""
        self.local_ip = None
        self.active = False
        self.generation_report = None
        self.log_writers = {}
        self.controls = {}
        self.approvals = {}

    def _config_signature(self):
        return hashlib.sha256(
            json.dumps(asdict(self.get_cluster().config), sort_keys=True).encode()
        ).hexdigest()

    def plan_maintenance(self, action, hostnames):
        from optimus.provisioning.lifecycle import safe_root, SERVICES, APT_PACKAGES

        if action not in ("reinitialize", "uninstall"):
            raise OnboardingError("Unknown maintenance action.")
        with self.lock:
            if self.active:
                raise OnboardingError("Wait for the current node operation to finish.")
            config = self.get_cluster().config
            available = {w.hostname: w for w in config.workers if w.enabled}
            names = hostnames or list(available)
            if (
                not names
                or len(names) > MAX_NODES
                or len(set(names)) != len(names)
                or any(n not in available for n in names)
            ):
                raise OnboardingError(
                    "Select between 1 and 16 configured worker nodes."
                )
            signature = self._config_signature()
        safe_root(config.deployment.install_root, deployment=True)
        local_ips = {i["cidr"].split("/")[0] for i in discover._local_interfaces()}
        local_ips.add(config.network.address)
        targets, identities = [], []
        for name in names:
            worker = available[name]
            try:
                ip = socket.gethostbyname(name)
            except OSError:
                ip = worker.ip_address
            if not ip:
                raise OnboardingError(
                    f"Cannot resolve {name}; generate config.yaml to refresh its address."
                )
            if ip in local_ips or ip.startswith("127."):
                raise OnboardingError(
                    f"Refusing controller maintenance through the worker dashboard: {name}."
                )
            try:
                key = inspect_host(ip)
            except Exception as exc:
                raise OnboardingError(
                    f"{name}: SSH inspection: {type(exc).__name__}: {exc}"
                ) from exc
            public = dict(
                ip=ip,
                hostname=name,
                fingerprint=fingerprint(key),
                key_type=key.get_name(),
                trust=self._trust_status(ip, key),
                error=None,
            )
            with self.lock:
                self.inspections[ip] = dict(key=key, public=public, at=time.time())
            targets.append(dict(ip=ip, hostname=name, selectable=True))
            identities.append(public)
        token = secrets.token_urlsafe(24)
        phrase = (
            f'{action.upper()} {len(targets)} NODE{"S" if len(targets) != 1 else ""}'
        )
        root = config.deployment.install_root
        public = dict(
            approval_token=token,
            action=action,
            confirmation=phrase,
            hosts=identities,
            root=root,
            repository=config.repository_directory,
            services=sorted(
                set(SERVICES) | {Path(config.deployment.service_unit).name}
            ),
            paths=[root, config.deployment.worker_config],
            legacy="Also removes service-referenced ~<SSH user>/OptimusDL, ~/OptimusCluster or ~/optimus clones; recorded /var/cache/optimus or /var/log/optimus directories; and proven ~/.cache/optimus caches. Legacy global optimus packages are removed only when their metadata points to these owned source paths.",
            packages=list(APT_PACKAGES),
            storage_server=config.dataset.nfs_server,
            expires_at=time.time() + 600,
        )
        with self.lock:
            self.approvals = {
                k: v
                for k, v in self.approvals.items()
                if v["public"]["expires_at"] > time.time()
            }
            self.approvals[token] = dict(
                public=public, targets=targets, signature=signature
            )
        return public

    def start_maintenance(self, request):
        with self.lock:
            approval = self.approvals.get(request.approval_token)
            if not approval or approval["public"]["expires_at"] <= time.time():
                raise OnboardingError(
                    "Approval expired; review a new maintenance plan."
                )
            public = approval["public"]
            if (
                request.action != public["action"]
                or request.confirmation != public["confirmation"]
            ):
                raise OnboardingError(
                    "Explicit typed approval of this maintenance plan is required."
                )
            if self._config_signature() != approval["signature"]:
                raise OnboardingError(
                    "Configuration changed; review a new maintenance plan."
                )
            if len(request.nodes) != len(approval["targets"]) or {
                n.ip for n in request.nodes
            } != {n["ip"] for n in approval["targets"]}:
                raise OnboardingError(
                    "Approved target nodes do not match this request."
                )
            result = self.start(request, approved_plan=approval)
            self.approvals.pop(request.approval_token, None)
            return result

    def snapshot(self):
        with self.lock:
            cluster = self.get_cluster()
            return {
                "hosts": copy.deepcopy(list(self.candidates.values())),
                "scanned_at": self.scanned_at,
                "subnet": self.subnet,
                "storage_server": cluster.config.dataset.nfs_server
                or self.local_ip
                or "",
                "dataset_export": cluster.config.dataset.nfs_export,
                "checkpoint_export": cluster.config.training.checkpoint_nfs_export,
                "active_operation": next(
                    (k for k, v in self.operations.items() if v["status"] == "running"),
                    None,
                ),
                "last_operation": next(reversed(self.operations), None),
                "last_maintenance_operation": next(
                    (
                        k
                        for k, v in reversed(self.operations.items())
                        if v.get("action") in ("reinitialize", "uninstall")
                    ),
                    None,
                ),
            }

    def scan(self):
        cluster = self.get_cluster()
        result = discover.run_discovery(
            subnet=cluster.config.discovery.subnet_override
            or discover.detect_network(cluster.config.discovery.interface)["subnet"],
            port=cluster.config.controller.tcp_port,
            secret=cluster.config.cluster.secret,
        )
        return self._accept_scan(result)

    def generate_config(self):
        with self.lock:
            if self.active:
                raise OnboardingError(
                    "Wait for provisioning to finish before regenerating config.yaml."
                )
            cluster = self.get_cluster()
            report = ConfigStore(cluster.config_path).generate()
            cluster.reload_workers(cluster.config_path)
            cluster.probe_manager.start_probing_loop()
            self.generation_report = {k: v for k, v in report.items() if k != "result"}
            result = report.get("result")
            if result is not None:
                try:
                    self._accept_scan(result)
                except discover.DiscoveryError as exc:
                    self.generation_report["warnings"].append(str(exc))
            else:
                self.candidates = {}
                self.inspections = {}
                self.scanned_at = 0
            return dict(self.generation_report, hosts=self.snapshot()["hosts"])

    def _accept_scan(self, result):
        ssh_ips = set(discover.scan_port(result.subnet, 22))
        local_ips = {i["cidr"].split("/")[0] for i in discover._local_interfaces()}
        workers = {h.ip: h for h in result.hosts}
        foreign = {h["ip"]: h for h in getattr(result, "foreign_hosts", [])}
        hosts = {h["ip"]: h for h in result.lan_hosts}
        for ip in ssh_ips | set(workers) | set(foreign):
            hosts.setdefault(ip, {"ip": ip, "hostname": discover.resolve_hostname(ip)})
        candidates = {}
        for ip, host in hosts.items():
            is_local = ip in local_ips or ip == result.local_ip
            worker = workers.get(ip)
            candidates[ip] = dict(
                ip=ip,
                hostname=host.get("hostname") or ip,
                ssh_available=ip in ssh_ips,
                is_controller=is_local,
                is_optimus_worker=bool(worker),
                status=worker.status if worker else None,
                selectable=ip in ssh_ips and not is_local,
                # Runs optimusd for another controller: provisioning must take it over.
                managed_by=(
                    (foreign[ip].get("controller_hostname") or "another controller")
                    if ip in foreign
                    else None
                ),
            )
        with self.lock:
            if self.active:
                raise OnboardingError(
                    "Wait for provisioning to finish before rescanning."
                )
            self.candidates = candidates
            self.inspections = {}
            self.scanned_at = time.time()
            self.subnet = result.subnet
            self.local_ip = result.local_ip
        return dict(self.snapshot(), warnings=result.warnings, config_updated=False)

    def selected(self, ips):
        with self.lock:
            if not ips or len(ips) > MAX_NODES or len(set(ips)) != len(ips):
                raise OnboardingError(
                    f"Select between 1 and {MAX_NODES} distinct workers."
                )
            if time.time() - self.scanned_at > SCAN_TTL:
                raise OnboardingError("LAN scan expired. Scan again before onboarding.")
            for ip in ips:
                candidate = self.candidates.get(ip)
                if not candidate or not candidate["selectable"]:
                    raise OnboardingError(
                        "Only SSH-capable workers from the latest LAN scan may be selected."
                    )
            return [copy.deepcopy(self.candidates[ip]) for ip in ips]

    def _trust_status(self, ip, key):
        import paramiko

        for path in (Path.home() / ".ssh/known_hosts", self.state_dir / "known_hosts"):
            if path.is_file():
                hosts = paramiko.HostKeys(str(path))
                known = hosts.lookup(ip)
                if known:
                    return "known" if known.get(key.get_name()) == key else "changed"
        return "unknown"

    def inspect(self, ips):
        selected = self.selected(ips)

        def one(host):
            ip = host["ip"]
            try:
                key = inspect_host(ip)
                status = self._trust_status(ip, key)
                public = dict(
                    ip=ip,
                    hostname=host["hostname"],
                    fingerprint=fingerprint(key),
                    key_type=key.get_name(),
                    trust=status,
                    error=None,
                )
                with self.lock:
                    self.inspections[ip] = dict(key=key, public=public, at=time.time())
                return public
            except Exception as exc:
                return dict(
                    ip=ip,
                    hostname=host["hostname"],
                    error=f"SSH handshake: {type(exc).__name__}: {exc}",
                )

        with ThreadPoolExecutor(max_workers=4) as pool:
            return {"hosts": list(pool.map(one, selected))}

    def start(self, request, approved_plan=None):
        action = getattr(request, "action", "install")
        if action != "install" and approved_plan is None:
            raise OnboardingError("Maintenance requires an approved plan.")
        selected = (
            copy.deepcopy(approved_plan["targets"])
            if approved_plan
            else self.selected([n.ip for n in request.nodes])
        )
        by_ip = {n.ip: n for n in request.nodes}
        owned = [h for h in selected if h.get("managed_by")]
        if owned and action == "install" and not getattr(request, "replace_storage", False):
            raise OnboardingError(
                "These workers belong to another controller: "
                + ", ".join(f"{h['hostname']} ({h['managed_by']})" for h in owned)
                + ". Confirm 'Take over' to move them to this controller."
            )
        with self.lock:
            if self.active:
                raise OnboardingError("A provisioning operation is already running.")
            keys = {}
            for host in selected:
                ip = host["ip"]
                check = self.inspections.get(ip)
                if not check or time.time() - check["at"] > SCAN_TTL:
                    raise OnboardingError(
                        "Inspect SSH fingerprints before provisioning."
                    )
                public = check["public"]
                node = by_ip[ip]
                if public["trust"] == "changed":
                    raise OnboardingError(
                        "Host key changed. Verify the node and resolve its known_hosts entry before retrying."
                    )
                if node.fingerprint != public["fingerprint"]:
                    raise OnboardingError(
                        "Host fingerprint does not match the inspected key."
                    )
                if public["trust"] == "unknown" and not node.trust:
                    raise OnboardingError(
                        "Accept each unknown host fingerprint before provisioning."
                    )
                keys[ip] = check["key"]
            # Retain only bounded, non-sensitive operation state. Credentials stay in thread arguments.
            operation_id = secrets.token_urlsafe(18)
            operation = {
                "id": operation_id,
                "status": "running",
                "started_at": time.time(),
                "action": action,
                "nodes": [
                    dict(
                        ip=h["ip"],
                        hostname=h["hostname"],
                        status="pending",
                        steps={
                            s: "pending"
                            for s in (
                                ("ssh", "preflight", "uninstall", "register")
                                if action == "uninstall"
                                else (
                                    (STEPS[:2] + ("uninstall",) + STEPS[2:])
                                    if action == "reinitialize"
                                    else STEPS
                                )
                            )
                        },
                        error=None,
                        log_text="",
                        log_truncated=False,
                        step_started_at={},
                        step_finished_at={},
                    )
                    for h in selected
                ],
            }
            self.operations[operation_id] = operation
            for host in selected:
                self.controls[(operation_id, host["ip"])] = dict(
                    cancel=threading.Event()
                )
            while len(self.operations) > 20:
                expired = next(iter(self.operations))
                self.operations.pop(expired)
                for key in list(self.log_writers):
                    if key[0] == expired:
                        self.log_writers.pop(key).close()
            self.active = True
        thread = threading.Thread(
            target=self._run, args=(operation_id, request, keys), daemon=True
        )
        thread.start()
        return self.operation(operation_id)

    def operation(self, operation_id):
        with self.lock:
            if operation_id not in self.operations:
                raise OnboardingError("Provisioning operation not found.")
            return copy.deepcopy(self.operations[operation_id])

    def _check_cancel(self, operation_id, ip):
        with self.lock:
            control = self.controls.get((operation_id, ip))
            if control and control["cancel"].is_set():
                raise InstallationCancelled("Installation stopped by the user.")

    @staticmethod
    def _interrupt_command(remote, action):
        return (
            f'env PYTHONPATH={shlex.quote(remote + "/src")} python3 '
            f"-m optimus.provisioning.interrupt {action} "
            f'--state-file {shlex.quote(remote + "/installer-process.json")}'
        )

    def stop_node(self, operation_id, ip):
        with self.lock:
            operation = self.operations.get(operation_id)
            node = (
                next((n for n in operation["nodes"] if n["ip"] == ip), None)
                if operation
                else None
            )
            if node is None:
                raise OnboardingError("Unknown operation or node.")
            if node["status"] not in ("pending", "running", "stopping"):
                return copy.deepcopy(node)
            control = self.controls[(operation_id, ip)]
            control["cancel"].set()
            node.update(status="stopping", stop_requested=True, stop_error=None)
            self._append_log(
                operation_id, ip, "[stop] Ctrl+C requested for this node.\n"
            )
            connection, remote = control.get("connection"), control.get("remote")
        if connection is not None and remote:
            output = NodeOutput(
                lambda text: self._append_log(operation_id, ip, text),
                control.get("sensitive", ()),
            )
            try:
                connection.sudo(
                    self._interrupt_command(remote, "signal"),
                    hide=False,
                    out_stream=output,
                    err_stream=output,
                    pty=False,
                    timeout=15,
                )
            except Exception as exc:
                message = redact(
                    f"Sending SIGINT: {type(exc).__name__}: {exc}",
                    control.get("sensitive", ()),
                )
                with self.lock:
                    if node["status"] != "cancelled":
                        node["stop_error"] = message
                        self._append_log(operation_id, ip, message + "\n")
                        raise OnboardingError(message)
            finally:
                output.finish()
        with self.lock:
            return copy.deepcopy(node)

    def _step(self, operation_id, ip, step, state, **extra):
        with self.lock:
            if state in ("running", "completed"):
                self._check_cancel(operation_id, ip)
            node = next(
                n for n in self.operations[operation_id]["nodes"] if n["ip"] == ip
            )
            node["steps"][step] = state
            node["current_step"] = step
            node.update(extra)
            node.setdefault("step_started_at", {})
            node.setdefault("step_finished_at", {})
            if state == "running":
                node["step_started_at"][step] = time.time()
            else:
                node["step_finished_at"][step] = time.time()
            self._append_log(operation_id, ip, f"[{step}] {state}\n")

    def _append_log(self, operation_id, ip, text):
        with self.lock:
            node = next(
                n for n in self.operations[operation_id]["nodes"] if n["ip"] == ip
            )
            combined = node.get("log_text", "") + text
            node["log_truncated"] = (
                node.get("log_truncated", False) or len(combined) > 65536
            )
            node["log_text"] = combined[-65536:]
            step = node.get("current_step", "preflight")
            output = node.setdefault("step_output", {})
            output[step] = (output.get(step, "") + text)[-65536:]
            key = (operation_id, ip)
            if key not in self.log_writers:
                directory = self.state_dir / "logs" / operation_id
                directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                path = directory / f"{ip}.log"
                handler = RotatingFileHandler(
                    path, maxBytes=5 * 1024 * 1024, backupCount=3
                )
                path.chmod(0o600)
                handler.setFormatter(logging.Formatter("%(message)s"))
                self.log_writers[key] = handler
            self.log_writers[key].emit(
                logging.LogRecord(
                    "provisioning", logging.INFO, "", 0, text.rstrip("\n"), (), None
                )
            )

    def log_path(self, operation_id, ip):
        with self.lock:
            operation = self.operations.get(operation_id)
            if not operation or ip not in {n["ip"] for n in operation["nodes"]}:
                raise OnboardingError("Unknown operation or node.")
            return self.state_dir / "logs" / operation_id / f"{ip}.log"

    def _worker_config(self, storage_server):
        cluster = self.get_cluster()
        data = asdict(cluster.config)
        if data["dataset"]["nfs_server"] != storage_server:
            raise OnboardingError(
                "Storage server must be saved in the canonical config before deployment."
            )
        for path in (
            data["dataset"]["nfs_export"],
            data["dataset"]["worker_nfs_mount"],
            cluster.config.worker_checkpoint_root,
            data["training"]["checkpoint_nfs_export"],
            data["cache"]["directory"],
            data["cache"]["database"],
        ):
            if not re.fullmatch(r"/[A-Za-z0-9_./-]+", path) or ".." in Path(path).parts:
                raise OnboardingError(
                    "Worker storage paths must be absolute and contain no whitespace or shell characters."
                )
        if data["dataset"]["worker_nfs_mount"] == cluster.config.worker_checkpoint_root:
            raise OnboardingError("Dataset and checkpoint mount points must differ.")
        return data

    def _run(self, operation_id, request, keys):
        try:
            cluster = self.get_cluster()
            action = getattr(request, "action", "install")
            server = cluster.config.dataset.nfs_server
            if action != "uninstall" and (
                not server or not re.fullmatch(r"[A-Za-z0-9_.-]+", server)
            ):
                raise OnboardingError(
                    "Generate config.yaml before provisioning; dataset.nfs_server must name the configured storage server."
                )
            with self.lock:

                def prepare(data):
                    data["cluster"]["secret"] = data["cluster"][
                        "secret"
                    ] or secrets.token_urlsafe(24)
                    data["dataset"]["nfs_server"] = server
                    for section, values in managed_layout(
                        data["deployment"]["install_root"]
                    ).items():
                        data[section].update(values)

                if action != "uninstall":
                    update_data(cluster.config_path, prepare)
                    cluster.reload_workers(cluster.config_path)
                config = self._worker_config(server)
            torch_version = (
                version("torch").split("+")[0] if action != "uninstall" else ""
            )
            vision_version = (
                version("torchvision").split("+")[0] if action != "uninstall" else ""
            )
            with tempfile.TemporaryDirectory(prefix="optimus-onboard-") as temporary:
                bundle = Path(temporary) / "worker.tar.gz"
                build_bundle(bundle)
                with ThreadPoolExecutor(max_workers=3) as pool:
                    futures = [
                        pool.submit(
                            self._provision,
                            operation_id,
                            node,
                            request,
                            keys[node.ip],
                            config,
                            bundle,
                            torch_version,
                            vision_version,
                        )
                        for node in request.nodes
                    ]
                    for future in as_completed(futures):
                        future.result()
            with self.lock:
                states = [n["status"] for n in self.operations[operation_id]["nodes"]]
                self.operations[operation_id]["status"] = (
                    "completed"
                    if all(s == "ready" for s in states)
                    else (
                        "cancelled"
                        if all(s == "cancelled" for s in states)
                        else (
                            "failed"
                            if all(s == "failed" for s in states)
                            else "partial"
                        )
                    )
                )
        except Exception as exc:
            sensitive = [
                request.password.get_secret_value() if request.password else "",
                (
                    request.sudo_password.get_secret_value()
                    if request.sudo_password
                    else ""
                ),
            ]
            try:
                sensitive.append(self.get_cluster().config.cluster.secret)
            except Exception:
                pass
            detail = redact(
                f"Controller preparation: {type(exc).__name__}: {exc}", sensitive
            )
            with self.lock:
                operation = self.operations[operation_id]
                operation["status"] = "failed"
                for node in operation["nodes"]:
                    if node["status"] not in ("ready", "failed", "cancelled"):
                        node["steps"]["preflight"] = "failed"
                        node.update(status="failed", error=detail)
                        self._append_log(operation_id, node["ip"], detail + "\n")
        finally:
            request.password = None
            request.sudo_password = None
            with self.lock:
                self.active = False
                self.operations[operation_id]["finished_at"] = time.time()
                for key in list(self.controls):
                    if key[0] == operation_id:
                        self.controls.pop(key)

    def _provision(
        self,
        operation_id,
        node,
        request,
        key,
        config,
        bundle,
        torch_version,
        vision_version,
    ):
        connection = None
        remote = None
        step = "ssh"
        action = getattr(request, "action", "install")
        password = request.password.get_secret_value() if request.password else ""
        sudo_password = (
            password
            if request.same_sudo_password
            else (
                request.sudo_password.get_secret_value()
                if request.sudo_password
                else ""
            )
        )
        sensitive = (password, sudo_password, config["cluster"]["secret"])
        was_active = False
        with self.lock:
            control = self.controls[(operation_id, node.ip)]
            control["sensitive"] = sensitive

        def execute(method, command, ignore_cancel=False, **kwargs):
            if not ignore_cancel:
                self._check_cancel(operation_id, node.ip)
            # Invoke writes stdout/stderr here while the remote command is running.
            # Nothing is printed or persisted before credential redaction.
            stdout = NodeOutput(
                lambda text: self._append_log(operation_id, node.ip, text), sensitive
            )
            stderr = NodeOutput(
                lambda text: self._append_log(operation_id, node.ip, text), sensitive
            )
            self._append_log(operation_id, node.ip, redact(f"$ {command}\n", sensitive))
            try:
                result = getattr(connection, method)(
                    command,
                    hide=False,
                    out_stream=stdout,
                    err_stream=stderr,
                    pty=False,
                    **kwargs,
                )
                if not ignore_cancel:
                    self._check_cancel(operation_id, node.ip)
                return result
            except Exception:
                if not ignore_cancel:
                    self._check_cancel(operation_id, node.ip)
                raise
            finally:
                stdout.finish()
                stderr.finish()

        try:
            self._step(operation_id, node.ip, step, "running", status="running")
            connection = self.connection_factory(
                node.ip, node.username or request.username, password, sudo_password, key
            )
            connection.open()
            if fingerprint(connection.transport.get_remote_server_key()) != fingerprint(
                key
            ):
                raise OnboardingError("SSH host key changed after inspection.")
            self._remember(node.ip, key)
            with self.lock:
                control["connection"] = connection
            self._step(operation_id, node.ip, step, "completed")
            step = "preflight"
            self._step(operation_id, node.ip, step, "running")
            result = execute("run", PREFLIGHT, timeout=30)
            identity = json.loads(result.stdout.strip())
            if action != "install":
                expected = next(
                    n["hostname"]
                    for n in self.operations[operation_id]["nodes"]
                    if n["ip"] == node.ip
                )
                if (
                    expected != node.ip
                    and identity["hostname"].rstrip(".").split(".")[0].lower()
                    != expected.rstrip(".").split(".")[0].lower()
                ):
                    raise OnboardingError(
                        f'Approved node {expected} reports SSH hostname {identity["hostname"]}; refusing destructive maintenance on a different identity.'
                    )
            if (
                action != "install"
                and identity["hostname"].split(".")[0]
                == socket.gethostname().split(".")[0]
            ):
                raise OnboardingError(
                    "Refusing to uninstall/reinitialize the controller through the worker API."
                )
            with self.lock:
                others = [
                    n.get("identity", {}).get("hostname")
                    for n in self.operations[operation_id]["nodes"]
                    if n["ip"] != node.ip
                ]
                if identity["hostname"] in others:
                    raise OnboardingError(
                        "Workers must have unique hostnames. Rename this node and retry."
                    )
                target = next(
                    n
                    for n in self.operations[operation_id]["nodes"]
                    if n["ip"] == node.ip
                )
                target["identity"] = identity
            execute("sudo", "true", timeout=20)
            execute("sudo", INSTALLER_GUARD, timeout=10)
            # Never stop/reinstall a daemon with active training, including another controller's job.
            running = execute(
                "run",
                "pgrep -f '[o]ptimus.training.worker_entry'",
                warn=True,
                timeout=10,
            )
            if running.ok and action == "install":
                raise OnboardingError(
                    "Training is active on this node. Stop its job before provisioning."
                )
            # Confirm selected peers are reachable through SSH at least; Gloo is checked after installation.
            self._step(operation_id, node.ip, step, "completed", identity=identity)
            remote = execute(
                "run", "mktemp -d /tmp/optimus-setup-XXXXXXXX", timeout=10
            ).stdout.strip()
            if not re.fullmatch(r"/tmp/optimus-setup-[A-Za-z0-9]+", remote):
                raise OnboardingError("Invalid remote staging directory.")
            connection.put(str(bundle), remote=remote + "/worker.tar.gz")
            execute(
                "run",
                f'tar -xzf {shlex.quote(remote+"/worker.tar.gz")} -C {shlex.quote(remote)}',
                timeout=30,
            )
            with self.lock:
                control["remote"] = remote
            connection.put(
                io.StringIO(yaml.safe_dump(config)), remote=remote + "/worker.yaml"
            )
            execute(
                "run", f'chmod 600 {shlex.quote(remote+"/worker.yaml")}', timeout=10
            )
            previous = execute(
                "run",
                "systemctl is-active --quiet optimusd.service",
                warn=True,
                timeout=10,
            )
            was_active = bool(previous.ok)
            username = node.username or request.username
            installer = f'bash {shlex.quote(remote+"/src/optimus/provisioning/installer.sh")} --source {shlex.quote(remote)} --config {shlex.quote(remote+"/worker.yaml")} --user {shlex.quote(username)} --torch-version {shlex.quote(torch_version)} --vision-version {shlex.quote(vision_version)}'
            if action != "install":
                step = "uninstall"
                self._step(operation_id, node.ip, step, "running")
                execute(
                    "sudo",
                    self._interrupt_command(remote, "run")
                    + " -- "
                    + installer
                    + " --stage "
                    + action,
                    timeout=1800,
                )
                self._step(operation_id, node.ip, step, "completed")
                was_active = (
                    False  # The approved cleanup removed the previous installation.
                )
                if action == "uninstall":
                    step = "register"
                    self._step(operation_id, node.ip, step, "running")
                    with self.lock:
                        self._check_cancel(operation_id, node.ip)
                        self._unregister(node.ip, identity["hostname"], operation_id)
                        self._step(
                            operation_id,
                            node.ip,
                            step,
                            "completed",
                            status="ready",
                            error=None,
                        )
                    return
            # Let this worker's service account use the controller's shared storage
            # (NFS checks numeric UIDs). Done here so nobody has to look up UIDs.
            service_uid = execute(
                "run", f"id -u {shlex.quote(node.username or request.username)}", timeout=10
            ).stdout.strip()
            self._append_log(
                operation_id, node.ip, self._grant_storage_access(service_uid) + "\n"
            )
            # Cleanup can reclaim the very space needed to reinstall. Uninstall
            # returns above without applying installation-only disk/RAM limits.
            step = "resources"
            self._step(operation_id, node.ip, step, "running")
            execute(
                "run",
                f'env PYTHONPATH={shlex.quote(remote + "/src")} python3 -m optimus.provisioning.resources --root {shlex.quote(config["deployment"]["install_root"])}',
                timeout=20,
            )
            self._step(operation_id, node.ip, step, "completed")
            for step in ("repository", "dependencies", "storage", "daemon"):
                self._step(operation_id, node.ip, step, "running")
                takeover = (
                    " --replace-storage"
                    if step == "storage" and getattr(request, "replace_storage", False)
                    else ""
                )
                execute(
                    "sudo",
                    self._interrupt_command(remote, "run")
                    + " -- "
                    + installer
                    + " --stage "
                    + step
                    + takeover,
                    timeout=1800 if step == "dependencies" else 180,
                )
                self._step(operation_id, node.ip, step, "completed")
            step = "verify"
            self._step(operation_id, node.ip, step, "running")
            peer_ips = [peer.ip for peer in request.nodes if peer.ip != node.ip]
            script = (
                "import socket; from optimus.provisioning.cpu import verify_cpu_build; "
                "print(verify_cpu_build()); peers="
                + repr(peer_ips)
                + "; [socket.create_connection((ip,22),timeout=5).close() for ip in peers]"
            )
            execute(
                "run",
                shlex.quote(
                    str(
                        Path(OptimusConfig.from_dict(config).worker_venv)
                        / "bin"
                        / "python"
                    )
                )
                + " -c "
                + shlex.quote(script),
                timeout=120,
            )
            self._verify(
                node.ip,
                config,
                torch_version,
                vision_version,
                cancel_check=lambda: self._check_cancel(operation_id, node.ip),
            )
            self._step(operation_id, node.ip, step, "completed")
            step = "register"
            self._step(operation_id, node.ip, step, "running")
            with self.lock:
                self._check_cancel(operation_id, node.ip)
                self._register(
                    node.ip,
                    server=config["dataset"]["nfs_server"],
                    aliases=[identity["hostname"]],
                )
                self._step(
                    operation_id, node.ip, step, "completed", status="ready", error=None
                )
        except Exception as exc:
            cancelled = (
                isinstance(exc, InstallationCancelled) or control["cancel"].is_set()
            )
            result = getattr(exc, "result", None)
            message = redact(failure_message(step, exc), sensitive)
            if cancelled:
                message = "[stop] Installation cancelled; no further steps will run on this node."
            self._append_log(
                operation_id,
                node.ip,
                (
                    f"[{step}] Command exited {getattr(result, 'exited', 'unknown')}; full output is above.\n"
                    if result is not None and not cancelled
                    else message + "\n"
                ),
            )
            if was_active and step in ("dependencies", "repository", "storage"):
                try:
                    self._append_log(
                        operation_id,
                        node.ip,
                        "[recovery] Restarting the previously active daemon.\n",
                    )
                    execute(
                        "sudo",
                        "systemctl start optimusd.service",
                        timeout=30,
                        ignore_cancel=True,
                    )
                except Exception as recovery_error:
                    recovery = redact(
                        f"[recovery] {type(recovery_error).__name__}: {recovery_error}\n",
                        sensitive,
                    )
                    self._append_log(operation_id, node.ip, recovery)
                    message += "\n" + recovery
            self._step(
                operation_id,
                node.ip,
                step,
                "cancelled" if cancelled else "failed",
                status="cancelled" if cancelled else "failed",
                error=None if cancelled else message[-8192:],
            )
            if cancelled:
                with self.lock:
                    target = next(
                        n
                        for n in self.operations[operation_id]["nodes"]
                        if n["ip"] == node.ip
                    )
                    for stage, state in target["steps"].items():
                        if state == "pending":
                            target["steps"][stage] = "skipped"
        finally:
            if connection:
                if remote:
                    try:
                        execute(
                            "sudo",
                            "rm -rf -- " + shlex.quote(remote),
                            timeout=20,
                            ignore_cancel=True,
                        )
                    except Exception:
                        pass
                connection.close()

    def _grant_storage_access(self, uid):
        """Grant ``uid`` read on datasets and write on checkpoints, when this PC is
        the storage server and owns those folders. Never fatal: storage
        verification reports any remaining permission problem precisely."""
        import shutil
        import subprocess

        if not re.fullmatch(r"\d{1,10}", uid or ""):
            return f"[storage access] Could not read the worker service UID ({uid!r}); skipped."
        cfg = self.get_cluster().config
        if not shutil.which("setfacl"):
            return (
                "[storage access] setfacl is not installed on this controller (apt install acl); "
                f"make sure UID {uid} can read datasets and write checkpoints."
            )
        notes = []
        for path, perms in (
            (cfg.dataset.controller_storage, "rX"),
            (cfg.training.checkpoint_directory, "rwX"),
        ):
            if not os.path.isdir(path) or not os.access(path, os.W_OK):
                notes.append(f"{path}: not a writable local folder on this PC; skipped")
                continue
            result = subprocess.run(
                ["setfacl", "-R", "-m", f"u:{uid}:{perms}", "-m", f"d:u:{uid}:{perms}", path],
                capture_output=True,
                text=True,
                timeout=120,
            )
            # Partial failures (files owned by other users) are expected; the
            # folder's default ACL is what new files inherit.
            top = subprocess.run(
                ["getfacl", "-cp", path], capture_output=True, text=True, timeout=20
            )
            granted = f"default:user:{uid}:" in (top.stdout or "")
            notes.append(
                f"{path}: UID {uid} {'granted ' + perms if granted else 'NOT granted: ' + (result.stderr or '').strip()[:200]}"
            )
        return "[storage access] " + "; ".join(notes)

    def _unregister(self, ip, hostname, operation_id):
        cluster = self.get_cluster()
        original = next(
            n["hostname"]
            for n in self.operations[operation_id]["nodes"]
            if n["ip"] == ip
        )
        names = {ip, hostname, hostname + ".local", original}

        def remove(data):
            data["workers"] = [
                w
                for w in data["workers"]
                if w["hostname"] not in names and w.get("ip_address") != ip
            ]

        update_data(cluster.config_path, remove)
        cluster.reload_workers(cluster.config_path)

    def _verify(self, ip, config, torch_version, vision_version, cancel_check=None):
        client = WorkerClient(
            ip,
            config["controller"]["tcp_port"],
            cluster_secret=config["cluster"]["secret"],
        )
        try:
            for attempt in range(10):
                if cancel_check:
                    cancel_check()
                try:
                    status = client.get_status(timeout=3)
                    if status.worker_id:
                        break
                except Exception:
                    if attempt == 9:
                        raise
                    time.sleep(1)
            if not status.worker_id:
                raise OnboardingError(
                    "The worker API did not return a worker identity."
                )
            client.get_resources(timeout=3)
            _, storage = client.request("GET", "/v1/storage", timeout=5)
            if (storage.get("torch_version") or "").split("+")[0] != torch_version:
                raise OnboardingError(
                    "Worker PyTorch version does not match the controller."
                )
            if (storage.get("torchvision_version") or "").split("+")[
                0
            ] != vision_version:
                raise OnboardingError(
                    "Worker torchvision version does not match the controller."
                )
            mounts = {m["target"]: m for m in storage.get("mounts", [])}
            for target in (
                config["dataset"]["worker_nfs_mount"],
                OptimusConfig.from_dict(config).worker_checkpoint_root,
            ):
                if target not in mounts:
                    raise OnboardingError(
                        "Required NFS mount was not reported by the worker."
                    )
        finally:
            client.close()

    def _register(self, ip, server, aliases=()):
        with self.lock:
            cluster = self.get_cluster()
            candidate_name = self.candidates.get(ip, {}).get("hostname", "")
            name = preferred_address(ip, candidate_name)
            known_names = {
                n.rstrip(".").lower() for n in [*aliases, candidate_name, name, ip] if n
            }
            known_names |= {n + ".local" for n in list(known_names) if "." not in n}

            def enroll(data):
                previous = next(
                    (
                        w
                        for w in data["workers"]
                        if w["hostname"].rstrip(".").lower() in known_names
                        or w.get("ip_address") == ip
                    ),
                    {},
                )
                data["workers"] = [
                    w
                    for w in data["workers"]
                    if w["hostname"].rstrip(".").lower() not in known_names
                    and w.get("ip_address") != ip
                ]
                data["workers"].append(
                    dict(
                        previous,
                        hostname=name,
                        ip_address=ip,
                        enabled=True,
                        port=data["controller"]["tcp_port"],
                    )
                )
                data["dataset"]["nfs_server"] = server

            update_data(cluster.config_path, enroll)
            cluster.reload_workers(cluster.config_path)

    def _remember(self, ip, key):
        import paramiko

        with self.lock:
            self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            path = self.state_dir / "known_hosts"
            hosts = (
                paramiko.HostKeys(str(path)) if path.exists() else paramiko.HostKeys()
            )
            hosts.add(ip, key.get_name(), key)
            fd, name = tempfile.mkstemp(dir=self.state_dir, prefix=".known-hosts-")
            os.close(fd)
            try:
                hosts.save(name)
                os.chmod(name, 0o600)
                os.replace(name, path)
            finally:
                if os.path.exists(name):
                    os.unlink(name)
