"""
Prepare this PC as an Optimus controller (the dashboard's "Prepare this PC" card
and ``optimus prepare-controller``).

Replaces the README's manual sudo block. Two modes, chosen from config.yaml:

* host - this PC is the storage server: create the managed folders owned by the
  developer, export datasets (ro) and checkpoints (rw) to the LAN over NFS.
* join - another controller holds the storage (joined via an invite token):
  create local folders and mount that controller's datasets/checkpoints at the
  same paths, so dataset preparation and final-weights download work here too.

The script runs as root once (sudo password asked once, never stored). Every
step prints a ``::step::`` marker so the UI can show per-step progress.
"""

from __future__ import annotations

import getpass
import grp
import os
import re
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

EXPORTS_FILE = "/etc/exports.d/optimus.exports"
_SAFE_PATH = re.compile(r"/[A-Za-z0-9_./-]+")
_SAFE_HOST = re.compile(r"[A-Za-z0-9_.-]+")
_SAFE_CIDR = re.compile(r"\d{1,3}(\.\d{1,3}){3}/\d{1,2}")
STEP = "::step::"


def _local_ips() -> set:
    try:
        from optimus.discover import _local_interfaces

        return {i["cidr"].split("/")[0] for i in _local_interfaces()}
    except Exception:
        return set()


def is_storage_host(config) -> bool:
    """True if config.yaml names this PC as the NFS server (or names none yet)."""
    server = config.dataset.nfs_server
    if not server or server in ("localhost", config.controller.hostname, socket.gethostname()):
        return True
    if server.split(".")[0].lower() == socket.gethostname().split(".")[0].lower():
        return True
    try:
        resolved = {i[4][0] for i in socket.getaddrinfo(server, None, socket.AF_INET)}
    except OSError:
        return False
    return bool(resolved & _local_ips())


def managed_directories(config) -> Dict[str, str]:
    return {
        "datasets": config.dataset.controller_storage,
        "checkpoints": config.training.checkpoint_directory,
        "runs": config.scheduler.output_directory,
        "logs": config.logging.directory,
        "cache": config.cache.directory,
    }


def _active_exports() -> List[str]:
    try:
        text = Path("/var/lib/nfs/etab").read_text()
    except OSError:
        return []
    return [line.split()[0] for line in text.splitlines() if line.strip()]


def _nfs_mounts() -> Dict[str, str]:
    mounts = {}
    try:
        for line in Path("/proc/self/mounts").read_text().splitlines():
            fields = line.split()
            if len(fields) >= 3 and fields[2] in ("nfs", "nfs4"):
                mounts[fields[1]] = fields[0]
    except OSError:
        pass
    return mounts


def controller_status(config) -> Dict:
    """Read-only readiness report; no sudo needed."""
    mode = "host" if is_storage_host(config) else "join"
    checks = []
    for name, path in managed_directories(config).items():
        exists = os.path.isdir(path)
        writable = exists and os.access(path, os.W_OK)
        checks.append(
            dict(
                id=f"dir:{name}",
                label=f"{name} folder {path}",
                ok=writable,
                detail="ready" if writable else ("not writable" if exists else "missing"),
            )
        )
    if mode == "host":
        exports = _active_exports()
        for label, path in (
            ("datasets", config.dataset.nfs_export),
            ("checkpoints", config.training.checkpoint_nfs_export),
        ):
            ok = path in exports
            checks.append(
                dict(id=f"export:{label}", label=f"NFS export {path}", ok=ok,
                     detail="shared on the LAN" if ok else "not exported")
            )
        checks.append(
            dict(id="tool:setfacl", label="ACL tools (setfacl)", ok=bool(shutil.which("setfacl")),
                 detail="lets setup grant workers access automatically")
        )
    else:
        mounts = _nfs_mounts()
        server = config.dataset.nfs_server
        for label, path, export in (
            ("datasets", config.dataset.controller_storage, config.dataset.nfs_export),
            ("checkpoints", config.training.checkpoint_directory, config.training.checkpoint_nfs_export),
        ):
            want = f"{server}:{export}"
            ok = mounts.get(path) == want
            checks.append(
                dict(id=f"mount:{label}", label=f"{path} mounted from {want}", ok=ok,
                     detail="mounted" if ok else "not mounted")
            )
    return dict(
        mode=mode,
        ready=all(c["ok"] for c in checks if not c["id"].startswith("tool:")),
        storage_server=config.dataset.nfs_server or "this PC",
        subnet=config.network.subnet or config.discovery.subnet,
        checks=checks,
    )


def _check(value: str, pattern, what: str) -> str:
    if not pattern.fullmatch(value or ""):
        raise ValueError(f"Unsafe or missing {what}: {value!r}")
    return value


def prepare_script(config, user: Optional[str] = None, subnet: Optional[str] = None) -> str:
    """Root bash script for this PC. Inputs are validated; nothing is interpolated raw."""
    user = user or getpass.getuser()
    if not re.fullmatch(r"[a-z_][a-z0-9_-]*\$?", user) or user == "root":
        raise ValueError("Run as the (non-root) developer account that will own the data.")
    group = grp.getgrgid(os.getgid()).gr_name if user == getpass.getuser() else user
    mode = "host" if is_storage_host(config) else "join"
    dirs = [_check(p, _SAFE_PATH, "directory") for p in managed_directories(config).values()]
    lines = [
        "set -Eeuo pipefail",
        "export DEBIAN_FRONTEND=noninteractive",
        f"step() {{ echo '{STEP}' \"$1\"; }}",
        "need_pkgs=()",
    ]
    if mode == "host":
        subnet = _check(subnet or config.network.subnet or config.discovery.subnet, _SAFE_CIDR, "LAN subnet (Generate config.yaml first)")
        ds_export = _check(config.dataset.nfs_export, _SAFE_PATH, "dataset export")
        ck_export = _check(config.training.checkpoint_nfs_export, _SAFE_PATH, "checkpoint export")
        lines += [
            "step packages",
            "command -v exportfs >/dev/null || need_pkgs+=(nfs-kernel-server)",
            "command -v setfacl >/dev/null || need_pkgs+=(acl)",
            'if [ ${#need_pkgs[@]} -gt 0 ]; then apt-get update -q && apt-get install -y -q "${need_pkgs[@]}"; fi',
            "step directories",
        ]
        lines += [f"install -d -m 0755 -o {user} -g {group} '{d}'" for d in dirs]
        lines += [
            "step exports",
            "install -d -m 0755 /etc/exports.d",
            f"cat > {EXPORTS_FILE} <<'EOF'",
            "# Managed by Optimus (Prepare this PC). Workers mount datasets read-only.",
            f"{ds_export} {subnet}(ro,sync,no_subtree_check,root_squash)",
            f"{ck_export} {subnet}(rw,sync,no_subtree_check,root_squash)",
            "EOF",
            "step nfs-server",
            "systemctl enable --now nfs-server 2>/dev/null || systemctl enable --now nfs-kernel-server",
            "exportfs -ra",
            "step verify",
            f"exportfs -v | grep -F '{ds_export}'",
            f"exportfs -v | grep -F '{ck_export}'",
        ]
    else:
        server = _check(config.dataset.nfs_server, _SAFE_HOST, "storage server")
        pairs = [
            (_check(config.dataset.nfs_export, _SAFE_PATH, "dataset export"), _check(config.dataset.controller_storage, _SAFE_PATH, "datasets folder")),
            (_check(config.training.checkpoint_nfs_export, _SAFE_PATH, "checkpoint export"), _check(config.training.checkpoint_directory, _SAFE_PATH, "checkpoints folder")),
        ]
        mounted = {target for _, target in pairs}
        lines += [
            "step packages",
            "command -v mount.nfs >/dev/null || need_pkgs+=(nfs-common)",
            'if [ ${#need_pkgs[@]} -gt 0 ]; then apt-get update -q && apt-get install -y -q "${need_pkgs[@]}"; fi',
            "step directories",
        ]
        lines += [f"install -d -m 0755 -o {user} -g {group} '{d}'" for d in dirs if d not in mounted]
        lines += [f"install -d -m 0755 '{t}'" for _, t in pairs]
        entries = "\\n".join(
            f"{server}:{export} {target} nfs rw,hard,_netdev,nofail,x-systemd.automount,x-systemd.idle-timeout=120 0 0"
            for export, target in pairs
        )
        lines += [
            "step mounts",
            "[ -e /etc/fstab.optimus-controller.bak ] || cp /etc/fstab /etc/fstab.optimus-controller.bak",
            "sed -i '/^# BEGIN OPTIMUS CONTROLLER$/,/^# END OPTIMUS CONTROLLER$/d' /etc/fstab",
            f"printf '# BEGIN OPTIMUS CONTROLLER\\n{entries}\\n# END OPTIMUS CONTROLLER\\n' >> /etc/fstab",
            "systemctl daemon-reload",
        ]
        for _, target in pairs:
            lines.append(
                f"findmnt -rn -M '{target}' >/dev/null && umount -lf '{target}' || true; timeout 45 mount '{target}'"
            )
        lines += ["step verify"] + [f"findmnt -rn -M '{t}'" for _, t in pairs]
    lines.append("step done")
    return "\n".join(lines) + "\n"


def _parse_steps(output: str, ok: bool) -> List[Dict]:
    names = [line.split(STEP, 1)[1].strip() for line in output.splitlines() if line.startswith(STEP)]
    steps = []
    for i, name in enumerate(names):
        if name == "done":
            continue
        finished = i < len(names) - 1 or ok
        steps.append(dict(name=name, status="completed" if finished else "failed"))
    return steps


def run_prepare(config, sudo_password: Optional[str] = None, interactive: bool = False,
                timeout: int = 900) -> Dict:
    """Run the setup script with sudo. ``interactive`` lets sudo prompt on the TTY."""
    script = prepare_script(config)
    if interactive:
        proc = subprocess.run(["sudo", "bash", "-c", script], text=True, timeout=timeout)
        return dict(ok=proc.returncode == 0, output="", steps=[])
    if sudo_password:
        cmd, stdin = ["sudo", "-S", "-p", "", "bash", "-c", script], sudo_password + "\n"
    else:
        cmd, stdin = ["sudo", "-n", "bash", "-c", script], ""
    try:
        proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(ok=False, output="Timed out preparing the controller.", steps=[])
    output = (proc.stdout or "") + (proc.stderr or "")
    if sudo_password:
        output = output.replace(sudo_password, "********")
    ok = proc.returncode == 0
    error = ""
    if not ok:
        if "incorrect password" in output or "Sorry, try again" in output:
            error = "Incorrect sudo password."
        elif "a password is required" in output:
            error = "sudo needs your password: enter it and try again."
        else:
            error = "Setup failed; see the output below."
    return dict(ok=ok, error=error, output=output[-20000:], steps=_parse_steps(output, ok))
