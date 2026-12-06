"""
Self-healing NFS mounts for optimusd.

Workers mount the controller's dataset/checkpoint exports with ``hard`` NFS
options (safe for checkpoints), resolving the controller's mDNS name once at
mount time. When the controller's IP changes (DHCP, Wi-Fi <-> Ethernet) the
kernel keeps talking to the old address and every access blocks forever.

This monitor runs inside optimusd and:

* probes each managed mount with a timeout (in a child process, so a hung NFS
  call can never block the daemon);
* detects mounts whose kernel ``addr=`` no longer matches what the NFS server's
  name resolves to;
* remounts through a fixed, argument-less root helper
  (``/usr/local/sbin/optimus-remount``, allowed via a narrow sudoers rule that the
  installer writes), then re-checks;
* gives job submission a fast answer ("storage not responding") instead of a hang.
"""

from __future__ import annotations

import logging
import re
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("optimusd.mounts")

HELPER = "/usr/local/sbin/optimus-remount"
_NFS_TYPES = ("nfs", "nfs4")


def probe_path(path: str, timeout: float = 5.0) -> Optional[str]:
    """None if ``path`` answers a stat within ``timeout``; otherwise an error string."""
    try:
        proc = subprocess.Popen(
            ["stat", "-t", path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as exc:
        return f"cannot run stat: {exc}"
    try:
        _, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        # A process blocked on NFS may take a while to die; reap it off-thread.
        threading.Thread(target=proc.wait, daemon=True).start()
        return f"not responding after {timeout:.0f}s (NFS server unreachable?)"
    if proc.returncode != 0:
        return (err or "").strip() or f"stat exited {proc.returncode}"
    return None


def nfs_mounts(proc_mounts: str = "/proc/self/mounts") -> Dict[str, Dict[str, str]]:
    """target -> {source, options} for NFS mounts. Reading /proc never touches NFS."""
    result = {}
    try:
        with open(proc_mounts, "r", encoding="utf-8") as stream:
            for line in stream:
                fields = line.split()
                if len(fields) >= 4 and fields[2] in _NFS_TYPES:
                    target = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[1])
                    result[target] = {"source": fields[0], "options": fields[3]}
    except OSError:
        pass
    return result


def resolve(host: str, timeout: float = 6.0) -> List[str]:
    """IPv4 addresses for ``host`` (mDNS lookups can be slow; bounded by ``timeout``)."""
    if not host:
        return []
    box: Dict[str, List[str]] = {}

    def lookup():
        try:
            box["ips"] = sorted(
                {i[4][0] for i in socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)}
            )
        except OSError:
            box["ips"] = []

    thread = threading.Thread(target=lookup, daemon=True)
    thread.start()
    thread.join(timeout)
    return box.get("ips", [])


class MountMonitor:
    def __init__(
        self,
        mounts: List[str],
        nfs_server: str,
        interval: float = 30.0,
        probe_timeout: float = 5.0,
        heal_cooldown: float = 60.0,
        helper: str = HELPER,
        runner: Callable = subprocess.run,
        prober: Callable = probe_path,
        resolver: Callable = resolve,
        mount_table: Callable = nfs_mounts,
    ):
        self.mounts = [m for m in dict.fromkeys(mounts) if m]
        self.nfs_server = nfs_server
        self.interval = interval
        self.probe_timeout = probe_timeout
        self.heal_cooldown = heal_cooldown
        self.helper = helper
        self._run = runner
        self._probe = prober
        self._resolve = resolver
        self._mount_table = mount_table
        self._lock = threading.Lock()
        self._heal_lock = threading.Lock()
        self._snapshot: Dict = {"checked_at": 0, "mounts": [], "server": nfs_server}
        self._last_heal = 0.0
        self._last_heal_result: Optional[Dict] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ checks
    def check(self) -> Dict:
        server_ips = self._resolve(self.nfs_server)
        table = self._mount_table()
        with ThreadPoolExecutor(max_workers=max(1, len(self.mounts))) as pool:
            errors = dict(
                zip(self.mounts, pool.map(lambda m: self._probe(m, self.probe_timeout), self.mounts))
            )
        entries = []
        for target in self.mounts:
            info = table.get(target)
            match = re.search(r"(?:^|,)addr=([^,\s]+)", info["options"]) if info else None
            mounted_addr = match.group(1) if match else ""
            stale = bool(server_ips and mounted_addr and mounted_addr not in server_ips)
            error = errors.get(target)
            if stale:
                error = (
                    f"pinned to {mounted_addr}, but {self.nfs_server} now resolves to "
                    f"{', '.join(server_ips)}" + (f"; {error}" if error else "")
                )
            entries.append(
                dict(
                    path=target,
                    mounted=info is not None,
                    source=info["source"] if info else "",
                    mounted_addr=mounted_addr,
                    stale=stale,
                    ok=error is None,
                    error=error,
                )
            )
        snapshot = dict(
            checked_at=time.time(),
            server=self.nfs_server,
            server_ips=server_ips,
            mounts=entries,
            last_heal=self._last_heal_result,
        )
        with self._lock:
            self._snapshot = snapshot
        return snapshot

    def snapshot(self) -> Dict:
        with self._lock:
            return dict(self._snapshot, last_heal=self._last_heal_result)

    def healthy(self, snapshot: Optional[Dict] = None) -> bool:
        snapshot = snapshot or self.snapshot()
        return all(m["ok"] for m in snapshot.get("mounts", []))

    # ----------------------------------------------------------------- healing
    def heal(self, reason: str = "") -> Dict:
        """Remount via the root helper (rate-limited unless explicitly requested)."""
        with self._heal_lock:
            started = time.time()
            logger.warning(f"Remounting shared storage ({reason or 'unhealthy mounts'})")
            try:
                proc = self._run(
                    ["sudo", "-n", self.helper],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                ok = proc.returncode == 0
                output = ((proc.stdout or "") + (proc.stderr or "")).strip()
            except Exception as exc:  # timeout, sudo missing...
                ok, output = False, f"{type(exc).__name__}: {exc}"
            if not ok and "password is required" in output:
                output += (
                    f" — the remount helper is not installed/allowed; re-run worker setup "
                    f"(dashboard → Nodes → Re-initialize) to install {self.helper}."
                )
            self._last_heal = time.time()
            snapshot = self.check()
            self._last_heal_result = dict(
                at=started,
                ok=ok and self.healthy(snapshot),
                reason=reason,
                output=output[-2000:],
            )
            (logger.info if self._last_heal_result["ok"] else logger.error)(
                f"Remount {'succeeded' if self._last_heal_result['ok'] else 'failed'}: {output[-300:]}"
            )
            return dict(self._last_heal_result, snapshot=snapshot)

    def _heal_in_background(self, reason: str) -> None:
        if time.time() - self._last_heal < self.heal_cooldown or self._heal_lock.locked():
            return
        threading.Thread(target=self.heal, args=(reason,), daemon=True).start()

    def storage_problem(self, paths: List[str], timeout: float = 2.0) -> str:
        """Fast pre-job check used by the executor; never blocks longer than ``timeout``."""
        paths = [p for p in dict.fromkeys(paths) if p]
        if not paths:
            return ""
        with ThreadPoolExecutor(max_workers=len(paths)) as pool:
            failures = [
                (p, e) for p, e in zip(paths, pool.map(lambda p: self._probe(p, timeout), paths)) if e
            ]
        if not failures:
            return ""
        self._heal_in_background("job submission found unresponsive storage")
        return (
            "Shared storage is not usable on this worker: "
            + "; ".join(f"{p} {e}" for p, e in failures)
            + ". optimusd is remounting it automatically; the controller will retry."
        )

    # -------------------------------------------------------------------- loop
    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                snapshot = self.check()
                if not self.healthy(snapshot):
                    bad = [m for m in snapshot["mounts"] if not m["ok"]]
                    self._heal_in_background(
                        "; ".join(f"{m['path']}: {m['error']}" for m in bad)
                    )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(f"Mount health check failed: {exc}")

    def start(self) -> None:
        if self._thread is not None or not self.mounts:
            return
        # First check runs on the loop thread so daemon startup never blocks on NFS.
        self._thread = threading.Thread(target=self._first_then_loop, daemon=True, name="mount-health")
        self._thread.start()

    def _first_then_loop(self) -> None:
        try:
            snapshot = self.check()
            if not self.healthy(snapshot):
                self._heal_in_background("startup check")
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"Initial mount health check failed: {exc}")
        self._loop()

    def stop(self) -> None:
        self._stop.set()


def helper_script(mounts: List[str]) -> str:
    """Root helper installed at HELPER: remounts exactly these paths, takes no arguments."""
    for m in mounts:
        if not re.fullmatch(r"/[A-Za-z0-9_./-]+", m) or ".." in m.split("/"):
            raise ValueError(f"Unsafe mount path {m!r}")
    quoted = " ".join(f"'{m}'" for m in mounts)
    return f"""#!/bin/bash
# Installed by Optimus. Remounts the Optimus NFS shares from /etc/fstab, re-resolving
# the controller's mDNS name. Takes no arguments; invoked by optimusd via sudo -n.
set -u
status=0
for target in {quoted}; do
  umount -lf "$target" 2>/dev/null || true
  if timeout 45 mount "$target"; then
    echo "remounted $target"
  else
    echo "failed to mount $target" >&2
    status=1
  fi
done
exit $status
"""


def install_helper(config_path: str, user: str, helper: str = HELPER,
                   sudoers: str = "/etc/sudoers.d/optimus-remount") -> None:
    """Root-only: write the remount helper and a sudoers rule allowing just it."""
    import os
    import pwd
    import tempfile
    from optimus.cluster import OptimusConfig

    pwd.getpwnam(user)  # must exist
    if not re.fullmatch(r"[a-z_][a-z0-9_-]*\$?", user):
        raise SystemExit(f"Invalid service user {user!r}")
    config = OptimusConfig.load(config_path)
    script = helper_script([config.dataset.worker_nfs_mount, config.worker_checkpoint_root])
    os.makedirs(os.path.dirname(helper), exist_ok=True)
    with open(helper, "w", encoding="utf-8") as stream:
        stream.write(script)
    os.chown(helper, 0, 0)
    os.chmod(helper, 0o755)
    rule = f"# Installed by Optimus: optimusd may remount its NFS shares.\n{user} ALL=(root) NOPASSWD: {helper}\n"
    fd, staged = tempfile.mkstemp(dir=os.path.dirname(sudoers), prefix=".optimus-")
    with os.fdopen(fd, "w") as stream:
        stream.write(rule)
    os.chmod(staged, 0o440)
    check = subprocess.run(["visudo", "-cf", staged], capture_output=True, text=True)
    if check.returncode != 0:
        os.unlink(staged)
        raise SystemExit(f"Generated sudoers rule failed validation: {check.stderr or check.stdout}")
    os.replace(staged, sudoers)
    print(f"Installed {helper} and {sudoers} for {user}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Install the optimusd NFS remount helper (root)")
    parser.add_argument("action", choices=["install-helper"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--user", required=True)
    args = parser.parse_args()
    install_helper(args.config, args.user)
