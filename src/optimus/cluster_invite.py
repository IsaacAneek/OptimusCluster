"""
Invite another developer's PC into an existing cluster.

``make_invite`` packs what a second controller needs (cluster secret, worker
list, storage server and export paths) into one copy-paste token. ``join``
writes a config.yaml on the new PC from that token. The token contains the
cluster secret: treat it like a password.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
import socket
from typing import Any, Dict

from optimus.cluster import OptimusConfig
from optimus.configuration import config_path, preferred_address, read_data, save_data
from optimus.paths import managed_layout

PREFIX = "optimus1."


class InviteError(ValueError):
    pass


def make_invite(config: OptimusConfig) -> str:
    if not config.cluster.secret:
        raise InviteError("This cluster has no secret yet. Generate config.yaml first.")
    workers = [
        {
            "hostname": w.hostname,
            "port": w.port,
            "worker_id": w.worker_id,
            "ip_address": w.ip_address,
        }
        for w in config.workers
        if w.enabled
    ]
    if not workers:
        raise InviteError("No workers are configured yet; configure workers before inviting.")
    payload = {
        "v": 1,
        "cluster": {"name": config.cluster.name, "secret": config.cluster.secret},
        "invited_by": config.controller.hostname,
        "tcp_port": config.controller.tcp_port,
        "install_root": config.deployment.install_root,
        "storage": {
            "nfs_server": config.dataset.nfs_server or config.controller.hostname,
            "nfs_export": config.dataset.nfs_export,
            "checkpoint_nfs_export": config.training.checkpoint_nfs_export,
        },
        "workers": workers,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode()
    return PREFIX + base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_invite(token: str) -> Dict[str, Any]:
    token = (token or "").strip()
    if not token.startswith(PREFIX):
        raise InviteError("Not an Optimus invite token (it should start with 'optimus1.').")
    body = token[len(PREFIX):]
    try:
        data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    except Exception as exc:
        raise InviteError(f"Invite token is damaged: {exc}") from exc
    if data.get("v") != 1 or not data.get("cluster", {}).get("secret") or not data.get("workers"):
        raise InviteError("Invite token is incomplete or from an unsupported Optimus version.")
    return data


def join(token: str, path=None, force: bool = False) -> Dict[str, Any]:
    """Write this PC's config.yaml from an invite. Returns a short summary."""
    from optimus import discover

    invite = decode_invite(token)
    target = config_path(path)
    data = read_data(target)
    if (
        target.is_file()
        and not force
        and data["workers"]
        and data["cluster"]["secret"] != invite["cluster"]["secret"]
    ):
        raise InviteError(
            f"{target} already configures a different cluster. Re-run with force to replace it."
        )
    data["cluster"].update(name=invite["cluster"]["name"], secret=invite["cluster"]["secret"])
    data["controller"]["tcp_port"] = invite["tcp_port"]
    data["deployment"]["install_root"] = invite["install_root"]
    for section, values in managed_layout(invite["install_root"]).items():
        data[section].update(values)
    data["dataset"].update(
        nfs_server=invite["storage"]["nfs_server"], nfs_export=invite["storage"]["nfs_export"]
    )
    data["training"]["checkpoint_nfs_export"] = invite["storage"]["checkpoint_nfs_export"]
    data["workers"] = [
        dict(w, enabled=True, port=w.get("port") or invite["tcp_port"]) for w in invite["workers"]
    ]
    try:
        network = discover.detect_network(data["discovery"]["interface"])
    except Exception:
        network = {k: "" for k in ("interface", "address", "subnet", "gateway")}
    network["detected_at"] = datetime.now(timezone.utc).isoformat()
    network.setdefault("gateway_hostname", "")
    data["network"] = network
    data["discovery"]["subnet"] = network.get("subnet", "")
    data["controller"]["hostname"] = (
        preferred_address(network["address"], socket.gethostname())
        if network.get("address")
        else socket.gethostname()
    )
    save_data(target, data)
    return {
        "config_path": str(target),
        "cluster_name": invite["cluster"]["name"],
        "invited_by": invite.get("invited_by", ""),
        "storage_server": invite["storage"]["nfs_server"],
        "workers": [w["hostname"] for w in invite["workers"]],
    }
