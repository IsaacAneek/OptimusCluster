"""Worker-local, idempotent NFS and directory setup, invoked by installer.sh."""

import os, pathlib, pwd, re, socket, subprocess, sys, tempfile
from dataclasses import asdict
from optimus.cluster import OptimusConfig
from optimus.configuration import worker_settings

STORAGE_ACCESS_CHECK = """import os, sys, tempfile
p, mode = sys.argv[1:]
info = os.stat(p)
identity = (f'uid={os.getuid()} gid={os.getgid()} groups={os.getgroups()}; '
            f'directory owner={info.st_uid}:{info.st_gid} mode={info.st_mode & 0o7777:o}')
print(f'NFS access check ({mode}): {p}; {identity}', flush=True)
try:
    with os.scandir(p) as entries:
        list(entries)
    sample = next((os.path.join(base, n) for base, dirs, names in os.walk(p) for n in names), None)
    if sample:
        with open(sample, 'rb') as stream:
            stream.read(1)
    if mode == 'rw':
        with tempfile.NamedTemporaryFile(dir=p, prefix='.optimus-check-') as stream:
            stream.write(b'optimus-check')
            stream.flush()
            os.fsync(stream.fileno())
except PermissionError as exc:
    raise SystemExit(f'NFS {mode} access denied at {exc.filename or p}: {identity}. '
                     'On the NFS server, grant this worker user UID or shared GID access '
                     'to the export (including checkpoint write permission); '
                     'check export options and ACLs. Changing the local mount directory '
                     'does not fix server-side permissions.')
"""


def _is_mounted(target):
    """True if ``target`` is a mountpoint. Uses the mount table, never stat(), so a
    dead hard NFS mount cannot hang setup (``mountpoint -q`` would)."""
    return subprocess.run(["findmnt", "-rn", "-M", target], capture_output=True).returncode == 0


def configure_storage(config, user, fstab_path="/etc/fstab", replace_storage=False):
    model = OptimusConfig.from_dict(config) if isinstance(config, dict) else config
    config = asdict(model)
    settings = worker_settings(model)
    account = pwd.getpwnam(user)
    dataset = config["dataset"]
    training = config["training"]
    cache = config["cache"]
    logging = config["logging"]
    server = dataset.get("nfs_server")
    if not server:
        raise SystemExit(
            "dataset.nfs_server is required. Prepare dataset/checkpoint exports on the storage server first."
        )
    mounts = [
        (dataset["nfs_export"], dataset["worker_nfs_mount"], "ro"),
        (
            training["checkpoint_nfs_export"],
            model.worker_checkpoint_root,
            "rw",
        ),
    ]
    for key in ("directory", "database"):
        path = cache.get(key)
        if path:
            folder = pathlib.Path(path if key == "directory" else os.path.dirname(path))
            folder.mkdir(parents=True, exist_ok=True)
            os.chown(folder, account.pw_uid, account.pw_gid)
    logdir = pathlib.Path(settings["LOG_DIR"])
    logdir.mkdir(parents=True, exist_ok=True)
    os.chown(logdir, account.pw_uid, account.pw_gid)
    fstab = pathlib.Path(fstab_path)
    original = fstab.read_text()
    # Remove our managed block and old entries at these dedicated mount points.
    clean = re.sub(r"(?ms)^# BEGIN OPTIMUS\n.*?^# END OPTIMUS\n?", "", original)
    targets = {target for _, target, _ in mounts}
    lines = [
        line
        for line in clean.splitlines()
        if not (
            line.strip()
            and not line.lstrip().startswith("#")
            and len(line.split()) > 1
            and line.split()[1] in targets
        )
    ]
    entries = []
    for export, target, mode in mounts:
        source = f"{server}:{export}"
        active = subprocess.run(
            ["findmnt", "-rn", "-M", target, "-o", "SOURCE"],
            text=True,
            capture_output=True,
        )
        if active.returncode == 0 and active.stdout.strip() != source:
            if not replace_storage:
                raise SystemExit(
                    f"{target} is mounted from {active.stdout.strip()}; refusing to replace an active storage source. "
                    "If this worker belonged to another controller, use 'Take over' in the dashboard."
                )
            # Deliberate take-over from another controller: detach the old share
            # (lazy, so a dead server cannot hang us). Its data stays on that server.
            print(f"Take-over: detaching {target} from {active.stdout.strip()}", flush=True)
            subprocess.run(["umount", "-lf", target], check=False)
        # Never stat a path with a mount on it (a dead hard NFS mount would hang);
        # a mountpoint already exists, so only create/inspect unmounted paths.
        if active.returncode != 0 or replace_storage and active.stdout.strip() != source:
            pathlib.Path(target).mkdir(parents=True, exist_ok=True)
        if active.returncode != 0 and any(pathlib.Path(target).iterdir()):
            raise SystemExit(
                f"{target} contains local files; refusing to hide them behind an NFS mount. Move or preserve them explicitly first."
            )
        entries.append(
            f"{source} {target} nfs {mode},hard,_netdev,nofail,x-systemd.automount,x-systemd.idle-timeout=120 0 0"
        )
    text = (
        "\n".join(lines).rstrip()
        + "\n# BEGIN OPTIMUS\n"
        + "\n".join(entries)
        + "\n# END OPTIMUS\n"
    )
    if text != original:
        backup = fstab.with_name("fstab.optimus.bak")
        if not backup.exists():
            backup.write_text(original)
            backup.chmod(0o600)
        fd, name = tempfile.mkstemp(dir=fstab.parent, prefix=".fstab-optimus-")
        with os.fdopen(fd, "w") as stream:
            stream.write(text)
        os.chmod(name, 0o644)
        os.replace(name, fstab)
    resolved_server_ips = set()
    try:
        resolved_server_ips = {
            info[4][0]
            for info in socket.getaddrinfo(server, None, socket.AF_INET, socket.SOCK_STREAM)
        }
    except OSError:
        pass

    for export, target, mode in mounts:
        is_mounted = _is_mounted(target)
        if is_mounted and resolved_server_ips:
            opts_proc = subprocess.run(
                ["findmnt", "-rn", "-M", target, "-o", "OPTIONS"],
                text=True,
                capture_output=True,
            )
            match = re.search(r"(?:^|,)addr=([^,\s]+)", opts_proc.stdout or "")
            if match and match.group(1) not in resolved_server_ips:
                # Kernel NFS client is pinned to an old IP after server DHCP/interface switch.
                subprocess.run(["umount", "-lf", target], check=False)
                is_mounted = False
        if not is_mounted:
            subprocess.run(["timeout", "45", "mount", target], check=True)
        kind = subprocess.check_output(
            ["findmnt", "-rn", "-M", target, "-o", "FSTYPE"], text=True
        ).strip()
        if kind not in ("nfs", "nfs4"):
            raise SystemExit(f"{target} is not an NFS mount")
        # Verify under the same user that will run optimusd, including NFS UID mapping.
        subprocess.run(
            [
                "timeout",
                "20",
                "runuser",
                "-u",
                user,
                "--",
                sys.executable,
                "-c",
                STORAGE_ACCESS_CHECK,
                target,
                mode,
            ],
            check=True,
        )


if __name__ == "__main__":
    configure_storage(
        OptimusConfig.load(sys.argv[1]),
        sys.argv[2],
        replace_storage="--replace-storage" in sys.argv[3:],
    )
