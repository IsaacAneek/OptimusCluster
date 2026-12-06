"""Approved worker cleanup and ownership tracking for a canonical deployment."""

import argparse
import json
import os
from pathlib import Path
import pwd
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit, unquote

from optimus.cluster import OptimusConfig

APT_PACKAGES = (
    "git",
    "python3-venv",
    "python3-pip",
    "python3-yaml",
    "nfs-common",
    "avahi-utils",
    "libopenblas0",
    "libgomp1",
)
SERVICES = ("optimusd.service", "optimus-worker.service", "optimus.service")
MANIFEST = ".optimus-installation.json"
INSTALL_BASES = (Path("/opt"), Path("/home"))
UNIT_DIRECTORY = Path("/etc/systemd/system")
EXPORT_TABLE = Path("/var/lib/nfs/etab")
WORKER_CONFIG_PATH = Path("/etc/optimus/config.yaml")
REMOUNT_HELPER_FILES = (Path("/usr/local/sbin/optimus-remount"), Path("/etc/sudoers.d/optimus-remount"))


def safe_root(value, user_home=None, deployment=False):
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts or len(path.parts) < 3:
        raise ValueError(f"Unsafe installation root: {value}")
    if str(path) in ("/usr/local", "/var/lib", "/var/cache", "/etc/systemd", user_home):
        raise ValueError(f"Refusing a shared system/user directory: {path}")
    if path.resolve() != path:
        raise ValueError(f"Refusing a symlinked deployment path: {path}")
    if deployment and not any(base in path.parents for base in INSTALL_BASES):
        raise ValueError(
            f"Deployment root must be below /opt or a service user home: {path}"
        )
    if deployment and path.parts[1] == "home" and len(path.parts) < 4:
        raise ValueError(f"Refusing to remove an entire home directory: {path}")
    return path


def installed_packages():
    result = subprocess.run(
        ["dpkg-query", "-W", "-f=${Package}\t${db:Status-Status}\n"],
        check=False,
        capture_output=True,
        text=True,
    )
    if getattr(result, "returncode", 0):
        print(result.stderr, file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(
            result.returncode, result.args, output=result.stdout, stderr=result.stderr
        )
    return {
        line.split("\t")[0]
        for line in result.stdout.splitlines()
        if line.endswith("\tinstalled")
    }


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def snapshot(config, destination, previous=None):
    root = safe_root(config.deployment.install_root, deployment=True)
    old = read_json(root / MANIFEST)
    earlier = read_json(previous) if previous else {}
    present = installed_packages()
    prior = (
        set(old.get("apt_packages", [])) | set(earlier.get("apt_packages", []))
    ) & set(APT_PACKAGES)
    Path(destination).write_text(
        json.dumps(dict(present=sorted(present), owned=sorted(prior)))
    )
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / MANIFEST
    manifest.write_text(
        json.dumps(
            dict(
                root=str(root),
                apt_packages=sorted(prior | (set(APT_PACKAGES) - present)),
            )
        )
    )
    manifest.chmod(0o600)


def record(config, snapshot_path, bootstrap_yaml=False):
    root = safe_root(config.deployment.install_root, deployment=True)
    before = read_json(snapshot_path)
    owned = (set(installed_packages()) - set(before["present"])) & set(APT_PACKAGES)
    owned.update(set(before.get("owned", [])) & set(APT_PACKAGES))
    if bootstrap_yaml:
        owned.add("python3-yaml")
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / MANIFEST
    manifest.write_text(
        json.dumps(
            dict(
                root=str(root),
                apt_packages=sorted(owned),
                config=config.deployment.worker_config,
                services=sorted(
                    set(SERVICES) | {Path(config.deployment.service_unit).name}
                ),
            )
        )
    )
    manifest.chmod(0o600)


def mount_inventory():
    def decode(text):
        return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), text)

    mounts = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        head, tail = line.split(" - ", 1)
        mounts.append(dict(target=decode(head.split()[4]), filesystem=tail.split()[0]))
    return mounts


def inside(path, root):
    return path == root or root in path.parents


def legacy_partial_install(root, has_optimus_unit=False):
    """Recognize pre-manifest venvs without treating arbitrary files as owned."""
    allowed = {
        "venv",
        "repo",
        "code",
        "datasets",
        "checkpoints",
        "cache",
        "logs",
        "runs",
        "dataset-cache",
        MANIFEST,
    }
    if any(p.name not in allowed for p in root.iterdir()):
        return False
    venv = root / "venv"
    cfg = venv / "pyvenv.cfg"
    if venv.is_symlink() or cfg.is_symlink() or not cfg.is_file():
        return False
    metadata = dict(
        line.split("=", 1) for line in cfg.read_text().splitlines() if "=" in line
    )
    metadata = {key.strip(): value.strip() for key, value in metadata.items()}
    if not metadata.get("home") or not metadata.get("version"):
        return False
    command = shlex.split(metadata.get("command", ""))
    # Python 3.11+ records the exact creation command and destination. Older
    # venvs additionally require an existing, recognized Optimus service.
    return ("-m" in command and "venv" in command and str(venv) in command) or (
        not command and has_optimus_unit
    )


def remove_owned_packages(owned):
    packages = sorted(set(owned) & set(APT_PACKAGES) & installed_packages())
    if not packages:
        print(
            "No Optimus-owned OS packages recorded; keeping shared system packages.",
            flush=True,
        )
        return
    simulation = subprocess.run(
        ["apt-get", "--simulate", "remove", "--no-auto-remove", *packages],
        check=False,
        capture_output=True,
        text=True,
    )
    print(simulation.stdout, flush=True)
    if getattr(simulation, "stderr", ""):
        print(simulation.stderr, file=sys.stderr, flush=True)
    if getattr(simulation, "returncode", 0):
        raise subprocess.CalledProcessError(
            simulation.returncode,
            simulation.args,
            output=simulation.stdout,
            stderr=simulation.stderr,
        )
    removed = {
        line.split()[1].split(":")[0]
        for line in simulation.stdout.splitlines()
        if line.startswith("Remv ")
    }
    if not removed <= set(packages):
        print(
            f"Keeping shared OS packages: removal would also remove {sorted(removed - set(packages))}.",
            flush=True,
        )
        return
    subprocess.run(
        ["apt-get", "remove", "-y", "--no-auto-remove", *packages], check=True
    )


def cleanup(config, user, remove_packages=True, fstab_path="/etc/fstab", previous=None):
    account = pwd.getpwnam(user)
    root = safe_root(config.deployment.install_root, account.pw_dir, deployment=True)
    roots = {root}
    owned = read_json(root / MANIFEST)
    claimed = owned.get("root") == str(root)
    if previous:
        Path(previous).write_text(json.dumps(owned))
    units = set(SERVICES) | {Path(config.deployment.service_unit).name}
    if any(not re.fullmatch(r"optimus[a-zA-Z0-9_-]*\.service", name) for name in units):
        raise ValueError("Only Optimus service units can be uninstalled.")
    targets = {config.dataset.worker_nfs_mount, config.worker_checkpoint_root}
    config_files = {Path(config.deployment.worker_config)}
    interpreters = set()
    has_optimus_unit = False
    for name in units:
        unit = UNIT_DIRECTORY / name
        if not unit.is_file():
            continue
        text = unit.read_text()
        if "optimus" not in text.lower():
            raise ValueError(f"Refusing an unrelated unit: {unit}")
        has_optimus_unit = has_optimus_unit or any(
            marker in text
            for marker in (
                "optimus.worker.optimusd",
                "optimus/worker/optimusd.py",
                "/bin/optimusd",
            )
        )
        working = None
        for line in text.splitlines():
            if line.startswith("WorkingDirectory="):
                working = Path(line.split("=", 1)[1].strip())
            if line.startswith("ExecStart="):
                args = shlex.split(line.split("=", 1)[1])
                if args and "python" in Path(args[0]).name:
                    interpreters.add(args[0])
                if "--config" in args:
                    config_files.add(Path(args[args.index("--config") + 1]))
        if working and inside(working, root) and "optimus.worker.optimusd" in text:
            claimed = True
        # Legacy clones are removable only when an Optimus unit references them.
        for name in ("OptimusDL", "OptimusCluster", "optimus"):
            legacy = Path(account.pw_dir) / name
            if (
                working
                and inside(working, legacy)
                and (legacy / "src/optimus").is_dir()
            ):
                roots.add(safe_root(str(legacy), account.pw_dir, deployment=True))
    for file in config_files:
        if file.is_file():
            old = OptimusConfig.load(str(file))
            targets.update((old.dataset.worker_nfs_mount, old.worker_checkpoint_root))
            if (
                old.cache.directory == "/var/cache/optimus"
                and Path(old.cache.directory).is_dir()
            ):
                roots.add(safe_root(old.cache.directory))
            if (
                old.worker_log_root == "/var/log/optimus"
                and Path(old.worker_log_root).is_dir()
            ):
                roots.add(safe_root(old.worker_log_root))
    user_cache = Path(account.pw_dir) / ".cache/optimus"
    if has_optimus_unit and (user_cache / "cache.db").is_file():
        roots.add(safe_root(str(user_cache), deployment=True))
    if root.exists() and any(root.iterdir()) and not claimed:
        if list(root.glob("venv/lib/python*/site-packages/optimus")):
            claimed = True
        elif legacy_partial_install(root, has_optimus_unit):
            print(
                f"Recognized a legacy partial Optimus installation at {root}; cleanup is covered by the approved maintenance plan.",
                flush=True,
            )
            claimed = True
        else:
            raise ValueError(
                f"{root} is nonempty but has no Optimus ownership record, service, installed package, or recognizable legacy venv. Contents: {', '.join(sorted(p.name for p in root.iterdir()))}. Refusing deletion of unidentified files."
            )
    fstab = Path(fstab_path)
    original = fstab.read_text()
    block = re.search(r"(?ms)^# BEGIN OPTIMUS\n.*?^# END OPTIMUS\n?", original)
    if block:
        targets.update(
            line.split()[1]
            for line in block[0].splitlines()
            if line and not line.startswith("#") and len(line.split()) > 1
        )
    targets = {str(safe_root(t, account.pw_dir)) for t in targets}
    # Never erase a local server's exported data as part of worker maintenance.
    etab = EXPORT_TABLE
    if etab.is_file():
        for line in etab.read_text().splitlines():
            exported = Path(line.split()[0]) if line.split() else Path("/")
            if any(inside(exported, r) for r in roots):
                raise ValueError(
                    f"{exported} is an active NFS export. Migrate/remove that export before worker cleanup."
                )
    for name in sorted(units):
        loaded = subprocess.run(
            ["systemctl", "show", name, "-p", "LoadState", "--value"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if loaded != "not-found":
            subprocess.run(["systemctl", "disable", "--now", name], check=True)
    # systemd stops service children. Refuse to delete files if unmanaged training remains.
    jobs = subprocess.run(
        ["pgrep", "-u", user, "-f", "[o]ptimus.training.worker_entry"], check=False
    )
    if jobs.returncode == 0:
        raise RuntimeError(
            "An Optimus training process is still active; stop it before deleting this node."
        )
    if jobs.returncode != 1:
        raise RuntimeError(
            f"Unable to check training processes (pgrep exit {jobs.returncode})."
        )
    mounts = [
        m
        for m in mount_inventory()
        if m["target"] in targets or any(inside(Path(m["target"]), r) for r in roots)
    ]
    for mount in sorted(
        mounts, key=lambda m: len(Path(m["target"]).parts), reverse=True
    ):
        if mount["filesystem"] not in ("nfs", "nfs4"):
            raise ValueError(
                f'Refusing to unmount/delete non-NFS mounted storage at {mount["target"]}.'
            )
        subprocess.run(["umount", "--", mount["target"]], check=True)
    if any(
        m["target"] in targets or any(inside(Path(m["target"]), r) for r in roots)
        for m in mount_inventory()
    ):
        raise RuntimeError(
            "Managed mounts are still active; refusing filesystem deletion."
        )
    text = re.sub(r"(?ms)^# BEGIN OPTIMUS\n.*?^# END OPTIMUS\n?", "", original)
    text = (
        "\n".join(
            line
            for line in text.splitlines()
            if not (
                line.strip()
                and not line.lstrip().startswith("#")
                and len(line.split()) > 2
                and line.split()[1] in targets
                and line.split()[2] in ("nfs", "nfs4")
            )
        )
        + "\n"
    )
    if text != original:
        fd, temp = tempfile.mkstemp(dir=fstab.parent, prefix=".optimus-uninstall-")
        with os.fdopen(fd, "w") as stream:
            stream.write(text)
        os.chmod(temp, 0o644)
        os.replace(temp, fstab)
    # Remove only legacy global distributions proven to originate in these roots.
    probe = "import importlib.metadata as m,json;d=m.distribution('optimus');print(json.dumps({'path':str(d.locate_file('')),'source':json.loads(d.read_text('direct_url.json') or '{}').get('url','')}))"
    for interpreter in interpreters:
        if (
            any(inside(Path(interpreter), r) for r in roots)
            or not Path(interpreter).is_file()
        ):
            continue
        result = subprocess.run(
            ["runuser", "-u", user, "--", interpreter, "-c", probe],
            text=True,
            capture_output=True,
        )
        if result.returncode == 0:
            info = json.loads(result.stdout)
            source = urlsplit(info["source"])
            if source.scheme == "file" and any(
                inside(Path(unquote(source.path)), r) for r in roots
            ):
                prefix = (
                    ["runuser", "-u", user, "--"]
                    if inside(Path(info["path"]), Path(account.pw_dir))
                    else []
                )
                subprocess.run(
                    [
                        *prefix,
                        interpreter,
                        "-m",
                        "pip",
                        "uninstall",
                        "-y",
                        "--break-system-packages",
                        "optimus",
                    ],
                    check=True,
                )
    if remove_packages:
        remove_owned_packages(owned.get("apt_packages", []))
    for name in units:
        (UNIT_DIRECTORY / name).unlink(missing_ok=True)
        override = UNIT_DIRECTORY / (name + ".d")
        if override.is_dir() and not override.is_symlink():
            shutil.rmtree(override)
    subprocess.run(["systemctl", "daemon-reload"], check=True)
    # optimusd's NFS remount helper and its sudoers rule (see worker.mount_health).
    for helper_file in REMOUNT_HELPER_FILES:
        helper_file.unlink(missing_ok=True)
    for file in config_files:
        if any(inside(file, r) for r in roots):
            continue
        if file == WORKER_CONFIG_PATH or any(inside(file, r) for r in roots):
            file.unlink(missing_ok=True)
            if file == WORKER_CONFIG_PATH:
                try:
                    file.parent.rmdir()
                except OSError:
                    pass
    for directory in roots:
        if directory.exists():
            print(f"Removing local Optimus directory: {directory}", flush=True)
            shutil.rmtree(directory)
    for target in targets:
        path = Path(target)
        if path.is_dir():
            try:
                path.rmdir()  # Never recursively erase old mountpoint contents.
            except OSError:
                print(f"Preserved nonempty legacy mountpoint {target}.", flush=True)
    if not remove_packages:
        # A stopped/failed re-initialization must retain package ownership even
        # if cancellation happens before the new checkout/dependency stages.
        root.mkdir(parents=True, exist_ok=True)
        retained = root / MANIFEST
        retained.write_text(json.dumps(dict(owned, root=str(root))))
        retained.chmod(0o600)
    else:
        fstab.with_name("fstab.optimus.bak").unlink(missing_ok=True)
    print("Optimus cleanup completed; NFS server data was not deleted.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("snapshot", "record", "uninstall", "reinitialize")
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--snapshot")
    parser.add_argument("--previous")
    parser.add_argument("--bootstrap-yaml", action="store_true")
    parser.add_argument("--approved", action="store_true")
    args = parser.parse_args()
    config = OptimusConfig.load(args.config)
    if args.action == "snapshot":
        snapshot(config, args.snapshot, args.previous)
    elif args.action == "record":
        record(config, args.snapshot, args.bootstrap_yaml)
    else:
        if not args.approved or os.geteuid() != 0:
            parser.error("Cleanup requires root and explicit --approved confirmation.")
        cleanup(
            config,
            args.user,
            remove_packages=args.action == "uninstall",
            previous=args.previous,
        )


if __name__ == "__main__":
    main()
