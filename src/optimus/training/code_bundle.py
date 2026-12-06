"""
Ship the developer's training code with each job.

Workers rebuild models/datasets by importing ``"module:function"`` factory paths.
Instead of requiring those modules to be pre-installed on every worker (the old
``worker-code/`` + re-provision / ``optimus sync`` loop), the controller packs the
Python source the factories come from into a small, deterministic archive. Each
worker receives it over the authenticated REST API, verifies its SHA-256, unpacks
it into a per-digest directory and runs the training process from there, so the
code that trains is always the code on the developer's screen.

Only ``.py`` files are shipped, never data, credentials or virtualenvs. Modules that
come from installed packages (torch, torchvision, optimus, site-packages) are not
shipped: workers already have them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import shutil
import sysconfig
import tarfile
import tempfile
from typing import Iterable, List, Optional

MAX_BUNDLE_BYTES = 2_500_000  # compressed; base64 must fit the 4 MiB REST limit
MAX_FILES = 2000
SKIP_DIRS = {
    "__pycache__", ".git", ".hg", ".svn", ".venv", "venv", "env", ".env", ".tox",
    ".nox", "node_modules", "site-packages", "dist", "build", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".optimus", "runs", "logs", "checkpoints",
}
NEVER_SHIP = {"optimus", "torch", "torchvision"}


class CodeBundleError(ValueError):
    """The training code cannot be packaged; the message says why and how to fix it."""


@dataclass
class CodeBundle:
    digest: str
    archive: bytes
    files: List[str] = field(default_factory=list)
    roots: List[str] = field(default_factory=list)

    def describe(self) -> dict:
        return {"digest": self.digest, "files": list(self.files)}


def _installed_dirs() -> List[Path]:
    dirs = set()
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        value = sysconfig.get_paths().get(key)
        if value:
            dirs.add(Path(value).resolve())
    import site

    for value in list(getattr(site, "getsitepackages", lambda: [])()) + [site.getusersitepackages()]:
        if value:
            dirs.add(Path(value).resolve())
    return sorted(dirs)


def _is_installed(path: Path) -> bool:
    path = path.resolve()
    return "site-packages" in path.parts or "dist-packages" in path.parts or any(
        path == d or d in path.parents for d in _installed_dirs()
    )


def _module_location(top: str):
    """(root directory, entry path, is_package) of a top-level module, or None."""
    try:
        spec = importlib.util.find_spec(top)
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        locations = [Path(p) for p in spec.submodule_search_locations]
        if not locations:
            return None
        pkg = locations[0].resolve()
        return pkg.parent, pkg, True
    if spec.origin and spec.origin.endswith(".py"):
        origin = Path(spec.origin).resolve()
        return origin.parent, origin, False
    return None  # builtin / extension module


def _iter_sources(root: Path, entry: Path, is_package: bool) -> Iterable[Path]:
    """Python files a factory may import: its own package plus sibling modules/packages."""
    yield from _walk_package(entry) if is_package else [entry]
    for child in sorted(root.iterdir()):
        if child.name.startswith(".") or child.name in SKIP_DIRS:
            continue
        if child.is_file() and child.suffix == ".py" and not child.is_symlink():
            yield child
        elif child.is_dir() and (child / "__init__.py").is_file() and child != entry:
            yield from _walk_package(child)


def _walk_package(pkg: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(pkg):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS
        )
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if name.endswith(".py") and not path.is_symlink():
                yield path


def build_code_bundle(
    factory_paths: Iterable[Optional[str]], max_bytes: int = MAX_BUNDLE_BYTES
) -> Optional[CodeBundle]:
    """Package the local source behind ``factory_paths``; None if nothing needs shipping."""
    collected = {}
    roots = []
    for path in factory_paths:
        if not path:
            continue
        top = path.split(":", 1)[0].split(".", 1)[0]
        if top in NEVER_SHIP:
            continue
        located = _module_location(top)
        if located is None:
            continue
        root, entry, is_package = located
        if _is_installed(entry):
            continue  # installed packages are the worker environment's job
        if str(root) not in roots:
            roots.append(str(root))
        for source in _iter_sources(root, entry, is_package):
            arcname = source.resolve().relative_to(root).as_posix()
            collected.setdefault(arcname, source)
            if len(collected) > MAX_FILES:
                raise CodeBundleError(
                    f"More than {MAX_FILES} Python files found under {root}. Put your training "
                    "code in its own project folder (or a package) so Optimus ships only that."
                )
    if not collected:
        return None

    raw = io.BytesIO()
    # Deterministic archive: same sources -> same digest -> workers reuse their copy.
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for arcname in sorted(collected):
                data = collected[arcname].read_bytes()
                info = tarfile.TarInfo(arcname)
                info.size = len(data)
                info.mode = 0o644
                info.mtime = 0
                tar.addfile(info, io.BytesIO(data))
    archive = raw.getvalue()
    if len(archive) > max_bytes:
        largest = sorted(collected, key=lambda a: collected[a].stat().st_size, reverse=True)[:5]
        raise CodeBundleError(
            f"Training code bundle is {len(archive):,} bytes compressed (limit {max_bytes:,}). "
            f"Largest files: {', '.join(largest)}. Keep data and generated files out of the "
            "folder that contains your model/dataset modules."
        )
    return CodeBundle(
        digest=hashlib.sha256(archive).hexdigest(),
        archive=archive,
        files=sorted(collected),
        roots=roots,
    )


def _safe_member(member: tarfile.TarInfo) -> bool:
    name = member.name
    parts = Path(name).parts
    return (
        member.isfile()
        and name.endswith(".py")
        and not name.startswith("/")
        and ".." not in parts
        and len(parts) <= 32
    )


def install_code_bundle(archive: bytes, digest: str, code_root: str) -> Path:
    """Verify and unpack a bundle into ``code_root/<digest>`` (idempotent, atomic)."""
    if not (len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)):
        raise CodeBundleError("Invalid code bundle digest")
    actual = hashlib.sha256(archive).hexdigest()
    if actual != digest:
        raise CodeBundleError(f"Code bundle digest mismatch: expected {digest}, got {actual}")
    root = Path(code_root)
    target = root / digest
    if target.is_dir():
        return target
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".incoming-", dir=root))
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            for member in tar.getmembers():
                if not _safe_member(member):
                    raise CodeBundleError(f"Refusing unsafe bundle entry {member.name!r}")
                dest = staging / member.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                extracted = tar.extractfile(member)
                dest.write_bytes(extracted.read() if extracted else b"")
        try:
            os.replace(staging, target)
        except OSError:
            if not target.is_dir():  # lost a race with an identical upload: fine
                raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    prune_code_bundles(code_root, keep=20)
    return target


def code_bundle_dir(code_root: str, digest: str) -> Optional[Path]:
    if not (len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)):
        return None
    target = Path(code_root) / digest
    return target if target.is_dir() else None


def prune_code_bundles(code_root: str, keep: int = 20) -> None:
    root = Path(code_root)
    if not root.is_dir():
        return
    bundles = sorted(
        (p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in bundles[keep:]:
        shutil.rmtree(old, ignore_errors=True)
