"""Read-only node diagnostics; no SSH or optional packages required."""
import os
import platform
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def storage_inventory():
    mounts, exports, errors = [], [], []
    def unescape(value):
        return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value)
    try:
        for line in Path('/proc/self/mounts').read_text().splitlines():
            fields = line.split()
            if len(fields) >= 4 and fields[2] in ('nfs', 'nfs4'):
                mounts.append(dict(source=unescape(fields[0]), target=unescape(fields[1]),
                                   filesystem=fields[2], options=fields[3]))
    except OSError as exc:
        errors.append(str(exc))
    # Kernel's active export inventory, rather than merely configured /etc/exports.
    export_file = Path('/var/lib/nfs/etab')
    try:
        if export_file.exists():
            for line in export_file.read_text().splitlines():
                fields = line.split(maxsplit=1)
                if fields:
                    exports.append({'path': unescape(fields[0]), 'clients': fields[1] if len(fields)>1 else ''})
    except OSError as exc:
        errors.append(f'Cannot read active exports: {exc}')
    try:
        torch_version = version('torch')
    except PackageNotFoundError:
        torch_version = None
    try:
        torchvision_version = version('torchvision')
    except PackageNotFoundError:
        torchvision_version = None
    return dict(torchvision_version=torchvision_version, mounts=mounts, exports=exports, errors=errors,
                python_version=platform.python_version(), torch_version=torch_version,
                platform=platform.machine(), executable=sys.executable)


def safe_component(value):
    return bool(value and value not in ('.', '..') and re.fullmatch(r'[A-Za-z0-9_.-]+', value))


def log_tail(logs_dir, job_id, rank):
    if not safe_component(job_id) or rank < 0:
        raise ValueError('Invalid job ID or rank')
    root = Path(logs_dir).resolve()
    path = (root / f'{job_id}_rank{rank}.log').resolve()
    if path.parent != root:
        raise ValueError('Log path escapes log directory')
    with path.open('rb') as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(0, size - 32768))
        return {'text': stream.read().decode('utf-8', errors='replace'), 'truncated': size > 32768}
