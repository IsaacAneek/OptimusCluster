"""Read-only, bounded NFS command fallback for nodes without storage diagnostics."""

import subprocess
import threading
import time

_cache = {}
_lock = threading.Lock()


def command(args):
    try:
        result = subprocess.run(
            args, capture_output=True, text=True, timeout=4, env=None
        )
        if result.returncode:
            return (
                "",
                f"{' '.join(args)} exited {result.returncode}: {(result.stderr or result.stdout).strip()}",
            )
        return result.stdout, None
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "", f"{' '.join(args)}: {type(exc).__name__}: {exc}"


def exports(hostname):
    with _lock:
        cached = _cache.get(hostname)
        if cached and time.monotonic() - cached[0] < 15:
            return cached[1]
    output, error = command(["showmount", "--exports", hostname])
    rows = []
    for line in output.splitlines():
        fields = line.strip().split(maxsplit=1)
        if fields and fields[0].startswith("/"):
            rows.append(
                dict(path=fields[0], clients=fields[1] if len(fields) > 1 else "")
            )
    result = dict(exports=rows, exports_source="showmount", fallback_error=error)
    with _lock:
        if len(_cache) >= 64:
            _cache.pop(next(iter(_cache)))
        _cache[hostname] = time.monotonic(), result
    return result
