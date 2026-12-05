"""Bounded process and file log snapshots used by the controller and workers."""

from collections import deque
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import threading

TAIL_BYTES = 65536


class ProcessLogs(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = deque()
        self.size = 0
        self.truncated = False
        self.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )

    def emit(self, record):
        line = self.format(record) + "\n"
        self.lines.append(line)
        self.size += len(line)
        while self.size > TAIL_BYTES and self.lines:
            self.size -= len(self.lines.popleft())
            self.truncated = True

    def snapshot(self):
        with self.lock:
            return dict(text="".join(self.lines), truncated=self.truncated)


_capture = None
_lock = threading.Lock()


def install_capture():
    global _capture
    with _lock:
        if _capture is None:
            _capture = ProcessLogs()
            logging.getLogger().addHandler(_capture)
            # Uvicorn configures these loggers with propagation disabled.
            logging.getLogger("uvicorn").addHandler(_capture)
            logging.getLogger("uvicorn.access").addHandler(_capture)
            logging.getLogger("optimus").setLevel(logging.INFO)
        return _capture


def install_worker_file(logs_dir):
    root = Path(logs_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "optimusd.log"
    handler = RotatingFileHandler(path, maxBytes=5 * 1024 * 1024, backupCount=3)
    os.chmod(path, 0o600)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    )
    logging.getLogger().addHandler(handler)
    install_capture()
    return handler


def tail_file(path):
    with Path(path).open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(0, size - TAIL_BYTES))
        return dict(
            text=stream.read().decode("utf-8", errors="replace"),
            truncated=size > TAIL_BYTES,
        )


def node_logs(logs_dir, source="daemon"):
    root = Path(logs_dir).resolve()
    sources = [{"id": "daemon", "label": "Daemon / service"}]
    if root.is_dir():
        files = [
            p
            for p in root.glob("*_rank*.log")
            if re.fullmatch(r"[A-Za-z0-9_.-]+_rank[0-9]+\.log", p.name)
            and not p.is_symlink()
            and p.is_file()
        ]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        sources += [{"id": p.name, "label": p.name} for p in files[:64]]
    if source not in {s["id"] for s in sources}:
        raise ValueError("Unknown log source; select a source reported by this node.")
    path = root / ("optimusd.log" if source == "daemon" else source)
    if path.is_symlink():
        raise ValueError("Symbolic links are not valid log sources.")
    if source == "daemon" and not path.is_file():
        result = install_capture().snapshot()
    else:
        result = tail_file(path)
    return dict(result, source=source, sources=sources)
