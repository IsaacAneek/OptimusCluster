"""Run one remote installer process group and interrupt it with SIGINT."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess


@contextmanager
def locked(state):
    with state.with_suffix(".lock").open("a") as stream:
        os.chmod(stream.name, 0o600)
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def process_start(pid):
    # The start time prevents a stale record from signalling a reused PID.
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def run(state, command):
    state = Path(state)
    # Non-interactive SSH shells can inherit SIGINT ignored. Restore it before
    # creating the new session so bash, apt, pip and their children receive it.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    with locked(state):
        if state.with_suffix(".stop").exists():
            print("Installation cancelled before command started.", flush=True)
            return 130
        child = subprocess.Popen(command, start_new_session=True)
        try:
            started = process_start(child.pid)
        except FileNotFoundError:
            started = None
        temporary = state.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(pid=child.pid, started=started)))
        temporary.chmod(0o600)
        temporary.replace(state)
    try:
        result = child.wait()
        return result if result >= 0 else 128 - result
    finally:
        with locked(state):
            state.unlink(missing_ok=True)


def interrupt(state):
    state = Path(state)
    with locked(state):
        stop = state.with_suffix(".stop")
        stop.touch(mode=0o600)
        if not state.exists():
            return "Stop requested; no installer command is running."
        record = json.loads(state.read_text())
        pid = int(record["pid"])
        if pid <= 1:
            raise RuntimeError("Invalid installer process group; refused to signal it.")
        try:
            started = process_start(pid)
            if (
                not record["started"]
                or started != record["started"]
                or os.getpgid(pid) != pid
            ):
                raise RuntimeError(
                    "Installer process identity changed; refused to signal it."
                )
            os.killpg(pid, signal.SIGINT)
        except ProcessLookupError:
            return "Installer command already exited; subsequent steps are cancelled."
        except FileNotFoundError:
            return "Installer command already exited; subsequent steps are cancelled."
        return f"Sent SIGINT (Ctrl+C) to installer process group {pid}."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("run", "signal"):
        command_parser = actions.add_parser(action)
        command_parser.add_argument("--state-file", required=True)
        if action == "run":
            command_parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "signal":
        print(interrupt(args.state_file), flush=True)
        return 0
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("run requires an installer command after --")
    return run(args.state_file, command)


if __name__ == "__main__":
    raise SystemExit(main())
