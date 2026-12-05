"""Exercise real SIGINT delivery to installer children, not just UI state."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest.mock import Mock

import pytest

from optimus.provisioning.interrupt import interrupt


def command(state, *args):
    return [
        sys.executable,
        "-m",
        "optimus.provisioning.interrupt",
        "run",
        "--state-file",
        str(state),
        "--",
        *args,
    ]


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert predicate()


def test_sigint_reaches_installer_and_child_but_not_other_process(tmp_path):
    state = tmp_path / "process.json"
    program = """
import signal,sys,time
from pathlib import Path
root=Path(sys.argv[1]); name=sys.argv[2]
def stop(sig, frame):
    (root/(name+'.interrupted')).write_text(str(sig))
    raise SystemExit(130)
signal.signal(signal.SIGINT,stop)
if name=='installer':
    import subprocess
    subprocess.Popen([sys.executable,'-c',sys.argv[3],str(root),'package-manager'])
(root/(name+'.ready')).touch()
while True: time.sleep(.05)
"""
    process = subprocess.Popen(
        command(
            state, sys.executable, "-c", program, str(tmp_path), "installer", program
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    other = subprocess.Popen(
        [sys.executable, "-c", "import time;time.sleep(60)"], start_new_session=True
    )
    pgid = None
    try:
        wait_for(
            lambda: state.exists() and (tmp_path / "package-manager.ready").exists()
        )
        pgid = json.loads(state.read_text())["pid"]
        assert "Sent SIGINT" in interrupt(state)
        process.communicate(timeout=5)
        wait_for(lambda: (tmp_path / "package-manager.interrupted").exists())
        assert process.returncode == 130
        assert (tmp_path / "installer.interrupted").read_text() == str(signal.SIGINT)
        assert (tmp_path / "package-manager.interrupted").read_text() == str(
            signal.SIGINT
        )
        assert other.poll() is None
    finally:
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)
        other.terminate()
        other.wait(timeout=5)


def test_stop_before_launch_prevents_the_command_from_starting(tmp_path):
    state = tmp_path / "process.json"
    target = tmp_path / "should-not-exist"
    interrupt(state)
    result = subprocess.run(
        command(
            state,
            sys.executable,
            "-c",
            f"from pathlib import Path;Path({str(target)!r}).touch()",
        ),
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 130
    assert not target.exists()


def test_stale_pid_cannot_signal_an_unrelated_process(tmp_path, monkeypatch):
    state = tmp_path / "process.json"
    state.write_text(json.dumps(dict(pid=os.getpid(), started="not-this-process")))
    kill = Mock()
    monkeypatch.setattr("optimus.provisioning.interrupt.os.killpg", kill)
    with pytest.raises(RuntimeError, match="identity changed"):
        interrupt(state)
    kill.assert_not_called()
