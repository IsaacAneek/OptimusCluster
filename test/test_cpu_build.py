"""CPU policy must reject GPU builds even on machines with no visible GPU."""

import os
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from optimus.provisioning import cpu


def builds(
    cuda=None,
    hip=None,
    compiled=False,
    torch_version="2.5.0+cpu",
    vision_version="0.20.0+cpu",
    gloo=True,
):
    torch = SimpleNamespace(
        __version__=torch_version,
        version=SimpleNamespace(cuda=cuda, hip=hip),
        backends=SimpleNamespace(cuda=SimpleNamespace(is_built=lambda: compiled)),
        cuda=SimpleNamespace(is_available=lambda: False),
        distributed=SimpleNamespace(
            is_available=lambda: True, is_gloo_available=lambda: gloo
        ),
    )
    return torch, SimpleNamespace(__version__=vision_version)


@pytest.mark.parametrize(
    "options",
    [
        dict(cuda="12.6"),
        dict(hip="6.2"),
        dict(compiled=True),
        dict(torch_version="2.5.0+cu126"),
        dict(vision_version="0.20.0+cu126"),
    ],
)
def test_rejects_gpu_builds_without_gpu_hardware(options):
    torch, vision = builds(**options)
    assert not torch.cuda.is_available()
    with pytest.raises(RuntimeError, match="CPU-only PyTorch required"):
        cpu.verify_cpu_build(torch, vision)


@pytest.mark.parametrize("suffix", ["", "+cpu"])
def test_accepts_cpu_builds_with_or_without_cpu_version_suffix(suffix):
    torch, vision = builds(
        torch_version="2.5.0" + suffix, vision_version="0.20.0" + suffix
    )
    result = cpu.verify_cpu_build(
        torch, vision, torch_version="2.5.0", vision_version="0.20.0"
    )
    assert result["build"] == "cpu" and result["cuda"] is None and result["hip"] is None


def test_requires_gloo_and_pinned_versions():
    torch, vision = builds(gloo=False)
    with pytest.raises(RuntimeError, match="Gloo"):
        cpu.verify_cpu_build(torch, vision)
    torch, vision = builds()
    with pytest.raises(RuntimeError, match="version mismatch"):
        cpu.verify_cpu_build(torch, vision, torch_version="2.6.0")


def test_install_replaces_existing_build_using_cpu_index_only(monkeypatch):
    monkeypatch.setenv("PIP_EXTRA_INDEX_URL", "https://gpu.example/simple")
    monkeypatch.setenv("PIP_FIND_LINKS", "/tmp/gpu-wheels")
    monkeypatch.setenv("PIP_CONFIG_FILE", "/tmp/gpu-pip.conf")
    monkeypatch.setenv("PIP_NO_INDEX", "true")
    run = Mock()
    monkeypatch.setattr(cpu.subprocess, "run", run)
    cpu.install_cpu("2.5.0+cu126", "0.20.0+cpu")
    assert run.call_count == 2
    bootstrap = run.call_args_list[0]
    bootstrap_command = bootstrap.args[0]
    assert bootstrap_command[:3] == [cpu.sys.executable, "-m", "pip"]
    assert (
        bootstrap_command[bootstrap_command.index("--index-url") + 1] == cpu.PYPI_INDEX
    )
    assert "pip>=24.3" in bootstrap_command and "--upgrade" in bootstrap_command
    assert bootstrap.kwargs["env"]["PIP_CONFIG_FILE"] == os.devnull
    assert "PIP_EXTRA_INDEX_URL" not in bootstrap.kwargs["env"]
    assert "capture_output" not in bootstrap.kwargs
    args, kwargs = run.call_args
    command = args[0]
    assert command[command.index("--index-url") + 1] == cpu.CPU_INDEX
    assert "--force-reinstall" in command and "--only-binary=:all:" in command
    assert "torch==2.5.0" in command and "torchvision==0.20.0" in command
    assert "--extra-index-url" not in command
    assert kwargs["env"]["PIP_CONFIG_FILE"] == os.devnull
    assert (
        "PIP_EXTRA_INDEX_URL" not in kwargs["env"]
        and "PIP_FIND_LINKS" not in kwargs["env"]
    )
    assert kwargs["check"] is True
    assert (
        "stdout" not in kwargs
        and "stderr" not in kwargs
        and "capture_output" not in kwargs
    )


def test_missing_cpu_wheel_fails_without_fallback(monkeypatch):
    run = Mock(side_effect=[None, subprocess.CalledProcessError(1, ["pip"])])
    monkeypatch.setattr(cpu.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        cpu.install_cpu("2.5.0", "0.20.0")
    assert run.call_count == 2
    assert (
        run.call_args.args[0][run.call_args.args[0].index("--index-url") + 1]
        == cpu.CPU_INDEX
    )


def test_pip_upgrade_failure_stops_before_installing_torch(monkeypatch):
    run = Mock(side_effect=subprocess.CalledProcessError(1, ["pip"]))
    monkeypatch.setattr(cpu.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        cpu.install_cpu("2.5.0", "0.20.0")
    assert run.call_count == 1
    assert not any(value.startswith("torch==") for value in run.call_args.args[0])


def test_daemon_rejects_gpu_build_before_binding(monkeypatch):
    from optimus.worker.optimusd import OptimusDaemon

    monkeypatch.setattr(
        cpu,
        "verify_cpu_build",
        Mock(side_effect=RuntimeError("CPU-only PyTorch required")),
    )
    daemon = object.__new__(OptimusDaemon)
    daemon.server = Mock()
    with pytest.raises(RuntimeError, match="CPU-only"):
        daemon.start()
    daemon.server.start.assert_not_called()
