"""Install official CPU wheels and reject accelerator-enabled PyTorch builds."""

import argparse
import importlib
import json
import os
import re
import subprocess
import sys

CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PYPI_INDEX = "https://pypi.org/simple"


def base_version(value):
    value = value.split("+", 1)[0]
    if not re.fullmatch(r"[0-9][A-Za-z0-9.!]*", value):
        raise ValueError(f"Invalid pinned package version: {value!r}")
    return value


def install_cpu(torch_version, vision_version):
    # Disable pip configuration and inherited alternate indexes/find-links so
    # another source cannot supply a GPU wheel. Proxy/CA environment is retained.
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("PIP_")
    }
    env.update(PIP_CONFIG_FILE=os.devnull, PYTHONUNBUFFERED="1")
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--progress-bar",
        "off",
        "--index-url",
        CPU_INDEX,
        "--only-binary=:all:",
        "--force-reinstall",
        "--no-cache-dir",
        f"torch=={base_version(torch_version)}",
        f"torchvision=={base_version(vision_version)}",
    ]
    # Debian's venv seed can contain an old pip that rejects otherwise valid
    # hyphen/underscore names in modern wheel metadata (typing_extensions).
    # Bootstrap only pip from PyPI; framework wheels still use CPU_INDEX alone.
    print("Upgrading virtualenv pip before resolving CPU wheels", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--progress-bar",
            "off",
            "--index-url",
            PYPI_INDEX,
            "--only-binary=:all:",
            "--no-cache-dir",
            "--upgrade",
            "pip>=24.3",
        ],
        env=env,
        check=True,
    )
    print(f"Installing CPU-only PyTorch wheels from {CPU_INDEX}", flush=True)
    # Inherit stdout/stderr so Fabric's node console receives the entire output.
    subprocess.run(command, env=env, check=True)


def verify_cpu_build(
    torch_module=None, vision_module=None, torch_version=None, vision_version=None
):
    torch = (
        torch_module if torch_module is not None else importlib.import_module("torch")
    )
    vision = (
        vision_module
        if vision_module is not None
        else importlib.import_module("torchvision")
    )
    cuda = getattr(torch.version, "cuda", None)
    hip = getattr(torch.version, "hip", None)
    cuda_built = torch.backends.cuda.is_built()
    versions = {"torch": str(torch.__version__), "torchvision": str(vision.__version__)}
    accelerator_labels = any(
        re.search(r"\+(?:cu[0-9]|rocm)", value, re.I) for value in versions.values()
    )
    if cuda is not None or hip is not None or cuda_built or accelerator_labels:
        raise RuntimeError(
            f"CPU-only PyTorch required; installed torch={versions['torch']}, "
            f"torchvision={versions['torchvision']}, CUDA build={cuda}, "
            f"ROCm build={hip}, CUDA compiled={cuda_built}. Reinstall from {CPU_INDEX}."
        )
    for package, expected in (
        ("torch", torch_version),
        ("torchvision", vision_version),
    ):
        if expected and base_version(versions[package]) != base_version(expected):
            raise RuntimeError(
                f"{package} version mismatch: expected {base_version(expected)}, installed {versions[package]}"
            )
    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_gloo_available()
    ):
        raise RuntimeError(
            f"CPU PyTorch {versions['torch']} lacks required distributed Gloo support."
        )
    return dict(versions, build="cpu", cuda=cuda, hip=hip, gloo=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--torch-version")
    parser.add_argument("--vision-version")
    args = parser.parse_args()
    if args.install:
        if not args.torch_version or not args.vision_version:
            parser.error(
                "--install requires pinned --torch-version and --vision-version"
            )
        install_cpu(args.torch_version, args.vision_version)
    print(
        json.dumps(
            verify_cpu_build(
                torch_version=args.torch_version, vision_version=args.vision_version
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
