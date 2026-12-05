"""Check installation resources after maintenance has reclaimed old files."""

import argparse
from pathlib import Path
import shutil


def check_resources(root, memory_file="/proc/meminfo"):
    filesystem = Path(root)
    while not filesystem.exists():
        filesystem = filesystem.parent
    free = shutil.disk_usage(filesystem).free
    memory = dict(
        line.split(":", 1)
        for line in Path(memory_file).read_text().splitlines()
        if ":" in line
    )
    available = int(memory["MemAvailable"].split()[0]) * 1024
    print(
        f"Installation filesystem: {filesystem}; free disk: {free / 1024**3:.2f} GiB; available RAM: {available / 1024**2:.0f} MiB.",
        flush=True,
    )
    if free < 2 * 1024**3:
        raise RuntimeError(
            f"Insufficient disk space on {filesystem}: {free / 1024**3:.2f} GiB available; installation requires 2 GiB. Free additional local disk space and retry."
        )
    if available < 512 * 1024**2:
        raise RuntimeError(
            f"Insufficient memory: {available / 1024**2:.0f} MiB available; installation requires 512 MiB."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    check_resources(args.root)


if __name__ == "__main__":
    main()
