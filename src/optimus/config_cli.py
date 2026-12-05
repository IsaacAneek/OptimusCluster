"""Small configuration adapter for shell installers; requires PyYAML, not torch."""

import argparse
import shlex
from optimus.cluster import OptimusConfig
from optimus.configuration import worker_settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    for key, value in worker_settings(OptimusConfig.load(args.config)).items():
        print(f"{key}={shlex.quote(str(value))}")


if __name__ == "__main__":
    main()
