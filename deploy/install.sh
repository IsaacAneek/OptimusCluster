#!/usr/bin/env bash
# Manual entry point for the same single-worker installer used by Fabric.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$REPO_DIR/src/optimus/provisioning/installer.sh" --source "$REPO_DIR" "$@"
