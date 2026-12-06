#!/usr/bin/env bash
# Single-worker installation. Run as root, directly or through Fabric's sudo.
# Fabric supplies the bundle and configuration; this script owns worker state.
set -Eeuo pipefail
trap 'result=$?; echo "Installer failed at line $LINENO (exit $result): $BASH_COMMAND" >&2; exit "$result"' ERR
SOURCE= CONFIG= SERVICE_USER= TORCH_VERSION= VISION_VERSION= STAGE=all REPLACE_STORAGE=
while [ $# -gt 0 ]; do
  case "$1" in
    --source) SOURCE="$2"; shift;;
    --config) CONFIG="$2"; shift;;
    --user) SERVICE_USER="$2"; shift;;
    --torch-version) TORCH_VERSION="$2"; shift;;
    --vision-version) VISION_VERSION="$2"; shift;;
    --stage) STAGE="$2"; shift;;
    --replace-storage) REPLACE_STORAGE=--replace-storage;;
    --help|-h) echo 'Usage: sudo install.sh --source PATH --config PATH --user USER --torch-version VERSION --vision-version VERSION [--stage dependencies|repository|storage|daemon|uninstall|reinitialize|all] [--replace-storage]'; exit 0;;
    *) echo "Unknown argument: $1" >&2; exit 2;;
  esac
  shift
done
[ "$(id -u)" = 0 ] || { echo 'Run the worker installer with sudo.' >&2; exit 1; }
[ -d "$SOURCE/src/optimus" ] && [ -f "$CONFIG" ] || { echo 'Source bundle and config are required.' >&2; exit 1; }
[ "$(id -u "$SERVICE_USER")" != 0 ] || { echo 'Use a non-root worker service account.' >&2; exit 1; }
[[ "$SERVICE_USER" =~ ^[a-z_][a-z0-9_-]*\$?$ ]] && id "$SERVICE_USER" >/dev/null
case "$STAGE" in dependencies|repository|storage|daemon|uninstall|reinitialize|all) ;; *) echo 'Invalid stage' >&2; exit 2;; esac
HOME_DIR="$(getent passwd "$SERVICE_USER" | cut -d: -f6)"
GROUP="$(id -gn "$SERVICE_USER")"
# Bootstrap only the YAML reader; configuration imports do not load torch.
python3 -c 'import yaml' 2>/dev/null || { apt-get update; apt-get install -y python3-yaml; touch "$SOURCE/bootstrap-yaml"; }
eval "$(PYTHONPATH="$SOURCE/src" python3 -m optimus.config_cli --config "$CONFIG")"
as_worker() { runuser -u "$SERVICE_USER" -- "$@"; }
if [ "$STAGE" = uninstall ] || [ "$STAGE" = reinitialize ]; then
  PYTHONPATH="$SOURCE/src" python3 -m optimus.provisioning.lifecycle "$STAGE" --config "$CONFIG" --user "$SERVICE_USER" --approved --previous "$SOURCE/previous-installation.json"
  exit 0
fi
if [ "$STAGE" = all ] || [ "$STAGE" = repository ]; then
  PYTHONPATH="$SOURCE/src" python3 -m optimus.provisioning.repository --config "$CONFIG" --source "$SOURCE" --user "$SERVICE_USER"
  [ "$STAGE" != repository ] || exit 0
fi
if [ "$STAGE" = all ] || [ "$STAGE" = dependencies ]; then
  [ -n "$TORCH_VERSION" ] && [ -n "$VISION_VERSION" ] || { echo 'Pinned torch and torchvision versions are required.' >&2; exit 1; }
  if pgrep -f '[o]ptimus.training.worker_entry' >/dev/null; then
    echo 'Training is active; stop the job before reinstalling this worker.' >&2; exit 1
  fi
  systemctl stop optimusd.service 2>/dev/null || true
  PYTHONPATH="$SOURCE/src" python3 -m optimus.provisioning.lifecycle snapshot --config "$CONFIG" --user "$SERVICE_USER" --snapshot "$SOURCE/apt-before.json" --previous "$SOURCE/previous-installation.json"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get install --reinstall -y git python3 python3-venv python3-pip nfs-common avahi-utils libopenblas0 libgomp1
  BOOTSTRAP_FLAG=()
  [ ! -f "$SOURCE/bootstrap-yaml" ] || BOOTSTRAP_FLAG=(--bootstrap-yaml)
  PYTHONPATH="$SOURCE/src" python3 -m optimus.provisioning.lifecycle record --config "$CONFIG" --user "$SERVICE_USER" --snapshot "$SOURCE/apt-before.json" "${BOOTSTRAP_FLAG[@]}"
  mkdir -p "$INSTALL_ROOT"
  python3 -m venv "$VENV"
  PYTHONPATH="$SOURCE/src" PYTHONUNBUFFERED=1 "$VENV/bin/python" -m optimus.provisioning.cpu --install --torch-version "$TORCH_VERSION" --vision-version "$VISION_VERSION"
  PYTHONUNBUFFERED=1 "$VENV/bin/python" -m pip install --no-cache-dir --progress-bar off --disable-pip-version-check pyyaml psutil protobuf
  install -d -m 0755 "$(dirname "$WORKER_CONFIG")"
  install -m 0640 -o root -g "$GROUP" "$CONFIG" "$WORKER_CONFIG"
  # Latest checkout is authoritative; framework builds remain pinned and CPU-only.
  "$VENV/bin/python" -m pip install --no-cache-dir --disable-pip-version-check --no-deps --force-reinstall "$REPO_DIR"
  PYTHONPATH="$SOURCE/src" "$VENV/bin/python" -m optimus.provisioning.cpu --torch-version "$TORCH_VERSION" --vision-version "$VISION_VERSION"
  # Training factories ship in the explicit, controller-built code bundle.
  install -d -m 0755 "$WORKDIR"
  if [ -d "$SOURCE/code" ]; then cp -a "$SOURCE/code/." "$WORKDIR/"; fi
  if [ -d "$REPO_DIR/worker-code" ]; then cp -a "$REPO_DIR/worker-code/." "$WORKDIR/"; fi
  if [ -d "$REPO_DIR/examples" ]; then install -d "$WORKDIR/examples"; cp -a "$REPO_DIR/examples/." "$WORKDIR/examples/"; fi
fi
[ -x "$VENV/bin/python" ] || { echo 'Dependencies must be installed first.' >&2; exit 1; }
if [ "$STAGE" = all ] || [ "$STAGE" = storage ]; then
  "$VENV/bin/python" -m optimus.provisioning.worker_setup "$WORKER_CONFIG" "$SERVICE_USER" $REPLACE_STORAGE
fi
if [ "$STAGE" = all ] || [ "$STAGE" = daemon ]; then
  install -d -m 0755 "$(dirname "$UNIT_DEST")"
  cat > "$UNIT_DEST" <<UNIT
[Unit]
Description=Optimus worker daemon
After=network-online.target
Wants=network-online.target
RequiresMountsFor=$DATA_MOUNT $CKPT_MOUNT
[Service]
Type=simple
User=$SERVICE_USER
WorkingDirectory=$WORKDIR
Environment=PYTHONPATH=$WORKDIR
Environment=HOME=$HOME_DIR
ExecStart=$VENV/bin/python -m optimus.worker.optimusd --config $WORKER_CONFIG
Restart=on-failure
RestartSec=3
UMask=0027
[Install]
WantedBy=multi-user.target
UNIT
  # Narrow, argument-less root helper so optimusd can heal stale NFS mounts itself.
  "$VENV/bin/python" -m optimus.worker.mount_health install-helper --config "$WORKER_CONFIG" --user "$SERVICE_USER"
  systemctl disable --now optimus-worker.service 2>/dev/null || true
  systemctl daemon-reload
  systemctl enable optimusd.service
  systemctl restart optimusd.service
  systemctl is-active --quiet optimusd.service
fi
