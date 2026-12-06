<div align="center">

<img src="assets/logo.svg" alt="Optimus logo" width="140" />

# Optimus

### Turn a shelf of Raspberry Pis into one training machine.

**Write normal PyTorch. Point it at your cluster. Optimus handles the rest: finding nodes, shipping data, running DDP, surviving crashes.**

<br/>

![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DDP%20%2B%20Gloo-EE4C2C?logo=pytorch&logoColor=white)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-5-C51A4A?logo=raspberrypi&logoColor=white)
![Control plane](https://img.shields.io/badge/control%20plane-REST%2FJSON-0f62fe)
![Dependencies](https://img.shields.io/badge/worker%20daemon-stdlib%20only-success)
![Status](https://img.shields.io/badge/status-MVP%20prototype-orange)

</div>

---

<div align="center">

*No Kubernetes. No Ray. No Slurm. No GPU.*
*Just a controller, a few cheap boards, and a Python script.*

</div>

<br/>

## Why Optimus?

Training across several small machines usually means learning a cluster scheduler first. With Optimus the controller is a Python library you import, and each worker runs one tiny daemon, `optimusd`, speaking plain HTTP and JSON. Training itself is stock PyTorch `DistributedDataParallel` over Gloo, so your model code stays ordinary.

- **Small SDK:** `Optimus`, `Dataset`, `Trainer`. Describe the job, call `fit()`, get weights back.
- **Locality-aware scheduling:** ranks go to the healthiest nodes, preferring ones that already hold your data.
- **Fail-stop recovery:** if a node drops mid-run, the group is rescheduled and resumed from the last atomic checkpoint.
- **Live dashboard:** worker health, jobs, checkpoints, and a one-click LAN scan.
- **Honest failures:** real tracebacks come back to your terminal; no silent fake data.

---

## Quick start

Two roles: the **controller** (your workstation, where your script runs) and **workers** (Pis running `optimusd`). Three steps:

```bash
# 1. controller: install
sudo apt-get install -y iproute2 nmap avahi-utils nfs-kernel-server python3-pip python3-venv
sudo install -d -m 0755 -o "$USER" -g "$(id -gn)" /opt/optimus
git clone https://github.com/ISaacaneek/OptimusCluster.git /opt/optimus/repo
cd /opt/optimus/repo
python3 -m venv /opt/optimus/venv
source /opt/optimus/venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e .

# 2. controller: open the dashboard (see "Install workers")
optimus dashboard

# 3. dashboard: Generate config.yaml → Storage & data → Prepare this PC (asks for sudo once)
# 4. dashboard: LAN discovery → Scan LAN → select Pis → Configure selected
```

Then run an example from any directory: `python example/train_cifar10.py --epochs 3 --workers 2`.
The config is found automatically, the dataset is downloaded to a local cache and copied to shared storage, and the example's model code is shipped to the workers with the job.

A second developer PC joins the same Pis with an invite instead of a new setup: **LAN discovery → Share this cluster → Create invite token** on the first PC, then **Join cluster** (or `optimus join <token>`) and **Prepare this PC** on the second.

> [!IMPORTANT]
> All machines must share a LAN and run the **same PyTorch version** (Gloo requires it). Raspberry Pi 5 with 64-bit Raspberry Pi OS is what Optimus is built and tested on.

---

## Installation

### System packages

| apt package | provides | used for |
|---|---|---|
| `iproute2` | `ip` | reading controller addresses, interfaces, and real default gateways |
| `nmap` | `nmap` | scanning the LAN for `optimusd` (port 45870) |
| `avahi-utils` | `avahi-resolve` | resolving IPs to `.local` names |
| `nfs-kernel-server` | NFS server | controller only: shares datasets and checkpoints |

> [!NOTE]
> Missing tools fail gracefully. Without `nmap`, discovery stops with an install hint. Without `avahi-utils`, names fall back to `getent`/reverse DNS (possibly bare IPs) with a warning. `deploy/install.sh` installs these on workers for you.

### Controller & NFS mounts

Install as in the quick start, then click **Storage & data → Prepare this PC** in the localhost dashboard (or run `optimus prepare-controller`). It asks for your sudo password once, installs `nfs-kernel-server`/`acl` if missing, creates the five canonical directories owned by you, exports `datasets` (read-only) and `checkpoints` (read-write) to the detected LAN subnet, and shows a per-step result. On a PC that joined another developer's cluster it mounts that controller's shares at the same paths instead. `optimus prepare-controller --print-script` shows the exact root script.

Worker NFS permissions are handled during worker setup: Optimus reads each worker's service-account UID and grants it read access to datasets and write access to checkpoints with ACLs (the folders are owned by you, so no extra sudo is needed).

The equivalent manual steps, for reference:

```bash
# 1. Create canonical directories owned by your controller user
sudo mkdir -p /opt/optimus/datasets /opt/optimus/checkpoints /opt/optimus/cache /opt/optimus/logs /opt/optimus/runs
sudo chown -R "$USER:$USER" /opt/optimus/datasets /opt/optimus/checkpoints /opt/optimus/cache /opt/optimus/logs /opt/optimus/runs

# 2. Export datasets (read-only) and checkpoints (read-write) via NFS
sudo tee /etc/exports.d/optimus.exports <<'EOF'
/opt/optimus/datasets    192.168.0.0/24(ro,sync,no_subtree_check,root_squash)
/opt/optimus/checkpoints 192.168.0.0/24(rw,sync,no_subtree_check,root_squash)
EOF
sudo exportfs -ra && sudo systemctl restart nfs-kernel-server

# 3. Verify exports on the controller
showmount -e localhost
```

NFS access uses worker user IDs and groups, not just matching usernames. Storage verification runs as the service user and reports its UID/GID, directory ownership and mode when access is denied.

**mDNS hostnames & IP changes heal themselves.** Worker `/etc/fstab` entries use the controller's mDNS `.local` hostname with `x-systemd.automount,x-systemd.idle-timeout=120`. If the controller's IP changes (DHCP, Ethernet → Wi-Fi), the kernel keeps using the old address. `optimusd` checks its mounts every 30 seconds with a timeout, notices a mount pinned to an old IP or not responding, and remounts through a fixed root helper (`/usr/local/sbin/optimus-remount`, allowed by a one-line sudoers rule the installer writes). Job submission checks storage first and is rejected in seconds with a clear reason instead of hanging. The **Nodes** cards show a red badge with **Remount**, and `optimus remount` remains for manual use.

Verify controller & cluster readiness at any time with:

```bash
optimus doctor
```

### Install workers

The controller runs **Fabric**, which connects over SSH, uploads an installation bundle, invokes the worker installer, and collects progress. The **installer runs on each worker** and owns dependencies, directories, mounts, and systemd configuration. `optimusd` runs on workers after setup; the controller does not need to run it unless it is also a worker.

**CPU-only worker builds are enforced.** Provisioning first upgrades pip inside the worker virtual environment from PyPI (`pip>=24.3`) so older Debian pip versions do not reject modern wheel metadata names such as `typing_extensions`. It then installs the pinned torch/torchvision pair from the [official CPU wheel index](https://pytorch.org/get-started/previous-versions/), using `https://download.pytorch.org/whl/cpu` exclusively. It disables inherited pip indexes/configuration, requires binary wheels, and force-reinstalls the pair so an existing GPU build cannot satisfy the version requirement. If no CPU wheel matches the worker's architecture/Python/version, setup fails with pip's actual error; there is no GPU or PyPI fallback for these packages. Installation, final verification, and daemon startup check CUDA/ROCm build metadata and compiled CUDA support, plus distributed Gloo availability. A `+cpu` version suffix is not required because some CPU wheels omit it. Existing workers must be reprovisioned to replace their installed builds.

Each worker workflow has a **Stop** button. It sends SIGINT (Ctrl+C) over a separate SSH channel to that node's isolated installer process group, including its package-manager children. Pending steps are skipped and the node becomes **cancelled** after its command exits; other nodes continue. A queued node is cancelled before installation starts. The UI remains **stopping** while a command handles the interrupt and reports signal-delivery errors with a retry action. As with Ctrl+C, completed changes are retained. A previously active daemon is restarted when dependency/storage setup is interrupted. Stopping requires the same localhost and same-origin access as provisioning.

1. Prepare each Pi with a supported **64-bit Debian/Raspberry Pi OS/Ubuntu**, a non-root login account, networking, SSH enabled, sudo access, Python 3.9+, at least 512 MB available RAM, and at least 2 GB free disk. Workers need package repository/PyPI access during installation, and matching ARM64 builds of the controller's torch/torchvision releases must be available.
2. Prepare dataset and checkpoint exports on this controller using the controller/storage instructions above. **Generate config.yaml** selects the current controller as the default NFS server, replacing any previous storage hostname. Existing exports, files and worker mounts are not migrated. Provisioning reads the NFS server exclusively from the canonical configuration; the Fabric popup does not offer a storage override.
3. Install/update Optimus on the controller with `pip install -e .` (includes Fabric). Start the dashboard on **localhost**, then click the highlighted **Generate config.yaml** button. Open **LAN discovery** to see the candidates; **Scan LAN** can refresh them independently. SSH candidates and existing daemons are listed separately; scanning does not enroll candidates or rewrite the worker list.
4. Select the intended Pis and choose **Configure selected**. Compare unknown SHA-256 SSH host fingerprints through a trusted channel and accept each intended host. Changed host keys block provisioning until you verify the machine and correct its known-host entry.
5. Enter a shared SSH username/password, optional per-node username overrides, and a separate sudo password if necessary. Leave the SSH password empty to use your SSH agent/default local keys. Provisioning requires the localhost dashboard on this PC, or a localhost connection through an SSH tunnel; the LAN-facing dashboard cannot invoke SSH installation. Passwords stay in controller memory for the operation, are cleared from the form after submission, and are excluded from progress, logs, and configuration.
6. Start setup using the NFS server from `config.yaml`. Per-node workflows show **SSH → preflight → resource check → repository sync → dependencies → storage → daemon → verification → registration**, with a spinning active step, elapsed times, live stdout/stderr, and exact command errors. Select a step or **All output**, pause/follow the console, or download the installation log. Existing training processes block reinstallation.
7. Successful workers are merged into `config.yaml` individually and appear in cluster views. Failed workers retain their failed step and a diagnostic; select them again to retry with fresh credentials. Installation continues while navigating between views, but restarting the controller interrupts it. The MVP uses one controller process (`uvicorn` without multiple `--workers`).

Unknown host keys are remembered **after successful SSH authentication** in controller-local `.optimus/known_hosts`; existing `~/.ssh/known_hosts` entries are also checked. Credentials are never stored there. Candidate scans/fingerprint inspections expire after 15 minutes. At most 16 nodes may be selected per operation; at most three install concurrently.

With the default `deployment` settings, the installer creates `/opt/optimus/venv`, copies explicitly supplied training modules into `/opt/optimus/code`, installs `/etc/optimus/config.yaml`, and creates `optimusd.service`. It pins torch/torchvision to the controller's release versions, mounts datasets read-only and checkpoints read/write with hard NFS mounts, and validates storage as the actual service user. It refuses to replace another active mount source or hide existing local files. It reconciles a managed `/etc/fstab` block and retains a backup. NFS UID/GID and export permissions must allow the worker account to read datasets and write checkpoints.

Your training code is **shipped with every job** (see "Write your own job"), so nothing needs to be installed on workers for it. `worker-code/` remains supported for modules you want permanently installed on every worker.

**Taking over workers from another controller.** If a Pi still runs `optimusd` for a different controller (for example after you move to a new PC), **Scan LAN** labels it *Managed by &lt;controller&gt;*. Select it and tick **Take over these workers** in the configure dialog: setup detaches its old NFS shares (lazily, so a dead old controller cannot hang it; data on that controller is untouched) and points it at this PC.

For a manual install on one worker from a local repository clone, use the same installer through its wrapper:

```bash
sudo bash deploy/install.sh --config config.yaml --user pi \
  --torch-version <controller-torch-release> \
  --vision-version <controller-torchvision-release>
```

The wrapper supplies the source directory; the packaged installer is `src/optimus/provisioning/installer.sh`. It requires explicit versions and a worker-appropriate configuration. Do not pass a workstation-specific mount directory as the worker checkpoint path; use `training.worker_checkpoint_directory` for the dashboard workflow when controller and worker paths differ. Manual installation can run `--stage repository`, `--stage dependencies`, `--stage storage`, or `--stage daemon` in that order; the default runs all stages. There is no dry-run mode for the provisioning installer.

Verification checks the authenticated REST API, resource reporting, torch/torchvision versions, required mounts, local Gloo availability, and SSH connectivity between selected workers. It does not run a distributed training benchmark or prove that every Gloo traffic port is allowed by the network.

### Canonical deployment directory and node maintenance

`deployment.install_root` defaults to `/opt/optimus`. Git checkout (`repo`), virtual environment (`venv`), training code (`code`), dataset mount/export (`datasets`), checkpoint mount/export (`checkpoints`), cache (`cache`), logs (`logs`) and run artifacts (`runs`) derive from that root on every node. Configuration and service units retain their OS locations, `/etc/optimus/config.yaml` and `/etc/systemd/system/optimusd.service`. There is no silent cache fallback to another directory. **Generate config.yaml** normalizes these paths; it does not move existing datasets/checkpoints or change active mounts. Prepare the controller's NFS exports at the new paths before re-initializing workers. Existing developer checkouts are not automatically moved; the quick-start clone uses the canonical path.

The repository step uses `deployment.repository_url` and `deployment.repository_ref` (default: this repository, `main`). It clones into `<install_root>/repo` when missing, otherwise fetches and fast-forwards that checkout. A wrong origin, local modifications that conflict with updates, or divergent history produces a specific error rather than resetting user edits. If the Git remote cannot be reached, fetching is skipped. An existing checkout is retained; if none exists, the controller's source bundle is placed at the canonical path as a marked offline snapshot. A later online install replaces that snapshot with a checkout. Offline Git fallback does not supply missing apt/PyTorch packages; dependency installation still needs repositories or usable local packages.

The **Nodes** tab supports checkboxes and per-node **Re-initialize Node** / **Uninstall Node** actions. With no selection, bulk actions target all configured enabled workers; otherwise they target the selected workers. Before execution the dashboard shows the exact targets, root/config paths, services and package ownership policy, inspects SSH fingerprints, and requires a typed phrase such as `REINITIALIZE 2 NODES`. Approval tokens expire after ten minutes, are single-use, and become invalid if the configuration changes. Maintenance endpoints require localhost and same-origin access. Older partial installs without a manifest can be recognized from an in-place `venv/pyvenv.cfg` and a directory containing only known Optimus paths. Unidentified files still block deletion. Installation disk/RAM checks run after re-initialization cleanup, using the deployment filesystem and reporting measured free space; uninstall does not require installation-sized free disk or RAM.

Re-initialization stops services and their training children, unmounts managed NFS clients, removes the old local installation, reinstalls dependencies and the checkout, configures storage, and re-enables/verifies the daemon. Uninstall disables Optimus units, removes managed fstab entries, configuration, checkout/venv/cache/log directories, and removes the worker from the controller only after cleanup succeeds. Legacy clones are removed only when an Optimus service references them; legacy global `optimus` distributions are removed only when their installation metadata points to an owned source directory. Private-venv Python packages are deleted with the venv. Only apt packages recorded as installed by Optimus are candidates for removal; removal is skipped if apt would remove unrelated packages. Shared Python/SSH/systemd packages are retained. Busy mounts, active exports from the installation root, unrelated directories and unexpected node identities block deletion. Node maintenance never deletes data through a mounted NFS share. Progress, exact errors and per-node Stop/SIGINT controls use the same installation console.

### One canonical `config.yaml`

Scripts, the CLI and the dashboard all find the config the same way, so you can run training from any directory: `$OPTIMUS_CONFIG`, then `./config.yaml`, then `~/.config/optimus/config.yaml`, then `/etc/optimus/config.yaml`. A new config is written to `~/.config/optimus/config.yaml`. When none exists, `Optimus()` fails with a message listing these locations and how to create one; it never silently falls back to defaults.

The dashboard serves immediately without scanning the LAN, probing workers, or writing configuration at startup. Click the highlighted **Generate config.yaml** button to generate the configuration and start regular worker probing; **Probe Nodes** can also start probing configured workers. Start it with `optimus dashboard`; the launcher reads `controller.dashboard_host` and `controller.dashboard_port` from this file. The default bind address is localhost. Set `OPTIMUS_CONFIG` or pass `optimus dashboard --config /absolute/path/config.yaml` to choose another canonical file.

The generator reads interface IPv4 addresses with `ip -4 -o addr show scope global` and default routes with `ip -4 route show default`. It uses route metrics and the selected physical interface; virtual/VPN interfaces are excluded from automatic LAN selection. **Gateway addresses come from routes, never a `.1` assumption.** No gateway is invented when the OS reports none.

- `network.interface`, `network.address`, `network.subnet`, `network.gateway`, and `network.gateway_hostname` describe the detected controller LAN. `network.detected_at` records generation time.
- `discovery.subnet` is the last scan result, not a persistent scan override. For an intentional override use `discovery.subnet_override`; `discovery.interface` optionally selects a specific LAN interface. Leave both empty for automatic detection after router/subnet changes.
- Controller and worker hostnames are preferred when they resolve to the intended addresses; literal IPs are the fallback. Worker entries also retain their last observed `ip_address` and verified `worker_id` for reconciliation after DHCP changes.
- Existing cluster secrets, export paths, disabled workers, and offline known workers are preserved. Each generation sets `dataset.nfs_server` to the current controller’s verified hostname or IP fallback. This changes the intended server in configuration; it does not provision exports, transfer data, or remount workers.

The dashboard exposes these explicit actions:

| Action | Effect |
|---|---|
| **Generate config.yaml** | Resweep the current LAN, detect interface/subnet/gateway, select this controller as the default NFS server, reconcile authenticated worker addresses, regenerate the canonical file, reload backend consumers, start probing, and refresh SSH onboarding candidates. |
| **Probe Nodes** | Immediately probe already configured workers for health/resources and reload dashboard data. No LAN sweep or configuration write. |
| **Scan LAN** | Refresh SSH/Optimus candidate discovery on the current network without changing configuration. Useful before provisioning a new Pi. |

**LAN discovery → Active configuration** shows the canonical path, network values, worker API port, NFS server, and mount paths. Generation responses contain no cluster secret. Missing nmap/network tools are reported as warnings; a valid file is still created and existing registrations are retained.

API clients, the worker daemon, the NFS setup helper, and the shell installer import the shared `OptimusConfig` schema/reader. Fabric distributes a synchronized copy of the **same configuration** to `deployment.worker_config` (default `/etc/optimus/config.yaml`); it does not rewrite a separate worker-only YAML. Controller/worker path differences are explicit fields in that one schema. Installer paths are derived by `python -m optimus.config_cli --config ...`; no shell script maintains its own NFS/API settings.

Generating controller configuration **does not remount existing Pi shares or restart running workers**. Re-run worker provisioning when idle to distribute the updated snapshot and apply NFS/systemd changes. Existing mounts from a different source are reported for deliberate reconciliation rather than forcibly replaced.

The CLI provides discovery, health checks, cache warming, NFS remounting, and fast code sync:

```bash
optimus discover                       # scan LAN and update config.yaml
optimus discover --subnet 10.0.0.0/24 --dry-run
optimus doctor                         # check config, controller dirs, mDNS/IP drift, and worker NFS mounts
optimus prepare-controller             # one-time sudo setup of this PC (folders + NFS exports/mounts)
optimus invite                         # token that lets another PC use these workers
optimus join <token>                   # configure this PC from an invite
optimus warm-cache cifar10 --version v1 # prepare manifest and pre-cache dataset on all workers
optimus remount                        # remount stale NFS shares (workers also do this themselves)
optimus sync --user pi                 # update the optimus package on workers + restart optimusd
```

`--subnet` is an explicit scan target; `--merge` retains unseen workers; `--output` writes another file; `--no-verify` explicitly trusts open daemon ports. The dashboard generator always verifies worker authentication before enrollment.

`config.yaml` contains the cluster secret, is written with owner-only permissions, and is git-ignored. `example/config.yaml` documents the schema.

### Check it works

```bash
optimus doctor
python -c "from optimus import Optimus; print(Optimus().probe())"
```

You should see all controller directories `OK`, no stale NFS mounts, and every worker `AVAILABLE`.

---

## Usage

### End-to-end example run scenario (ResNet-18 on real CIFAR-10)

From the repository root on the controller, with your virtual environment activated:

```bash
# 1. Verify controller directories, NFS exports, mDNS resolution, and workers
optimus doctor

# 2. Run ResNet-18 across 2 Pis on real CIFAR-10:
#    - Downloads 1,000 real CIFAR-10 images (100/class) into ~/.cache/optimus/datasets/cifar10
#    - Copies them to /opt/optimus/datasets/cifar10/v1 and writes manifest.json (SHA-256 per file)
#    - Checks every worker (reachability, PyTorch version, storage, daemon version) before starting
#    - Ships example/*.py to the workers with the job
#    - Pre-warms every worker's local cache (/opt/optimus/cache/files/cifar10/v1) over NFS
#    - Launches 2-node PyTorch DDP over Gloo and loads final weights back onto the controller
python example/train_resnet.py --warm-cache --epochs 3 --workers 2 --batch-size 32
```

Typical terminal output:

```text
CIFAR-10 dataset already prepared in '/opt/optimus/datasets/cifar10/v1' (1000 images).

--- Worker Health and Availability ---
Worker ID            Hostname           Status       CPU%    RAM (MB)       Disk Avail  Temp(C)  Jobs
------------------------------------------------------------------------------------------------------
worker-pi02          pi02.local         AVAILABLE    0.0%    7185/8063      11 GB       51.8     0
worker-pi03          pi03.local         AVAILABLE    0.0%    7232/8051      10 GB       50.7     0
--------------------------------------

Pre-warming worker caches for cifar10:v1...
  pi02.local: 1000 files cached (2,268,270 bytes)
  pi03.local: 1000 files cached (2,268,270 bytes)
Starting ResNet-18 distributed training across 2 workers for 3 epochs...
... [INFO] optimus.controller.job_manager: Job 'job-370ebb2c' progress: epoch 1, step 16, loss 2.5261, checkpoint=checkpoint-0000
... [INFO] optimus.controller.job_manager: Job 'job-370ebb2c' progress: epoch 2, step 32, loss 2.1638, checkpoint=checkpoint-0001
... [INFO] optimus.controller.job_manager: Job 'job-370ebb2c' progress: epoch 3, step 48, loss 1.9004, checkpoint=checkpoint-0002

--- Training Job Completed Successfully ---
Job ID: job-370ebb2c
Final Epoch: 3
Final Loss: 1.9004
Model Artifact: /opt/optimus/runs/job-370ebb2c/final_model.pt
-------------------------------------------
Final model weights loaded into controller model instance!
```

Other bundled examples:

| Script | What it shows |
|---|---|
| `example/train_resnet.py` | ResNet-18 on real CIFAR-10 with `--warm-cache`, NFS export, and worker caching |
| `example/train_cifar10.py` | 4-layer ConvNet on real CIFAR-10 with custom model and dataset factories |
| `example/raw_ddp_minimal.py` | Bare PyTorch DDP, for comparison |
| `example/evaluate_performance.py` | Cache and scaling benchmark |

### Write your own job

**1. Put your model and dataset code in a module next to your script** (for example `~/mylab/models.py`). There is nothing to copy to the Pis: `fit()` ships the `.py` files of your project folder with each job, checked by SHA-256, and workers run exactly that code. Edit, re-run, done.

```python
# ~/mylab/models.py
import torch.nn as nn
from torchvision.datasets import ImageFolder
from torchvision import transforms

def build_model(num_classes=10):
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 256),
                         nn.ReLU(), nn.Linear(256, num_classes))

def build_dataset(data_dir):            # data_dir = this worker's local cached copy of the data
    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    return ImageFolder(data_dir, transform=tf)
```

**2. Point `Dataset` at your data anywhere on this PC** (a folder with one sub-folder per class for `ImageFolder`, an archive, or an http(s) URL). `fit()` copies it into shared storage and hashes every file into `manifest.json` (and rehashes if files change).

**3. Write the training script:**

```python
import logging
import torch, torch.nn as nn
from optimus import Optimus, Dataset, Trainer
from mylab.models import build_model

logging.basicConfig(level=logging.INFO)

cluster = Optimus()                                  # config found automatically
print(cluster.probe())                               # live worker telemetry

dataset = Dataset(source="~/data/mydata", version="v1")   # dataset_id defaults to "mydata"

# Optional: pre-warm every worker's local cache before scheduling for 100% locality
cluster.dataset_manager.prepare_dataset(dataset)
cluster.warm_cache("mydata", "v1")

trainer = Trainer(
    cluster=cluster,
    dataset=dataset,
    model_factory="mylab.models:build_model",        # source is shipped to the workers
    dataset_factory="mylab.models:build_dataset",
    model_kwargs={"num_classes": 10},
    optimizer=torch.optim.SGD(build_model().parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4),
    loss_fn=nn.CrossEntropyLoss(),
    epochs=5,
    workers=2,
    batch_size=32,
)
metrics = trainer.fit()
print(metrics["final_loss"], metrics["final_model_path"])
```

Optimus builds a local copy of the model from `model_factory` (available as `trainer.model`) and loads the trained weights into it after `fit()`.

Before any work starts, `fit()` checks the cluster and stops with one list of every problem it finds: unreachable workers, PyTorch version drift, dead or stale NFS mounts, outdated `optimusd`, or an unprepared controller.

### `Trainer` arguments

| Argument | Meaning | Default |
|---|---|---|
| `cluster`, `dataset` | Your `Optimus` instance and `Dataset` | required |
| `model_factory` | `"module:function"` returning an `nn.Module`; `num_classes` is passed if the function accepts it | required |
| `dataset_factory` | `"module:function(data_dir, **dataset_kwargs)"` returning a torch `Dataset` | ImageFolder over the class folders |
| `model_kwargs`, `dataset_kwargs` | JSON-serializable dicts | `{}` |
| `optimizer` | A built-in `torch.optim` optimizer with one parameter group. Workers rebuild it with the same settings (momentum, weight decay, betas, ...) | `SGD(lr)` |
| `loss_fn` | A built-in `torch.nn` loss instance. Workers rebuild it with the same settings | `CrossEntropyLoss()` |
| `epochs`, `batch_size`, `lr` | Training length, per-worker batch size, learning rate | `10`, `32`, `0.01` |
| `workers` | Number of Pis (DDP world size) | `scheduler.default_workers` |
| `allow_synthetic_data` | Let workers train on random tensors when they have no dataset. Off by default | `False` |
| `ship_code` | Send the local `.py` source behind the factories with the job. Turn off only to use code installed on workers (`worker-code/`) | `True` |
| `preflight` | Check workers, versions and storage before starting | `True` |

Optimizers or losses Optimus cannot recreate on a worker (custom subclasses, function losses, per-group settings, weight tensors) are **rejected with a clear error** instead of being silently replaced.

### What you get back

- `runs/<job_id>/final_model.pt`: final weights.
- `runs/<job_id>/training_metrics.json`, `config.json`, `selected_nodes.json`.
- Checkpoints in `/opt/optimus/checkpoints/<job_id>/`.
- Per-rank logs on each Pi in `logs/<job_id>_rank<N>.log`. If a rank fails, the tail of its log is included in the error you see.

---

## How a job runs

1. `Dataset(...)` hashes your files into a versioned manifest.
2. The controller probes every `optimusd` (status, CPU, RAM, disk, temperature, cache).
3. The scheduler filters unhealthy nodes, scores the rest, and assigns ranks.
4. Each chosen worker starts a training process that joins a Gloo DDP group.
5. Rank 0 writes an atomic checkpoint every epoch; the controller waits until **every** rank reports completed.
6. On a crash the group restarts from the newest checkpoint, up to `max_restarts` times. Unfixable errors (missing dataset, bad import path) fail immediately.

Nothing sent over the network is pickled; workers receive import paths and JSON settings.

---

## The control-plane API

Every worker runs `optimusd`, a passive REST server built on the Python standard library (`http.server`). Plain HTTP/1.1 with JSON bodies, port `45870`. Training traffic (gradients) never goes through it.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/v1/status` | availability, active jobs, uptime |
| `GET` | `/v1/resources` | CPU, RAM, cache disk, SoC temperature |
| `GET` | `/v1/cache/summary`, `/v1/cache/inventory` | cache hits/misses and files with SHA-256 |
| `POST` | `/v1/cache/warm` | hydrate local worker cache from NFS with SHA-256 verification |
| `GET` | `/v1/checkpoints` | saved checkpoints, disk space, mount status |
| `POST` | `/v1/jobs` | submit a job (`201` accepted, `409` rejected) |
| `GET` | `/v1/jobs/{id}` | state, epoch, step, loss, throughput, error |
| `POST` | `/v1/jobs/{id}/stop` | stop a job |
| `POST` | `/v1/shutdown` | stop the daemon |

- **Auth:** every request carries `Authorization: Bearer <cluster.secret>`; the daemon compares it in constant time.
- **Versioning:** `X-Optimus-Protocol-Version: 1` header and `/v1` paths. Unknown JSON fields are ignored, so the protocol can grow.
- **Limits and errors:** bodies over 4 MiB get `413`. Errors are `{"error_code": ..., "error_message": ...}`.

From Python, `optimus.controller.communication.WorkerClient` wraps every endpoint.

---

## Scheduling

One scheduler (`controller/scheduler.py`) serves both the SDK and the dashboard.

**Filter.** A worker is skipped if it is not `AVAILABLE`, already has a job, lacks free RAM, or lacks disk for the dataset files it is missing.

**Score** (each term normalised to 0..1):

```
score = 0.50 * locality + 0.20 * ram + 0.15 * cpu + 0.10 * disk + 0.05 * thermal
```

`locality` is the share of the dataset's bytes already cached on the node. `thermal` falls off as the SoC rises above 35 C. The top *N* workers get ranks `0..N-1`, and the choice is saved to `runs/<job_id>/selected_nodes.json`.

---

## Training, checkpoints and recovery

**Gloo DDP.** Workers use PyTorch `DistributedDataParallel` on the CPU Gloo backend. Optimus finds each node's real LAN interface and address, which avoids the Debian `127.0.1.1` loopback trap that breaks multi-node rendezvous.

**Atomic checkpoints.** After each epoch rank 0 writes `/opt/optimus/checkpoints/<job>/checkpoint-<epoch>/` (`model.pt`, `optimizer.pt`, `rng.pt`, `metadata.json`) to a temporary directory, flushes it, and renames it into place. `latest.json` is updated atomically and only the newest 3 checkpoints are kept.

**Fail-stop recovery.**

1. The controller sees a worker go `UNAVAILABLE`, report failure, or stay unreachable for 5 consecutive status checks.
2. It stops every remaining rank in the group.
3. If restarts remain (`training.max_restarts`, default 3), it reschedules on healthy nodes and relaunches with `resume_from_checkpoint`.
4. Workers load weights and optimizer state and continue from epoch *E+1*.

**Non-retryable errors.** A missing dataset, a bad factory path or a failed import stops the job at once, with the worker's traceback, rather than burning every restart.

**No silent fake data.** If a worker cannot find the dataset under its configured `/opt/optimus/datasets/<id>/<version>`, it raises `DatasetUnavailableError` and lists the paths it tried.

---

## Dataset caching

Datasets are immutable, versioned folders on the controller. `DatasetManager.prepare_dataset()` produces a cryptographic `manifest.json` (path, byte size, and SHA-256 per file) and automatically rehashes if files change on disk or a manifest is empty. On each worker, `CacheManager` (`cache/manager.py`) hydrates files from the NFS mount into `/opt/optimus/cache/files/<id>/<version>/` using `fcntl.flock` locks, 64 KiB streaming copies, SHA-256 verification, atomic `os.replace`, and a SQLite WAL registry (`cache.db`). Workers automatically cache and read from local storage during training (`worker_entry.py`), and you can pre-warm all nodes ahead of scheduling via `optimus warm-cache`, `cluster.warm_cache()`, `POST /v1/cache/warm`, or the **Warm Cache** button in the dashboard. The scheduler uses each node's cached byte share for 50%-weighted locality scoring.

---

## Dashboard

```bash
optimus dashboard
```

Open `http://<controller>:8080`. The dashboard uses **React + TypeScript + Vite**, served by FastAPI. Compiled assets and fonts are bundled locally, so deployed dashboards work without internet access or a Node.js process.

The MVP includes:

- **Overview and nodes:** live worker health, CPU/RAM/disk/temperature, architecture, Python/PyTorch versions, compatibility diagnostics, and fast **Sync Code** deployment.
- **Training jobs:** live per-rank status, epoch/step/loss/throughput, latest checkpoint path, error tracebacks, bounded log tails, saved configuration, placement, restart counts, and checkpoint loss history.
- **Storage and data:** active NFS mounts/exports on every configured node, **stale NFS IP drift detection** with a 1-click **Remount Stale Shares** action, controller dataset versions with manifest freshness status, **Warm Cache / Rehash / Delete** actions, and per-worker cache coverage bars. Exports are read from the active server table when readable. If API export inventory fails or is empty, the controller tries `showmount --exports HOST` (4-second timeout, 15-second cache), including a separately configured storage host. `nfsstat --mounts` provides local mount information; it cannot enumerate remote exports. Missing tools, RPC failures and NFSv4-only server limitations are reported. Install `nfs-common` on the controller to supply these tools.
- **Checkpoints:** a merged controller/worker inventory, including checkpoints visible only on remote nodes; node filters, locations, saved files, and path diagnostics. Matching names indicate visibility, not verified replicas.
- **Monitoring:** a per-node daemon/training console with 1-second polling, source selection, pause/follow, and saving the current view. Worker `/v1/logs` uses the existing API authentication and limits access to daemon/training log sources. Offline APIs cannot return logs; use installation output or the node’s journal.
- **Discovery:** LAN inventory and worker scan/configuration refresh. Scheduling decisions appear inside jobs rather than in a standalone tab.

Jobs started by another SDK process appear through worker observations and run artifacts in the configured `scheduler.output_directory`. New SDK runs atomically persist `job.json`; the dashboard does not own a separate training queue. Saved running state is marked unconfirmed when ranks cannot be verified. Historical jobs from another controller require its run artifacts to be mounted/shared here; remote checkpoints remain visible independently.

**Stopping jobs:** the dashboard writes a cancellation request into the shared run directory. The originating, updated JobManager stops all ranks without triggering fail-stop recovery. Stop is offered only for confirmed running jobs with a local run record. A running legacy controller must be updated before this mechanism can be used.

**Worker update:** update and restart `optimusd` to enable `/v1/storage`, `/v1/logs`, `GET /v1/jobs`, and per-rank log endpoints. Old daemons show endpoint diagnostics. Monitoring returns the latest 64 KiB from an allowlisted source. Daemon logs rotate at 5 MiB with three backups. Provisioning stdout/stderr is streamed after secret redaction, with a 64 KiB console tail per node/step and protected logs in `.optimus/logs/<operation>/<ip>.log` (5 MiB, three backups). Installation progress is retained in memory for the latest 20 operations; backend restart clears operation state but leaves log files. Dependency/storage failures attempt to restart a previously active daemon and report recovery errors. Availability warnings occur on transitions; recovery is logged once. The built-in training loop still reads NFS directly; cache staging is not added by this dashboard migration.

For frontend development (Node.js 22.12+):

```bash
cd dashboard
npm ci
npm run dev                   # Vite; proxies /api to FastAPI on port 8080
npm test
npm run build                 # type-check and regenerate bundled Python assets
```

Run FastAPI in another terminal using the command above. After frontend edits, rebuild before using FastAPI's dashboard or packaging Python. The build goes into `src/optimus/dashboard/dist/` and is included in Python distributions.

Advanced experiment comparison, validation metrics, and job submission/resume forms are deferred. Continue to submit training through the Python SDK.

---

## Configuration

`config.yaml` is the canonical authority; worker deployment copies are synchronized from it. Most of it is generated; the keys you may edit:

| Key | Meaning |
|---|---|
| `cluster.secret` | Shared bearer token (random on first generation) |
| `controller.tcp_port` | REST port for workers (default `45870`) |
| `workers[]` | Generated by `optimus discover`; set `enabled: false` to skip a node |
| `dataset.nfs_server`, `dataset.nfs_export`, `dataset.worker_nfs_mount` | Where `install.sh` mounts datasets from and to |
| `training.checkpoint_directory`, `training.checkpoint_nfs_export` | Checkpoint location and its NFS export |
| `training.worker_checkpoint_directory` | Optional dashboard override for the checkpoint path on workers when the controller mounts the share elsewhere; defaults to `training.checkpoint_directory` |
| `training.max_restarts` | Fail-stop restart budget |
| `scheduler.default_workers`, `scheduler.output_directory` | Default world size; where `runs/<job>/` goes |
| `communication.*`, `logging.directory` | Timeouts, probe interval, log location |

---

## Known limitations

> [!WARNING]
> Optimus is an MVP prototype.

- **Code is shipped, dependencies are not.** The `.py` files of your project folder travel with each job (up to 2.5 MB compressed); new pip packages must be installed on the workers. A factory defined inside the script being run (`__main__`) is rejected; put it in a module.
- **Joined PCs can't add datasets by themselves.** The storage controller exports datasets read-only, so a PC that joined with an invite can train on datasets that already exist there; add new datasets from the storage controller.
- **Shared storage is required.** Datasets and checkpoints move over NFS (datasets are cached locally on workers once hydrated).
- **Same PyTorch version everywhere.** Workers must match the controller's PyTorch/torchvision release for Gloo DDP compatibility.
- **Classification-shaped training.** The loop expects `(inputs, labels)` batches; no LR scheduler or validation pass yet.
- **Basic security.** A shared secret over plain HTTP, for a trusted LAN only. Never expose `optimusd` to the internet.

---

## Development

```bash
pip install -e . && pytest -q
```

Benchmarks on two Pi 5 nodes (`python example/evaluate_performance.py`): ResNet-18 on Gloo CPU reached 70.9 samples/s on 1 worker and 129.0 on 2, about 91% scaling efficiency.

<div align="center">

<br/>

**Optimus: small machines, one model.**

</div>
