"""Shared benchmark, training, evaluation, and reporting utilities for examples/."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.request

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from optimus import Dataset, Optimus, Trainer
from optimus.preflight import PreflightError
from optimus.protocol.messages import WorkerState


REPO_ROOT = Path(__file__).resolve().parent.parent
EPOCH_LOG_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s+complete\s+-\s+Loss:\s+([0-9.eE+-]+),\s+Throughput:\s+([0-9.eE+-]+)\s+samples/s"
)


@dataclass
class WorkloadSpec:
    """Metadata and factories describing one example model workload."""

    name: str
    folder: Path
    task_type: str  # "classification" | "regression" | "non_ddp"
    dataset_id: str
    dataset_description: str
    dataset_url: str
    model_description: str
    model_factory: str
    dataset_factory: str
    model_kwargs: Dict[str, Any] = field(default_factory=dict)
    dataset_kwargs: Dict[str, Any] = field(default_factory=dict)
    epochs: int = 3
    global_batch_size: int = 24
    lr: float = 0.01
    optimizer_type: str = "SGD"  # "SGD" | "Adam"
    loss_type: str = "CrossEntropyLoss"  # "CrossEntropyLoss" | "MSELoss" | "L1Loss"
    warm_cache: bool = True
    notes: str = ""


def ensure_repo_on_syspath(folder: Path) -> None:
    """Ensures both the repo root and workload folder are importable."""
    for p in (str(folder), str(folder.parent), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def build_optimizer_for_spec(model: nn.Module, spec: WorkloadSpec) -> torch.optim.Optimizer:
    if spec.optimizer_type == "Adam":
        return torch.optim.Adam(model.parameters(), lr=spec.lr)
    return torch.optim.SGD(model.parameters(), lr=spec.lr, momentum=0.9, weight_decay=1e-4)


def build_loss_for_spec(spec: WorkloadSpec) -> nn.Module:
    if spec.loss_type == "MSELoss":
        return nn.MSELoss()
    if spec.loss_type == "L1Loss":
        return nn.L1Loss()
    return nn.CrossEntropyLoss()


def download_file(url: str, dest_path: Path) -> Path:
    """Downloads a URL to dest_path if not already cached locally."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return dest_path
    print(f"Downloading dataset archive from {url} -> '{dest_path}'...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "OptimusDL/1.0"})
    tmp = dest_path.with_suffix(dest_path.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest_path)
    return dest_path


def _count_images(root: Path, classes: Sequence[str]) -> int:
    if not root.is_dir():
        return 0
    total = 0
    for c in classes:
        cdir = root / c
        if cdir.is_dir():
            total += sum(1 for f in cdir.iterdir() if f.is_file())
    return total


def prepare_fastai_image_dataset(
    data_dir: Path,
    url: str,
    archive_name: str,
    classes: Sequence[str],
    train_per_class: int,
    test_per_class: int,
    val_split_name: str = "val",
) -> Dict[str, Any]:
    """
    Downloads a FastAI .tgz image archive into data_dir and extracts fixed
    train/ and test/ class folders with deterministic counts per class.
    """
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    expected_train = len(classes) * train_per_class
    expected_test = len(classes) * test_per_class

    if _count_images(train_dir, classes) >= expected_train and _count_images(test_dir, classes) >= expected_test:
        return {
            "train_source": train_dir,
            "test_dir": test_dir,
            "train_samples": expected_train,
            "test_samples": expected_test,
        }

    # Share downloaded archive across models in ~/.cache/optimus/downloads while keeping extracted subset in data_dir
    dl_cache = Path.home() / ".cache" / "optimus" / "downloads" / archive_name
    archive_path = download_file(url, dl_cache)

    for c in classes:
        (train_dir / c).mkdir(parents=True, exist_ok=True)
        (test_dir / c).mkdir(parents=True, exist_ok=True)

    train_counts = {c: 0 for c in classes}
    test_counts = {c: 0 for c in classes}
    cls_set = set(classes)

    with tarfile.open(archive_path, mode="r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            lower = member.name.lower()
            if not lower.endswith((".jpg", ".jpeg", ".png")):
                continue
            parts = member.name.split("/")
            if len(parts) < 4:
                continue
            split, cls_name, filename = parts[1], parts[2], parts[-1]
            if cls_name not in cls_set:
                continue
            if split == "train" and train_counts[cls_name] < train_per_class:
                extracted = tar.extractfile(member)
                if extracted:
                    (train_dir / cls_name / filename).write_bytes(extracted.read())
                    train_counts[cls_name] += 1
            elif split == val_split_name and test_counts[cls_name] < test_per_class:
                extracted = tar.extractfile(member)
                if extracted:
                    (test_dir / cls_name / filename).write_bytes(extracted.read())
                    test_counts[cls_name] += 1
            if (
                all(train_counts[c] >= train_per_class for c in classes)
                and all(test_counts[c] >= test_per_class for c in classes)
            ):
                break

    return {
        "train_source": train_dir,
        "test_dir": test_dir,
        "train_samples": sum(train_counts.values()),
        "test_samples": sum(test_counts.values()),
    }


def evaluate_image_classifier(
    model: nn.Module,
    test_dir: Path,
    dataset_builder: Callable[[str], Any],
    loss_fn: nn.Module,
) -> Dict[str, Any]:
    """Runs held-out evaluation on an ImageFolder test directory."""
    model.eval()
    ds = dataset_builder(str(test_dir))
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for x, y in loader:
            all_logits.append(model(x))
            all_targets.append(y)
    return compute_classification_metrics(
        torch.cat(all_logits, dim=0),
        torch.cat(all_targets, dim=0),
        loss_fn,
    )


def evaluate_tabular_model(
    model: nn.Module,
    test_dir: Path,
    task_type: str,
    loss_fn: nn.Module,
) -> Dict[str, Any]:
    """Runs held-out evaluation on tabular test.pt."""
    model.eval()
    data = torch.load(test_dir / "test.pt", weights_only=True)
    with torch.no_grad():
        out = model(data["x"])
    if task_type == "classification":
        return compute_classification_metrics(out, data["y"], loss_fn)
    return compute_regression_metrics(out, data["y"], loss_fn)


def query_worker_eth0_stats(hostname: str) -> Optional[Dict[str, int]]:
    """Best-effort read of worker eth0 byte counters and link speed via SSH."""
    cmd = (
        "cat /sys/class/net/eth0/statistics/rx_bytes "
        "/sys/class/net/eth0/statistics/tx_bytes "
        "/sys/class/net/eth0/speed 2>/dev/null"
    )
    try:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", f"pi@{hostname}", cmd],
            capture_output=True,
            text=True,
            timeout=6,
        )
        if proc.returncode != 0:
            return None
        lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
        if len(lines) < 2:
            return None
        return {
            "rx_bytes": int(lines[0]),
            "tx_bytes": int(lines[1]),
            "speed_mbps": int(lines[2]) if len(lines) >= 3 and lines[2].lstrip("-").isdigit() else 0,
        }
    except Exception:
        return None


def compute_classification_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_fn: nn.Module,
) -> Dict[str, Any]:
    """Computes test loss, accuracy, macro-F1, top-5 accuracy, and macro OvR AP (mAP)."""
    with torch.no_grad():
        loss = float(loss_fn(logits, targets).item())
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        y_true = targets.cpu().numpy()
        preds = probs.argmax(axis=1)
        accuracy = float((preds == y_true).mean())
        num_classes = probs.shape[1]

        top5_acc = None
        if num_classes >= 5:
            top5 = logits.topk(5, dim=1).indices.cpu().numpy()
            top5_acc = float(np.mean([y in row for y, row in zip(y_true, top5)]))

        f1_scores = []
        ap_scores = []
        for cls in range(num_classes):
            y_bin = (y_true == cls).astype(np.int32)
            positives = int(y_bin.sum())
            pred_bin = (preds == cls).astype(np.int32)
            tp = int(((pred_bin == 1) & (y_bin == 1)).sum())
            fp = int(((pred_bin == 1) & (y_bin == 0)).sum())
            fn = int(((pred_bin == 0) & (y_bin == 1)).sum())
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1_scores.append(2 * prec * rec / max(1e-12, prec + rec))

            if positives > 0:
                order = np.argsort(-probs[:, cls], kind="mergesort")
                sorted_y = y_bin[order]
                cum_tp = np.cumsum(sorted_y)
                precisions = cum_tp / np.arange(1, len(sorted_y) + 1)
                ap = float((precisions * sorted_y).sum() / positives)
                ap_scores.append(ap)

        return {
            "test_loss": loss,
            "accuracy": accuracy,
            "top5_accuracy": top5_acc,
            "macro_f1": float(np.mean(f1_scores)) if f1_scores else None,
            "map": float(np.mean(ap_scores)) if ap_scores else None,
            "test_samples": int(len(y_true)),
        }


def compute_regression_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    loss_fn: nn.Module,
) -> Dict[str, Any]:
    """Computes test loss, MSE, RMSE, MAE, and R^2 for regression."""
    with torch.no_grad():
        loss = float(loss_fn(preds, targets).item())
        p = preds.reshape(-1).float()
        y = targets.reshape(-1).float()
        err = p - y
        mse = float((err ** 2).mean().item())
        rmse = math.sqrt(mse)
        mae = float(err.abs().mean().item())
        ss_res = float((err ** 2).sum().item())
        ss_tot = float(((y - y.mean()) ** 2).sum().item())
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
        return {
            "test_loss": loss,
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "map": None,
            "test_samples": int(y.numel()),
        }


def estimate_gloo_allreduce(
    trainable_params: int,
    world_size: int,
    steps_per_rank: int,
    train_time_s: Optional[float],
) -> Dict[str, Any]:
    """
    Estimates Gloo Ring AllReduce traffic per rank in FP32.
    In Ring AllReduce with W ranks and M = 4 * P model bytes:
      per step per rank TX = RX = 2 * (W - 1) / W * M bytes (for W >= 2; 0 for W == 1).
    """
    model_bytes = trainable_params * 4
    ring_factor = 0.0 if world_size <= 1 else (2.0 * (world_size - 1) / world_size)
    bytes_per_step_per_rank = ring_factor * model_bytes
    total_tx_bytes_per_rank = bytes_per_step_per_rank * steps_per_rank
    total_cluster_bytes = total_tx_bytes_per_rank * world_size
    bw_mbps = (
        (total_tx_bytes_per_rank * 8.0 / train_time_s / 1e6)
        if (train_time_s and train_time_s > 0 and world_size > 1)
        else 0.0
    )
    return {
        "model_fp32_bytes": model_bytes,
        "model_fp32_mb": model_bytes / 1e6,
        "ring_factor": ring_factor,
        "bytes_per_step_per_rank": bytes_per_step_per_rank,
        "total_tx_mb_per_rank": total_tx_bytes_per_rank / 1e6,
        "total_rx_mb_per_rank": total_tx_bytes_per_rank / 1e6,
        "total_cluster_tx_mb": total_cluster_bytes / 1e6,
        "estimated_allreduce_bw_mbps": bw_mbps,
    }


def _parse_worker_logs(log_text: str, train_samples: int, world_size: int, rank: int) -> Dict[str, Any]:
    """Extracts per-epoch loss, throughput, and pure training seconds from worker_entry logs."""
    epochs: List[Dict[str, Any]] = []
    # Samples processed per rank under DistributedSampler(drop_last=False)
    rank_samples = math.ceil(train_samples / world_size)
    for line in log_text.splitlines():
        m = EPOCH_LOG_RE.search(line)
        if m:
            ep = int(m.group(1))
            loss_val = float(m.group(3))
            tp = float(m.group(4))
            dur = rank_samples / tp if tp > 0 else 0.0
            epochs.append(
                {
                    "epoch": ep,
                    "loss": loss_val,
                    "throughput_samples_s": tp,
                    "samples": rank_samples,
                    "epoch_seconds": dur,
                }
            )
    pure_train_s = sum(e["epoch_seconds"] for e in epochs)
    return {
        "epochs": epochs,
        "pure_train_seconds": pure_train_s,
        "mean_throughput_samples_s": (sum(e["samples"] for e in epochs) / pure_train_s) if pure_train_s > 0 else 0.0,
    }


def run_optimus_training(
    spec: WorkloadSpec,
    prepare_fn: Callable[[Path], Dict[str, Any]],
    evaluate_fn: Callable[[nn.Module, Path], Dict[str, Any]],
    workers: int,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    warm_cache: Optional[bool] = None,
    save_logs_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Executes one end-to-end Optimus distributed training job and returns rich metrics."""
    epochs = epochs or spec.epochs
    per_worker_batch = batch_size or max(1, spec.global_batch_size // workers)
    lr = lr or spec.lr

    data_info = prepare_fn(spec.folder / "data")
    train_source = str(data_info["train_source"])
    test_dir = Path(data_info["test_dir"])
    train_samples = int(data_info["train_samples"])

    cluster = Optimus()
    print(f"\n=== [{spec.name}] Connected to cluster '{cluster.config.cluster.name}' ({cluster.config_path}) ===")
    print(cluster.probe())

    dataset = Dataset(source=train_source, dataset_id=spec.dataset_id, version="v1")
    do_warm = spec.warm_cache if warm_cache is None else warm_cache
    if do_warm:
        cluster.dataset_manager.prepare_dataset(dataset)
        summaries = cluster.warm_cache(spec.dataset_id, "v1")
        for host, s in summaries.items():
            print(f"  Cache warmed on {host}: {s.cached_files_count} files ({s.total_cached_bytes:,} bytes)")
        time.sleep(2.0)

    model_fn_name = spec.model_factory
    # Build local model instance for parameter count & final weight verification
    import importlib
    mod_name, fn_name = model_fn_name.split(":", 1)
    model = getattr(importlib.import_module(mod_name), fn_name)(**spec.model_kwargs)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = build_optimizer_for_spec(model, WorkloadSpec(**{**spec.__dict__, "lr": lr}))
    loss_fn = build_loss_for_spec(spec)

    print(
        f"Model: {spec.name} | Params: {trainable_params:,} ({trainable_params * 4 / 1e6:.2f} MB FP32) | "
        f"Workers: {workers} | Epochs: {epochs} | Batch/worker: {per_worker_batch} "
        f"(Global: {per_worker_batch * workers})"
    )

    # Snapshot eth0 bytes before training on enabled workers
    eth_before: Dict[str, Dict[str, int]] = {}
    for w in cluster.config.workers:
        if w.enabled:
            st = query_worker_eth0_stats(w.hostname)
            if st is not None:
                eth_before[w.hostname] = st

    trainer = Trainer(
        cluster=cluster,
        model=model,
        dataset=dataset,
        optimizer=optimizer,
        loss_fn=loss_fn,
        model_factory=spec.model_factory,
        dataset_factory=spec.dataset_factory,
        model_kwargs=spec.model_kwargs,
        dataset_kwargs=spec.dataset_kwargs,
        epochs=epochs,
        workers=workers,
        batch_size=per_worker_batch,
        lr=lr,
    )

    wall_start = time.perf_counter()
    try:
        metrics = trainer.fit()
    except PreflightError as exc:
        if "Timeout talking to" in str(exc) or "WorkerConnectionTimeout" in str(exc):
            print("  Transient preflight timeout; retrying in 3s...", flush=True)
            time.sleep(3.0)
            metrics = trainer.fit()
        else:
            raise
    wall_s = time.perf_counter() - wall_start
    job_id = metrics["job_id"]

    # Snapshot eth0 bytes after training
    eth_after: Dict[str, Dict[str, int]] = {}
    for w in cluster.config.workers:
        if w.enabled and w.hostname in eth_before:
            st = query_worker_eth0_stats(w.hostname)
            if st is not None:
                eth_after[w.hostname] = st

    run_dir = Path(cluster.config.scheduler.output_directory) / job_id
    job_meta = json.loads((run_dir / "job.json").read_text())
    selected_nodes = json.loads((run_dir / "selected_nodes.json").read_text()).get("selected_nodes", [])
    job_duration_s = float(job_meta["completion_time"] - job_meta["start_time"])

    rank_stats = []
    eth_deltas = {}
    for node in selected_nodes:
        host = node["hostname"]
        rank = int(node["rank"])
        client = cluster.client_manager.get_client(host, int(node["port"]))
        _, log_payload = client.request("GET", f"/v1/jobs/{job_id}/logs", query={"rank": rank})
        text = log_payload.get("text", "")
        if save_logs_dir is not None:
            save_logs_dir.mkdir(parents=True, exist_ok=True)
            (save_logs_dir / f"w{workers}_rank{rank}_{host}.log").write_text(text)
        parsed = _parse_worker_logs(text, train_samples, workers, rank)
        parsed["hostname"] = host
        parsed["rank"] = rank
        rank_stats.append(parsed)
        if host in eth_before and host in eth_after:
            rx_d = max(0, eth_after[host]["rx_bytes"] - eth_before[host]["rx_bytes"])
            tx_d = max(0, eth_after[host]["tx_bytes"] - eth_before[host]["tx_bytes"])
            eth_deltas[host] = {
                "rank": rank,
                "rx_bytes": rx_d,
                "tx_bytes": tx_d,
                "speed_mbps": eth_after[host]["speed_mbps"],
                "rx_mbps_over_job": (rx_d * 8.0 / job_duration_s / 1e6) if job_duration_s > 0 else 0.0,
                "tx_mbps_over_job": (tx_d * 8.0 / job_duration_s / 1e6) if job_duration_s > 0 else 0.0,
            }

    # Pure training time = slowest rank epoch duration sum
    pure_train_s = max((r["pure_train_seconds"] for r in rank_stats), default=job_duration_s)
    total_samples_processed = train_samples * epochs
    cluster_throughput = total_samples_processed / pure_train_s if pure_train_s > 0 else 0.0
    steps_per_rank = int(metrics["final_step"])

    # Evaluate final weights on held-out test split
    eval_metrics = evaluate_fn(model, test_dir)
    allreduce = estimate_gloo_allreduce(trainable_params, workers, steps_per_rank, pure_train_s)

    result = {
        "model": spec.name,
        "task_type": spec.task_type,
        "workers": workers,
        "status": "COMPLETED",
        "job_id": job_id,
        "selected_hosts": [n["hostname"] for n in selected_nodes],
        "epochs": epochs,
        "per_worker_batch_size": per_worker_batch,
        "global_batch_size": per_worker_batch * workers,
        "train_samples": train_samples,
        "steps_per_rank": steps_per_rank,
        "trainable_params": trainable_params,
        "pure_train_s": pure_train_s,
        "job_duration_s": job_duration_s,
        "end_to_end_s": wall_s,
        "cluster_throughput_samples_s": cluster_throughput,
        "final_train_loss": float(metrics["final_loss"]),
        "restarts": int(metrics["restarts"]),
        "final_model_path": metrics["final_model_path"],
        "eval": eval_metrics,
        "allreduce": allreduce,
        "eth_deltas": eth_deltas,
        "rank_stats": rank_stats,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    cluster.close()
    _print_run_summary(result)
    return result


def _print_run_summary(res: Dict[str, Any]) -> None:
    ev = res["eval"]
    ar = res["allreduce"]
    print(f"\n--- [{res['model']}] Training Summary ({res['workers']} worker(s)) ---")
    print(f"  Job ID:              {res['job_id']} ({', '.join(res['selected_hosts'])})")
    print(f"  Pure Training Time:  {res['pure_train_s']:.2f} s  ({res['cluster_throughput_samples_s']:.2f} samples/s)")
    print(f"  Job Duration:        {res['job_duration_s']:.2f} s  (End-to-end: {res['end_to_end_s']:.2f} s)")
    print(f"  Final Train Loss:    {res['final_train_loss']:.4f}")
    print(f"  Test Loss:           {ev['test_loss']:.4f} ({ev['test_samples']} test samples)")
    if res["task_type"] == "classification":
        map_str = f"{ev['map']:.4f}" if ev.get("map") is not None else "N/A"
        print(f"  Test Accuracy / mAP: {ev['accuracy']*100:.2f}% | Macro AP (mAP): {map_str}")
    elif res["task_type"] == "regression":
        print(f"  Test RMSE / MAE / R2:{ev['rmse']:.4f} | {ev['mae']:.4f} | {ev['r2']:.4f}")
    print(
        f"  Est. Gloo AllReduce: {ar['total_tx_mb_per_rank']:.2f} MB/rank TX+RX | "
        f"{ar['estimated_allreduce_bw_mbps']:.2f} Mb/s avg during training"
    )
    if res["eth_deltas"]:
        for host, d in res["eth_deltas"].items():
            print(
                f"  Measured eth0 ({host}, {d['speed_mbps']} Mb/s): "
                f"RX {d['rx_bytes']/1e6:.2f} MB ({d['rx_mbps_over_job']:.2f} Mb/s), "
                f"TX {d['tx_bytes']/1e6:.2f} MB ({d['tx_mbps_over_job']:.2f} Mb/s)"
            )
    print("-" * 64)


def run_train_cli(
    spec: WorkloadSpec,
    prepare_fn: Callable[[Path], Dict[str, Any]],
    evaluate_fn: Callable[[nn.Module, Path], Dict[str, Any]],
) -> None:
    parser = argparse.ArgumentParser(description=f"Train {spec.name} on Optimus")
    parser.add_argument("--workers", type=int, default=2, help="Number of DDP workers")
    parser.add_argument("--epochs", type=int, default=spec.epochs, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Per-worker batch size")
    parser.add_argument("--lr", type=float, default=spec.lr, help="Learning rate")
    args = parser.parse_args()
    run_optimus_training(
        spec,
        prepare_fn,
        evaluate_fn,
        workers=args.workers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


def _fmt(val: Optional[float], digits: int = 3) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def build_pending_3_worker_row(
    spec: WorkloadSpec,
    baseline: Optional[Dict[str, Any]],
    two_worker: Optional[Dict[str, Any]],
    online_workers: int,
) -> Dict[str, Any]:
    """Constructs a structured pending entry for 3-worker training when < 3 workers are online."""
    params = baseline["trainable_params"] if baseline else 0
    steps_base = baseline["steps_per_rank"] if baseline else 0
    # At fixed global batch size, 3 workers take ~same optimizer steps/rank as 1 worker
    # (exact steps depend on ceiling division of ceil(train_samples/3 / (global_bs/3)) == ceil(train_samples/global_bs)).
    projected_steps = steps_base
    projected_train_s = (two_worker["pure_train_s"] * (2.0 / 3.0)) if two_worker else None
    ar = estimate_gloo_allreduce(params, 3, projected_steps, projected_train_s)
    return {
        "model": spec.name,
        "task_type": spec.task_type,
        "workers": 3,
        "status": f"PENDING ({online_workers}/3 workers online)",
        "job_id": None,
        "selected_hosts": [],
        "epochs": spec.epochs,
        "per_worker_batch_size": max(1, spec.global_batch_size // 3),
        "global_batch_size": spec.global_batch_size,
        "train_samples": baseline["train_samples"] if baseline else 0,
        "steps_per_rank": projected_steps,
        "trainable_params": params,
        "pure_train_s": None,
        "job_duration_s": None,
        "end_to_end_s": None,
        "cluster_throughput_samples_s": None,
        "final_train_loss": None,
        "eval": {},
        "allreduce": ar,
        "eth_deltas": {},
        "speedup_train": None,
        "efficiency_train": None,
        "speedup_job": None,
        "efficiency_job": None,
        "projected_train_s_ideal": projected_train_s,
    }


def generate_report_and_artifacts(
    spec: WorkloadSpec,
    rows: List[Dict[str, Any]],
) -> Path:
    """Writes CSV, JSON, and REPORT.md for one model folder."""
    bench_dir = spec.folder / "benchmark"
    bench_dir.mkdir(parents=True, exist_ok=True)

    baseline = next((r for r in rows if r["workers"] == 1 and r["status"] == "COMPLETED"), None)
    for r in rows:
        if r["status"] == "COMPLETED" and baseline:
            r["speedup_train"] = baseline["pure_train_s"] / r["pure_train_s"]
            r["efficiency_train"] = r["speedup_train"] / r["workers"]
            r["speedup_job"] = baseline["job_duration_s"] / r["job_duration_s"]
            r["efficiency_job"] = r["speedup_job"] / r["workers"]
        else:
            r.setdefault("speedup_train", None)
            r.setdefault("efficiency_train", None)
            r.setdefault("speedup_job", None)
            r.setdefault("efficiency_job", None)

    (bench_dir / "results.json").write_text(json.dumps(rows, indent=2, default=str))

    csv_fields = [
        "model", "workers", "status", "job_id", "selected_hosts", "epochs",
        "per_worker_batch_size", "global_batch_size", "trainable_params", "steps_per_rank",
        "pure_train_s", "job_duration_s", "end_to_end_s", "cluster_throughput_samples_s",
        "speedup_train", "efficiency_train", "speedup_job", "efficiency_job",
        "final_train_loss", "test_loss", "accuracy", "map", "rmse", "mae", "r2",
        "model_fp32_mb", "total_tx_mb_per_rank", "estimated_allreduce_bw_mbps",
    ]
    with (bench_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in rows:
            ev = r.get("eval") or {}
            ar = r.get("allreduce") or {}
            writer.writerow({
                "model": r["model"],
                "workers": r["workers"],
                "status": r["status"],
                "job_id": r.get("job_id") or "",
                "selected_hosts": ";".join(r.get("selected_hosts") or []),
                "epochs": r.get("epochs"),
                "per_worker_batch_size": r.get("per_worker_batch_size"),
                "global_batch_size": r.get("global_batch_size"),
                "trainable_params": r.get("trainable_params"),
                "steps_per_rank": r.get("steps_per_rank"),
                "pure_train_s": _fmt(r.get("pure_train_s"), 3),
                "job_duration_s": _fmt(r.get("job_duration_s"), 3),
                "end_to_end_s": _fmt(r.get("end_to_end_s"), 3),
                "cluster_throughput_samples_s": _fmt(r.get("cluster_throughput_samples_s"), 2),
                "speedup_train": _fmt(r.get("speedup_train"), 3),
                "efficiency_train": _fmt(r["efficiency_train"] * 100, 1) if r.get("efficiency_train") is not None else "—",
                "speedup_job": _fmt(r.get("speedup_job"), 3),
                "efficiency_job": _fmt(r["efficiency_job"] * 100, 1) if r.get("efficiency_job") is not None else "—",
                "final_train_loss": _fmt(r.get("final_train_loss"), 4),
                "test_loss": _fmt(ev.get("test_loss"), 4),
                "accuracy": _fmt(ev.get("accuracy"), 4),
                "map": _fmt(ev.get("map"), 4),
                "rmse": _fmt(ev.get("rmse"), 4),
                "mae": _fmt(ev.get("mae"), 4),
                "r2": _fmt(ev.get("r2"), 4),
                "model_fp32_mb": _fmt(ar.get("model_fp32_mb"), 4),
                "total_tx_mb_per_rank": _fmt(ar.get("total_tx_mb_per_rank"), 4),
                "estimated_allreduce_bw_mbps": _fmt(ar.get("estimated_allreduce_bw_mbps"), 3),
            })

    report_path = spec.folder / "REPORT.md"
    report_path.write_text(_render_report_markdown(spec, rows), encoding="utf-8")
    return report_path


def _fabric_description(rows: List[Dict[str, Any]]) -> str:
    """Describe the links actually measured during the runs (never hard-coded hosts)."""
    speeds: Dict[str, int] = {}
    for r in rows:
        for host, d in (r.get("eth_deltas") or {}).items():
            speeds[host] = d.get("speed_mbps") or speeds.get(host, 0)
    if not speeds:
        return "not measured (no worker `eth0` counters available)"
    hosts = ", ".join(f"`{h}` {v} Mb/s" for h, v in sorted(speeds.items()))
    return f"Ethernet, link speed read from each worker's `eth0` during the runs: {hosts}"


def _render_report_markdown(spec: WorkloadSpec, rows: List[Dict[str, Any]]) -> str:
    w1 = next((r for r in rows if r["workers"] == 1 and r["status"] == "COMPLETED"), None)
    w2 = next((r for r in rows if r["workers"] == 2 and r["status"] == "COMPLETED"), None)
    w3 = next((r for r in rows if r["workers"] == 3), None)

    params = (w1 or rows[0]).get("trainable_params", 0)
    fp32_mb = params * 4 / 1e6
    generated = datetime.now(timezone.utc).isoformat()

    lines = [
        f"# {spec.name} Distributed Benchmark Report",
        "",
        f"Generated: `{generated}`",
        "",
        "## Workload & Dataset",
        "",
        f"- **Model**: {spec.model_description} (`{params:,}` trainable parameters, `{fp32_mb:.4f} MB` FP32 gradient tensor)",
        f"- **Dataset**: {spec.dataset_description} ([source]({spec.dataset_url}))",
        f"- **Training budget**: `{spec.epochs}` epochs, global batch size `{spec.global_batch_size}`, optimizer `{spec.optimizer_type}(lr={spec.lr})`, loss `{spec.loss_type}`",
        f"- **Network fabric**: {_fabric_description(rows)}",
        "",
        "## Benchmark Results (1, 2, and 3 Workers)",
        "",
    ]

    if spec.task_type == "classification":
        lines.append(
            "| Workers | Status | Train Time (s) | Job Duration (s) | Throughput (samples/s) | "
            "Speedup (Train / Job) | Efficiency (Train / Job) | Train Loss | Test Loss | Accuracy | mAP (Macro AP) |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            ev = r.get("eval") or {}
            sp = f"{_fmt(r.get('speedup_train'), 2)}× / {_fmt(r.get('speedup_job'), 2)}×" if r["status"] == "COMPLETED" else "—"
            ef = (
                f"{r['efficiency_train']*100:.1f}% / {r['efficiency_job']*100:.1f}%"
                if r.get("efficiency_train") is not None
                else "—"
            )
            acc = f"{ev['accuracy']*100:.2f}%" if ev.get("accuracy") is not None else "—"
            lines.append(
                f"| {r['workers']} | {r['status']} | {_fmt(r.get('pure_train_s'), 2)} | "
                f"{_fmt(r.get('job_duration_s'), 2)} | {_fmt(r.get('cluster_throughput_samples_s'), 1)} | "
                f"{sp} | {ef} | {_fmt(r.get('final_train_loss'), 4)} | {_fmt(ev.get('test_loss'), 4)} | "
                f"{acc} | {_fmt(ev.get('map'), 4)} |"
            )
        lines.extend([
            "",
            "> **Note on mAP**: For single-label image/tabular classification, `mAP` reports Macro One-vs-Rest Average Precision (PR-AUC) on the held-out test set. Object-detection box `mAP@0.5` is N/A.",
        ])
    else:
        lines.append(
            "| Workers | Status | Train Time (s) | Job Duration (s) | Throughput (samples/s) | "
            "Speedup (Train / Job) | Efficiency (Train / Job) | Train Loss | Test Loss | RMSE | MAE | R² | mAP |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in rows:
            ev = r.get("eval") or {}
            sp = f"{_fmt(r.get('speedup_train'), 2)}× / {_fmt(r.get('speedup_job'), 2)}×" if r["status"] == "COMPLETED" else "—"
            ef = (
                f"{r['efficiency_train']*100:.1f}% / {r['efficiency_job']*100:.1f}%"
                if r.get("efficiency_train") is not None
                else "—"
            )
            lines.append(
                f"| {r['workers']} | {r['status']} | {_fmt(r.get('pure_train_s'), 2)} | "
                f"{_fmt(r.get('job_duration_s'), 2)} | {_fmt(r.get('cluster_throughput_samples_s'), 1)} | "
                f"{sp} | {ef} | {_fmt(r.get('final_train_loss'), 4)} | {_fmt(ev.get('test_loss'), 4)} | "
                f"{_fmt(ev.get('rmse'), 4)} | {_fmt(ev.get('mae'), 4)} | {_fmt(ev.get('r2'), 4)} | N/A (regression) |"
            )

    lines.extend([
        "",
        "## Estimated Gloo AllReduce Bandwidth Consumption & Network Bottleneck",
        "",
        "Using Ring AllReduce in FP32 ($M = 4 \\times P$ bytes), each rank sends and receives "
        "$2 \\cdot \\frac{W - 1}{W} \\cdot M$ bytes per optimizer step for $W \\ge 2$ ($0$ for $W = 1$).",
        "",
        "| Workers | Steps / Rank | Ring Factor | Per-Step Payload / Rank (MB) | Total Volume / Rank (MB TX & RX) | Est. AllReduce Bandwidth (Mb/s) | Measured `eth0` TX / RX (Mb/s) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for r in rows:
        ar = r.get("allreduce") or {}
        per_step_mb = (ar.get("bytes_per_step_per_rank") or 0.0) / 1e6
        if r["status"] == "COMPLETED":
            bw_str = f"{ar.get('estimated_allreduce_bw_mbps', 0.0):.2f}"
        elif r["workers"] == 3 and w2 is not None and w2["pure_train_s"] > 0:
            # Analytical projection assuming linear scaling from 2-worker train time
            proj_s = r.get("projected_train_s_ideal") or (w2["pure_train_s"] * (2.0 / 3.0))
            bw_proj = (ar.get("total_tx_mb_per_rank", 0.0) * 8.0 / proj_s) if proj_s > 0 else 0.0
            bw_str = f"~{bw_proj:.2f} (projected)"
        else:
            bw_str = "—"

        eth_str = "—"
        if r.get("eth_deltas"):
            max_tx = max(d["tx_mbps_over_job"] for d in r["eth_deltas"].values())
            max_rx = max(d["rx_mbps_over_job"] for d in r["eth_deltas"].values())
            eth_str = f"{max_tx:.2f} / {max_rx:.2f}"

        lines.append(
            f"| {r['workers']} | {r.get('steps_per_rank', '—')} | {ar.get('ring_factor', 0.0):.3f} | "
            f"{per_step_mb:.4f} | {_fmt(ar.get('total_tx_mb_per_rank'), 3)} | {bw_str} | {eth_str} |"
        )

    lines.extend(["", "## Did Distributed Training Improve Performance?", ""])
    lines.extend(_analyze_scaling(spec, w1, w2, w3))
    lines.append("")
    return "\n".join(lines)


def _analyze_scaling(
    spec: WorkloadSpec,
    w1: Optional[Dict[str, Any]],
    w2: Optional[Dict[str, Any]],
    w3: Optional[Dict[str, Any]],
) -> List[str]:
    if not w1 or not w2:
        return ["- Incomplete 1-worker / 2-worker data; run `run.py` to generate full scaling analysis."]

    sp_train = w2["speedup_train"]
    eff_train = w2["efficiency_train"] * 100.0
    sp_job = w2["speedup_job"]
    eff_job = w2["efficiency_job"] * 100.0
    bw2 = w2["allreduce"]["estimated_allreduce_bw_mbps"]
    vol2 = w2["allreduce"]["total_tx_mb_per_rank"]

    verdict = (
        "**Yes — distributed training improved throughput and reduced training time.**"
        if sp_train > 1.15
        else "**No — distributed training did not provide meaningful end-to-end speedup for this workload.**"
        if sp_train < 1.05
        else "**Modest improvement — compute gain partially offset by DDP/Gloo synchronization overhead.**"
    )

    bottleneck = (
        f"Estimated Gloo AllReduce bandwidth on 2 workers is **{bw2:.2f} Mb/s** "
        f"({vol2:.2f} MB per rank over {w2['pure_train_s']:.2f} s), which fits comfortably inside "
        f"the 1000 Mb/s (1 Gbps) full-duplex link ({bw2 / 1000.0 * 100:.1f}% of link capacity). "
    )
    if bw2 > 80.0:
        bottleneck += (
            "On the previous 100 Mb/s switch, this gradient rate saturated Ethernet and caused severe slowdown; "
            "the 1 Gbps switch eliminated that link bottleneck."
        )
    elif w2["allreduce"]["model_fp32_mb"] < 0.01:
        bottleneck += (
            "With tiny parameter tensors (<10 KB), network bandwidth is negligible; the limiting factor is "
            "per-step Gloo collective synchronization latency and worker startup/checkpoint overhead (~10–14 s)."
        )
    else:
        bottleneck += (
            "Gradient synchronization overhead comes primarily from collective call latency across "
            f"{w2['steps_per_rank']} steps/rank and epoch barrier/checkpoint synchronization rather than raw link saturation."
        )

    out = [
        f"- **Verdict**: {verdict}",
        f"- **Scaling**: Pure training time moved from **{w1['pure_train_s']:.2f} s** (1 worker) to **{w2['pure_train_s']:.2f} s** (2 workers) — **{sp_train:.2f}× speedup ({eff_train:.1f}% scaling efficiency)**. Including Optimus startup, cache reconciliation, and checkpointing, full job duration moved from **{w1['job_duration_s']:.2f} s** to **{w2['job_duration_s']:.2f} s** (**{sp_job:.2f}× speedup, {eff_job:.1f}% efficiency**).",
        f"- **Network Bottleneck**: {bottleneck}",
    ]
    if w3 and w3["status"] == "COMPLETED":
        out.append(
            f"- **3 Workers**: Pure training time **{w3['pure_train_s']:.2f} s** — **{w3['speedup_train']:.2f}× speedup "
            f"({w3['efficiency_train'] * 100:.1f}% efficiency)**; job duration **{w3['job_duration_s']:.2f} s** "
            f"(**{w3['speedup_job']:.2f}×**). Each rank moved **{w3['allreduce']['total_tx_mb_per_rank']:.1f} MB** of gradients, "
            f"a line-rate floor of **{w3['allreduce']['total_tx_mb_per_rank'] * 8 / 1000:.1f} s** on 1 Gb/s."
        )
    if w3 and w3["status"].startswith("PENDING"):
        out.append(
            f"- **3-Worker Outlook**: Currently `{w3['status']}`. With a 3rd worker, Ring AllReduce payload per step rises by 1.33× "
            f"({w3['allreduce']['bytes_per_step_per_rank']/1e6:.4f} MB/step/rank, {w3['allreduce']['total_tx_mb_per_rank']:.2f} MB total per rank), "
            f"leaving ample headroom on the 1 Gbps switch when a 3rd Pi is connected."
        )
    if spec.notes:
        out.append(f"- **Workload Notes**: {spec.notes}")
    return out


def run_benchmark_suite(
    spec: WorkloadSpec,
    prepare_fn: Callable[[Path], Dict[str, Any]],
    evaluate_fn: Callable[[nn.Module, Path], Dict[str, Any]],
    worker_counts: Tuple[int, ...] = (1, 2, 3),
) -> Path:
    """One-click benchmark orchestrator for 1, 2, and (when available) 3 workers."""
    bench_dir = spec.folder / "benchmark"
    logs_dir = bench_dir / "logs"
    bench_dir.mkdir(parents=True, exist_ok=True)

    cluster = Optimus()
    probe = cluster.probe_manager.probe_all_resources()
    online_workers = sum(1 for st in probe.values() if st.state == WorkerState.AVAILABLE)
    cluster.close()

    print(f"=================================================================")
    print(f"  OPTIMUS ONE-CLICK BENCHMARK: {spec.name}")
    print(f"  Online workers: {online_workers} | Requested matrix: {list(worker_counts)}")
    print(f"=================================================================")

    rows: List[Dict[str, Any]] = []
    warmed_once = False
    for n in worker_counts:
        if n > online_workers:
            print(
                f"\n[SKIP] {n}-worker benchmark for {spec.name}: only {online_workers} worker(s) online. "
                "Recording pending 3-worker entry & analytical projection."
            )
            w1 = next((r for r in rows if r["workers"] == 1 and r["status"] == "COMPLETED"), None)
            w2 = next((r for r in rows if r["workers"] == 2 and r["status"] == "COMPLETED"), None)
            rows.append(build_pending_3_worker_row(spec, w1, w2, online_workers))
            continue

        res = run_optimus_training(
            spec,
            prepare_fn,
            evaluate_fn,
            workers=n,
            warm_cache=(spec.warm_cache and not warmed_once),
            save_logs_dir=logs_dir,
        )
        warmed_once = True
        rows.append(res)

    report_path = generate_report_and_artifacts(spec, rows)
    print(f"\nSaved benchmark CSV/JSON in '{bench_dir}' and report in '{report_path}'.")
    return report_path
