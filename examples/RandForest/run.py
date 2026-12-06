"""One-click VS Code runner for RandForest compatibility check and local baseline."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from train import DATASET_URL, run_local_baseline  # noqa: E402


def main() -> None:
    baseline = run_local_baseline()
    bench_dir = HERE / "benchmark"
    bench_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "workers": 1,
            "mode": "Local single-node NumPy CART baseline",
            "status": "COMPLETED (local)",
            "train_s": round(baseline["train_s"], 4),
            "throughput_samples_s": round(baseline["throughput_samples_s"], 1),
            "train_mse": round(baseline["train_mse"], 4),
            "test_mse": round(baseline["test_mse"], 4),
            "rmse": round(baseline["rmse"], 4),
            "mae": round(baseline["mae"], 4),
            "r2": round(baseline["r2"], 4),
            "allreduce_mb": 0.0,
            "allreduce_bw_mbps": 0.0,
        },
        {
            "workers": 2,
            "mode": "Optimus PyTorch DDP / Gloo",
            "status": "INCOMPATIBLE (tree ensemble)",
            "train_s": None,
            "throughput_samples_s": None,
            "train_mse": None,
            "test_mse": None,
            "rmse": None,
            "mae": None,
            "r2": None,
            "allreduce_mb": None,
            "allreduce_bw_mbps": None,
        },
        {
            "workers": 3,
            "mode": "Optimus PyTorch DDP / Gloo",
            "status": "INCOMPATIBLE (tree ensemble)",
            "train_s": None,
            "throughput_samples_s": None,
            "train_mse": None,
            "test_mse": None,
            "rmse": None,
            "mae": None,
            "r2": None,
            "allreduce_mb": None,
            "allreduce_bw_mbps": None,
        },
    ]
    (bench_dir / "results.json").write_text(json.dumps({"baseline": baseline, "rows": rows}, indent=2))
    with (bench_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    report = f"""# RandForest Benchmark & Optimus Compatibility Report

Generated: `{datetime.now(timezone.utc).isoformat()}`

## Workload & Dataset

- **Model**: 20-tree CART Random Forest Regressor (`max_depth=6`, pure NumPy local baseline)
- **Dataset**: UCI Wine Quality Red (`{baseline['train_samples']}` train / `{baseline['test_samples']}` test, 11 physicochemical features -> quality score, [source]({DATASET_URL}))
- **Optimus Compatibility**: **Not compatible with Optimus PyTorch DDP**

## Why Random Forest (and Kernel SVR) Cannot Run on Optimus DDP

1. **No differentiable parameter tensors**: Optimus `Trainer` distributes training via PyTorch `DistributedDataParallel` (DDP) over the Gloo backend, which registers autograd backward hooks on `nn.Module` parameters and synchronizes dense FP32 gradient buckets with Ring AllReduce.
2. **Discrete histogram / threshold splits**: Decision trees partition feature space via greedy impurity/variance thresholds rather than stochastic gradient descent. Each tree is independent, and there is no gradient vector to AllReduce across workers.
3. **Kernel SVR contrast**: Standard dual-QP kernel SVR similarly solves a quadratic program over support-vector dual coefficients rather than SGD over `nn.Module` weights (see `examples/LinearSVR/` for the differentiable linear `L1Loss` PyTorch counterpart).

## Results (1, 2, and 3 Workers)

| Workers | Execution Mode | Status | Train Time (s) | Throughput (samples/s) | Speedup | Train MSE | Test MSE | RMSE | MAE | R² | mAP | Est. Gloo AllReduce BW |
|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | Local single-node NumPy CART | COMPLETED (local) | {baseline['train_s']:.3f} | {baseline['throughput_samples_s']:.1f} | 1.00× (local) | {baseline['train_mse']:.4f} | {baseline['test_mse']:.4f} | {baseline['rmse']:.4f} | {baseline['mae']:.4f} | {baseline['r2']:.4f} | N/A | 0.00 Mb/s |
| 2 | Optimus PyTorch DDP | INCOMPATIBLE | — | — | N/A | — | — | — | — | — | N/A | N/A (not DDP) |
| 3 | Optimus PyTorch DDP | INCOMPATIBLE | — | — | N/A | — | — | — | — | — | N/A | N/A (not DDP) |

## Network Bottleneck & Distributed Training Verdict

- **Did distributed training improve it?**: **No — N/A for PyTorch DDP.** Distributing Random Forest across Raspberry Pis would require tree-bagging task parallelism (shipping independent subsets/trees over RPC/MPI and averaging predictions at inference) or histogram-based GBDT (XGBoost/LightGBM), not PyTorch DDP gradient AllReduce.
- **Estimated Gloo AllReduce Bandwidth**: `0 Mb/s` (no Gloo process group or gradient tensors exist).
"""
    (HERE / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Saved RandForest artifacts to '{bench_dir}' and '{HERE / 'REPORT.md'}'.")


if __name__ == "__main__":
    main()
