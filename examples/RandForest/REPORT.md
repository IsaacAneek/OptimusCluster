# RandForest Benchmark & Optimus Compatibility Report

Generated: `2026-12-06T14:39:01.789399+00:00`

## Workload & Dataset

- **Model**: 20-tree CART Random Forest Regressor (`max_depth=6`, pure NumPy local baseline)
- **Dataset**: UCI Wine Quality Red (`1278` train / `321` test, 11 physicochemical features -> quality score, [source](https://archive.ics.uci.edu/static/public/186/wine+quality.zip))
- **Optimus Compatibility**: **Not compatible with Optimus PyTorch DDP**

## Why Random Forest (and Kernel SVR) Cannot Run on Optimus DDP

1. **No differentiable parameter tensors**: Optimus `Trainer` distributes training via PyTorch `DistributedDataParallel` (DDP) over the Gloo backend, which registers autograd backward hooks on `nn.Module` parameters and synchronizes dense FP32 gradient buckets with Ring AllReduce.
2. **Discrete histogram / threshold splits**: Decision trees partition feature space via greedy impurity/variance thresholds rather than stochastic gradient descent. Each tree is independent, and there is no gradient vector to AllReduce across workers.
3. **Kernel SVR contrast**: Standard dual-QP kernel SVR similarly solves a quadratic program over support-vector dual coefficients rather than SGD over `nn.Module` weights (see `examples/LinearSVR/` for the differentiable linear `L1Loss` PyTorch counterpart).

## Results (1, 2, and 3 Workers)

| Workers | Execution Mode | Status | Train Time (s) | Throughput (samples/s) | Speedup | Train MSE | Test MSE | RMSE | MAE | R² | mAP | Est. Gloo AllReduce BW |
|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | Local single-node NumPy CART | COMPLETED (local) | 0.605 | 2113.7 | 1.00× (local) | 0.2993 | 0.4313 | 0.6567 | 0.5170 | 0.3980 | N/A | 0.00 Mb/s |
| 2 | Optimus PyTorch DDP | INCOMPATIBLE | — | — | N/A | — | — | — | — | — | N/A | N/A (not DDP) |
| 3 | Optimus PyTorch DDP | INCOMPATIBLE | — | — | N/A | — | — | — | — | — | N/A | N/A (not DDP) |

## Network Bottleneck & Distributed Training Verdict

- **Did distributed training improve it?**: **No — N/A for PyTorch DDP.** Distributing Random Forest across Raspberry Pis would require tree-bagging task parallelism (shipping independent subsets/trees over RPC/MPI and averaging predictions at inference) or histogram-based GBDT (XGBoost/LightGBM), not PyTorch DDP gradient AllReduce.
- **Estimated Gloo AllReduce Bandwidth**: `0 Mb/s` (no Gloo process group or gradient tensors exist).
