# LinearSVR Distributed Benchmark Report

Generated: `2026-12-06T15:04:59.396377+00:00`

## Workload & Dataset

- **Model**: PyTorch Linear SVR (`nn.Linear(11, 1)` trained with `nn.L1Loss` + L2 weight decay) (`12` trainable parameters, `0.0000 MB` FP32 gradient tensor)
- **Dataset**: UCI Wine Quality White (3,900 train / 998 test, 11 physicochemical features -> quality score) ([source](https://archive.ics.uci.edu/static/public/186/wine+quality.zip))
- **Training budget**: `20` epochs, global batch size `60`, optimizer `SGD(lr=0.02)`, loss `L1Loss`
- **Network fabric**: Ethernet, link speed read from each worker's `eth0` during the runs: `pi02.local` 1000 Mb/s, `pi03.local` 1000 Mb/s

## Benchmark Results (1, 2, and 3 Workers)

| Workers | Status | Train Time (s) | Job Duration (s) | Throughput (samples/s) | Speedup (Train / Job) | Efficiency (Train / Job) | Train Loss | Test Loss | RMSE | MAE | R² | mAP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | COMPLETED | 1.37 | 6.07 | 56964.0 | 1.00× / 1.00× | 100.0% / 100.0% | 0.5875 | 0.6003 | 0.7629 | 0.6003 | 0.2518 | N/A (regression) |
| 2 | COMPLETED | 1.89 | 8.10 | 41204.0 | 0.72× / 0.75× | 36.2% / 37.5% | 0.5865 | 0.6027 | 0.7657 | 0.6027 | 0.2463 | N/A (regression) |
| 3 | COMPLETED | 2.87 | 8.14 | 27137.8 | 0.48× / 0.75× | 15.9% / 24.9% | 0.5879 | 0.6032 | 0.7651 | 0.6032 | 0.2475 | N/A (regression) |

## Estimated Gloo AllReduce Bandwidth Consumption & Network Bottleneck

Using Ring AllReduce in FP32 ($M = 4 \times P$ bytes), each rank sends and receives $2 \cdot \frac{W - 1}{W} \cdot M$ bytes per optimizer step for $W \ge 2$ ($0$ for $W = 1$).

| Workers | Steps / Rank | Ring Factor | Per-Step Payload / Rank (MB) | Total Volume / Rank (MB TX & RX) | Est. AllReduce Bandwidth (Mb/s) | Measured `eth0` TX / RX (Mb/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1300 | 0.000 | 0.0000 | 0.000 | 0.00 | — |
| 2 | 1300 | 1.000 | 0.0000 | 0.062 | 0.26 | 1.61 / 1.39 |
| 3 | 1300 | 1.333 | 0.0001 | 0.083 | 0.23 | 3.95 / 3.38 |

## Did Distributed Training Improve Performance?

- **Verdict**: **No — distributed training did not provide meaningful end-to-end speedup for this workload.**
- **Scaling**: Pure training time moved from **1.37 s** (1 worker) to **1.89 s** (2 workers) — **0.72× speedup (36.2% scaling efficiency)**. Including Optimus startup, cache reconciliation, and checkpointing, full job duration moved from **6.07 s** to **8.10 s** (**0.75× speedup, 37.5% efficiency**).
- **Network Bottleneck**: Estimated Gloo AllReduce bandwidth on 2 workers is **0.26 Mb/s** (0.06 MB per rank over 1.89 s), which fits comfortably inside the 1000 Mb/s (1 Gbps) full-duplex link (0.0% of link capacity). With tiny parameter tensors (<10 KB), network bandwidth is negligible; the limiting factor is per-step Gloo collective synchronization latency and worker startup/checkpoint overhead (~10–14 s).
- **3 Workers**: Pure training time **2.87 s** — **0.48× speedup (15.9% efficiency)**; job duration **8.14 s** (**0.75×**). Each rank moved **0.1 MB** of gradients, a line-rate floor of **0.0 s** on 1 Gb/s.
- **Workload Notes**: Classic kernel SVR (dual QP optimization in scikit-learn) is not differentiable under PyTorch DDP; this workload implements a DDP-compatible Linear SVR using `nn.Linear(11, 1)` with `L1Loss` and L2 regularization (`weight_decay=1e-4`).
