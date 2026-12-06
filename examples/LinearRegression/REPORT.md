# LinearRegression Distributed Benchmark Report

Generated: `2026-12-06T15:04:59.394431+00:00`

## Workload & Dataset

- **Model**: PyTorch `nn.Linear(5, 1)` (`6` trainable parameters, `0.0000 MB` FP32 gradient tensor)
- **Dataset**: UCI Airfoil Self-Noise (1,200 train / 303 test, 5 standardized features -> sound pressure dB) ([source](https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip))
- **Training budget**: `30` epochs, global batch size `60`, optimizer `Adam(lr=0.05)`, loss `MSELoss`
- **Network fabric**: Ethernet, link speed read from each worker's `eth0` during the runs: `pi02.local` 1000 Mb/s, `pi03.local` 1000 Mb/s

## Benchmark Results (1, 2, and 3 Workers)

| Workers | Status | Train Time (s) | Job Duration (s) | Throughput (samples/s) | Speedup (Train / Job) | Efficiency (Train / Job) | Train Loss | Test Loss | RMSE | MAE | R² | mAP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | COMPLETED | 0.72 | 6.06 | 49694.3 | 1.00× / 1.00× | 100.0% / 100.0% | 0.4987 | 0.4840 | 0.6957 | 0.5354 | 0.4841 | N/A (regression) |
| 2 | COMPLETED | 0.95 | 6.09 | 37980.2 | 0.76× / 1.00× | 38.2% / 49.8% | 0.5032 | 0.4832 | 0.6951 | 0.5353 | 0.4849 | N/A (regression) |
| 3 | COMPLETED | 1.55 | 8.13 | 23200.0 | 0.47× / 0.75× | 15.6% / 24.8% | 0.4237 | 0.4839 | 0.6956 | 0.5349 | 0.4842 | N/A (regression) |

## Estimated Gloo AllReduce Bandwidth Consumption & Network Bottleneck

Using Ring AllReduce in FP32 ($M = 4 \times P$ bytes), each rank sends and receives $2 \cdot \frac{W - 1}{W} \cdot M$ bytes per optimizer step for $W \ge 2$ ($0$ for $W = 1$).

| Workers | Steps / Rank | Ring Factor | Per-Step Payload / Rank (MB) | Total Volume / Rank (MB TX & RX) | Est. AllReduce Bandwidth (Mb/s) | Measured `eth0` TX / RX (Mb/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 600 | 0.000 | 0.0000 | 0.000 | 0.00 | — |
| 2 | 600 | 1.000 | 0.0000 | 0.014 | 0.12 | 0.78 / 0.75 |
| 3 | 600 | 1.333 | 0.0000 | 0.019 | 0.10 | 1.83 / 1.58 |

## Did Distributed Training Improve Performance?

- **Verdict**: **No — distributed training did not provide meaningful end-to-end speedup for this workload.**
- **Scaling**: Pure training time moved from **0.72 s** (1 worker) to **0.95 s** (2 workers) — **0.76× speedup (38.2% scaling efficiency)**. Including Optimus startup, cache reconciliation, and checkpointing, full job duration moved from **6.06 s** to **6.09 s** (**1.00× speedup, 49.8% efficiency**).
- **Network Bottleneck**: Estimated Gloo AllReduce bandwidth on 2 workers is **0.12 Mb/s** (0.01 MB per rank over 0.95 s), which fits comfortably inside the 1000 Mb/s (1 Gbps) full-duplex link (0.0% of link capacity). With tiny parameter tensors (<10 KB), network bandwidth is negligible; the limiting factor is per-step Gloo collective synchronization latency and worker startup/checkpoint overhead (~10–14 s).
- **3 Workers**: Pure training time **1.55 s** — **0.47× speedup (15.6% efficiency)**; job duration **8.13 s** (**0.75×**). Each rank moved **0.0 MB** of gradients, a line-rate floor of **0.0 s** on 1 Gb/s.
