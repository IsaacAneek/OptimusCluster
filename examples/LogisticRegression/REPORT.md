# LogisticRegression Distributed Benchmark Report

Generated: `2026-12-06T15:04:59.399038+00:00`

## Workload & Dataset

- **Model**: PyTorch Logistic Regression (`nn.Linear(30, 2)`) (`62` trainable parameters, `0.0002 MB` FP32 gradient tensor)
- **Dataset**: UCI Breast Cancer Wisconsin Diagnostic (450 train / 119 test, 30 standardized features, binary malignant/benign) ([source](https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip))
- **Training budget**: `30` epochs, global batch size `30`, optimizer `SGD(lr=0.03)`, loss `CrossEntropyLoss`
- **Network fabric**: Ethernet, link speed read from each worker's `eth0` during the runs: `pi02.local` 1000 Mb/s, `pi03.local` 1000 Mb/s

## Benchmark Results (1, 2, and 3 Workers)

| Workers | Status | Train Time (s) | Job Duration (s) | Throughput (samples/s) | Speedup (Train / Job) | Efficiency (Train / Job) | Train Loss | Test Loss | Accuracy | mAP (Macro AP) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | COMPLETED | 0.51 | 12.08 | 26408.1 | 1.00× / 1.00× | 100.0% / 100.0% | 0.0620 | 0.0238 | 99.16% | 1.0000 |
| 2 | COMPLETED | 1.38 | 6.11 | 9786.2 | 0.37× / 1.98× | 18.5% / 98.9% | 0.0732 | 0.0223 | 99.16% | 1.0000 |
| 3 | COMPLETED | 2.29 | 8.13 | 5904.8 | 0.22× / 1.49× | 7.5% / 49.5% | 0.0451 | 0.0242 | 99.16% | 1.0000 |

> **Note on mAP**: For single-label image/tabular classification, `mAP` reports Macro One-vs-Rest Average Precision (PR-AUC) on the held-out test set. Object-detection box `mAP@0.5` is N/A.

## Estimated Gloo AllReduce Bandwidth Consumption & Network Bottleneck

Using Ring AllReduce in FP32 ($M = 4 \times P$ bytes), each rank sends and receives $2 \cdot \frac{W - 1}{W} \cdot M$ bytes per optimizer step for $W \ge 2$ ($0$ for $W = 1$).

| Workers | Steps / Rank | Ring Factor | Per-Step Payload / Rank (MB) | Total Volume / Rank (MB TX & RX) | Est. AllReduce Bandwidth (Mb/s) | Measured `eth0` TX / RX (Mb/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 450 | 0.000 | 0.0000 | 0.000 | 0.00 | — |
| 2 | 450 | 1.000 | 0.0002 | 0.112 | 0.65 | 0.89 / 0.78 |
| 3 | 450 | 1.333 | 0.0003 | 0.149 | 0.52 | 1.50 / 1.33 |

## Did Distributed Training Improve Performance?

- **Verdict**: **No — distributed training did not provide meaningful end-to-end speedup for this workload.**
- **Scaling**: Pure training time moved from **0.51 s** (1 worker) to **1.38 s** (2 workers) — **0.37× speedup (18.5% scaling efficiency)**. Including Optimus startup, cache reconciliation, and checkpointing, full job duration moved from **12.08 s** to **6.11 s** (**1.98× speedup, 98.9% efficiency**).
- **Network Bottleneck**: Estimated Gloo AllReduce bandwidth on 2 workers is **0.65 Mb/s** (0.11 MB per rank over 1.38 s), which fits comfortably inside the 1000 Mb/s (1 Gbps) full-duplex link (0.1% of link capacity). With tiny parameter tensors (<10 KB), network bandwidth is negligible; the limiting factor is per-step Gloo collective synchronization latency and worker startup/checkpoint overhead (~10–14 s).
- **3 Workers**: Pure training time **2.29 s** — **0.22× speedup (7.5% efficiency)**; job duration **8.13 s** (**1.49×**). Each rank moved **0.1 MB** of gradients, a line-rate floor of **0.0 s** on 1 Gb/s.
