# EfficientNet-B0 Distributed Benchmark Report

Generated: `2026-12-06T15:05:01.036798+00:00`

## Workload & Dataset

- **Model**: `torchvision.models.efficientnet_b0` (`4,020,358` trainable parameters, `16.0814 MB` FP32 gradient tensor)
- **Dataset**: Imagenette-160 subset (600 train / 200 test across 10 classes, 64x64 RGB) ([source](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz))
- **Training budget**: `3` epochs, global batch size `24`, optimizer `SGD(lr=0.01)`, loss `CrossEntropyLoss`
- **Network fabric**: Ethernet, link speed read from each worker's `eth0` during the runs: `pi02.local` 1000 Mb/s, `pi03.local` 1000 Mb/s

## Benchmark Results (1, 2, and 3 Workers)

| Workers | Status | Train Time (s) | Job Duration (s) | Throughput (samples/s) | Speedup (Train / Job) | Efficiency (Train / Job) | Train Loss | Test Loss | Accuracy | mAP (Macro AP) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | COMPLETED | 66.85 | 74.86 | 26.9 | 1.00× / 1.00× | 100.0% / 100.0% | 3.7170 | 20.2580 | 12.50% | 0.1446 |
| 2 | COMPLETED | 82.37 | 92.79 | 21.9 | 0.81× / 0.81× | 40.6% / 40.3% | 3.3595 | 9.4300 | 12.00% | 0.1951 |
| 3 | COMPLETED | 70.87 | 80.89 | 25.4 | 0.94× / 0.93× | 31.4% / 30.8% | 3.4616 | 12.6297 | 10.50% | 0.1354 |

> **Note on mAP**: For single-label image/tabular classification, `mAP` reports Macro One-vs-Rest Average Precision (PR-AUC) on the held-out test set. Object-detection box `mAP@0.5` is N/A.

## Estimated Gloo AllReduce Bandwidth Consumption & Network Bottleneck

Using Ring AllReduce in FP32 ($M = 4 \times P$ bytes), each rank sends and receives $2 \cdot \frac{W - 1}{W} \cdot M$ bytes per optimizer step for $W \ge 2$ ($0$ for $W = 1$).

| Workers | Steps / Rank | Ring Factor | Per-Step Payload / Rank (MB) | Total Volume / Rank (MB TX & RX) | Est. AllReduce Bandwidth (Mb/s) | Measured `eth0` TX / RX (Mb/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 75 | 0.000 | 0.0000 | 0.000 | 0.00 | — |
| 2 | 75 | 1.000 | 16.0814 | 1206.107 | 117.14 | 104.63 / 111.05 |
| 3 | 75 | 1.333 | 21.4419 | 1608.143 | 181.54 | 160.04 / 168.89 |

## Did Distributed Training Improve Performance?

- **Verdict**: **No — distributed training did not provide meaningful end-to-end speedup for this workload.**
- **Scaling**: Pure training time moved from **66.85 s** (1 worker) to **82.37 s** (2 workers) — **0.81× speedup (40.6% scaling efficiency)**. Including Optimus startup, cache reconciliation, and checkpointing, full job duration moved from **74.86 s** to **92.79 s** (**0.81× speedup, 40.3% efficiency**).
- **Network Bottleneck**: Estimated Gloo AllReduce bandwidth on 2 workers is **117.14 Mb/s** (1206.11 MB per rank over 82.37 s), which fits comfortably inside the 1000 Mb/s (1 Gbps) full-duplex link (11.7% of link capacity). On the previous 100 Mb/s switch, this gradient rate saturated Ethernet and caused severe slowdown; the 1 Gbps switch eliminated that link bottleneck.
- **3 Workers**: Pure training time **70.87 s** — **0.94× speedup (31.4% efficiency)**; job duration **80.89 s** (**0.93×**). Each rank moved **1608.1 MB** of gradients, a line-rate floor of **12.9 s** on 1 Gb/s.
