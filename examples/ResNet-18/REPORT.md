# ResNet-18 Distributed Benchmark Report

Generated: `2026-12-06T15:05:01.041787+00:00`

## Workload & Dataset

- **Model**: `torchvision.models.resnet18` (`11,181,642` trainable parameters, `44.7266 MB` FP32 gradient tensor)
- **Dataset**: CIFAR-10 subset (900 train / 200 test across 10 classes, 32x32 RGB) ([source](https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz))
- **Training budget**: `3` epochs, global batch size `36`, optimizer `SGD(lr=0.01)`, loss `CrossEntropyLoss`
- **Network fabric**: Ethernet, link speed read from each worker's `eth0` during the runs: `pi02.local` 1000 Mb/s, `pi03.local` 1000 Mb/s

## Benchmark Results (1, 2, and 3 Workers)

| Workers | Status | Train Time (s) | Job Duration (s) | Throughput (samples/s) | Speedup (Train / Job) | Efficiency (Train / Job) | Train Loss | Test Loss | Accuracy | mAP (Macro AP) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | COMPLETED | 120.91 | 131.28 | 22.3 | 1.00× / 1.00× | 100.0% / 100.0% | 1.8391 | 2.2659 | 33.50% | 0.3535 |
| 2 | COMPLETED | 104.65 | 115.55 | 25.8 | 1.16× / 1.14× | 57.8% / 56.8% | 2.0809 | 3.1369 | 26.50% | 0.2982 |
| 3 | COMPLETED | 93.76 | 110.93 | 28.8 | 1.29× / 1.18× | 43.0% / 39.4% | 2.3166 | 2.4054 | 19.00% | 0.2635 |

> **Note on mAP**: For single-label image/tabular classification, `mAP` reports Macro One-vs-Rest Average Precision (PR-AUC) on the held-out test set. Object-detection box `mAP@0.5` is N/A.

## Estimated Gloo AllReduce Bandwidth Consumption & Network Bottleneck

Using Ring AllReduce in FP32 ($M = 4 \times P$ bytes), each rank sends and receives $2 \cdot \frac{W - 1}{W} \cdot M$ bytes per optimizer step for $W \ge 2$ ($0$ for $W = 1$).

| Workers | Steps / Rank | Ring Factor | Per-Step Payload / Rank (MB) | Total Volume / Rank (MB TX & RX) | Est. AllReduce Bandwidth (Mb/s) | Measured `eth0` TX / RX (Mb/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 75 | 0.000 | 0.0000 | 0.000 | 0.00 | — |
| 2 | 75 | 1.000 | 44.7266 | 3354.493 | 256.43 | 233.37 / 245.53 |
| 3 | 75 | 1.333 | 59.6354 | 4472.657 | 381.64 | 324.42 / 339.92 |

## Did Distributed Training Improve Performance?

- **Verdict**: **Yes — distributed training improved throughput and reduced training time.**
- **Scaling**: Pure training time moved from **120.91 s** (1 worker) to **104.65 s** (2 workers) — **1.16× speedup (57.8% scaling efficiency)**. Including Optimus startup, cache reconciliation, and checkpointing, full job duration moved from **131.28 s** to **115.55 s** (**1.14× speedup, 56.8% efficiency**).
- **Network Bottleneck**: Estimated Gloo AllReduce bandwidth on 2 workers is **256.43 Mb/s** (3354.49 MB per rank over 104.65 s), which fits comfortably inside the 1000 Mb/s (1 Gbps) full-duplex link (25.6% of link capacity). On the previous 100 Mb/s switch, this gradient rate saturated Ethernet and caused severe slowdown; the 1 Gbps switch eliminated that link bottleneck.
- **3 Workers**: Pure training time **93.76 s** — **1.29× speedup (43.0% efficiency)**; job duration **110.93 s** (**1.18×**). Each rank moved **4472.7 MB** of gradients, a line-rate floor of **35.8 s** on 1 Gb/s.
