# MobileNetV2 Distributed Benchmark Report

Generated: `2026-12-06T15:05:01.029456+00:00`

## Workload & Dataset

- **Model**: `torchvision.models.mobilenet_v2` (`2,236,682` trainable parameters, `8.9467 MB` FP32 gradient tensor)
- **Dataset**: Imagewoof-160 subset (600 train / 200 test across 10 dog breeds, 64x64 RGB) ([source](https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-160.tgz))
- **Training budget**: `3` epochs, global batch size `24`, optimizer `SGD(lr=0.01)`, loss `CrossEntropyLoss`
- **Network fabric**: Ethernet, link speed read from each worker's `eth0` during the runs: `pi02.local` 1000 Mb/s, `pi03.local` 1000 Mb/s

## Benchmark Results (1, 2, and 3 Workers)

| Workers | Status | Train Time (s) | Job Duration (s) | Throughput (samples/s) | Speedup (Train / Job) | Efficiency (Train / Job) | Train Loss | Test Loss | Accuracy | mAP (Macro AP) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | COMPLETED | 52.84 | 60.52 | 34.1 | 1.00× / 1.00× | 100.0% / 100.0% | 2.4337 | 2.7867 | 17.00% | 0.2069 |
| 2 | COMPLETED | 45.53 | 53.58 | 39.5 | 1.16× / 1.13× | 58.0% / 56.5% | 2.5948 | 3.8373 | 9.50% | 0.1207 |
| 3 | COMPLETED | 44.89 | 54.68 | 40.1 | 1.18× / 1.11× | 39.2% / 36.9% | 2.5097 | 3.6471 | 14.00% | 0.1350 |

> **Note on mAP**: For single-label image/tabular classification, `mAP` reports Macro One-vs-Rest Average Precision (PR-AUC) on the held-out test set. Object-detection box `mAP@0.5` is N/A.

## Estimated Gloo AllReduce Bandwidth Consumption & Network Bottleneck

Using Ring AllReduce in FP32 ($M = 4 \times P$ bytes), each rank sends and receives $2 \cdot \frac{W - 1}{W} \cdot M$ bytes per optimizer step for $W \ge 2$ ($0$ for $W = 1$).

| Workers | Steps / Rank | Ring Factor | Per-Step Payload / Rank (MB) | Total Volume / Rank (MB TX & RX) | Est. AllReduce Bandwidth (Mb/s) | Measured `eth0` TX / RX (Mb/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 75 | 0.000 | 0.0000 | 0.000 | 0.00 | — |
| 2 | 75 | 1.000 | 8.9467 | 671.005 | 117.89 | 100.79 / 107.49 |
| 3 | 75 | 1.333 | 11.9290 | 894.673 | 159.42 | 131.73 / 139.52 |

## Did Distributed Training Improve Performance?

- **Verdict**: **Yes — distributed training improved throughput and reduced training time.**
- **Scaling**: Pure training time moved from **52.84 s** (1 worker) to **45.53 s** (2 workers) — **1.16× speedup (58.0% scaling efficiency)**. Including Optimus startup, cache reconciliation, and checkpointing, full job duration moved from **60.52 s** to **53.58 s** (**1.13× speedup, 56.5% efficiency**).
- **Network Bottleneck**: Estimated Gloo AllReduce bandwidth on 2 workers is **117.89 Mb/s** (671.00 MB per rank over 45.53 s), which fits comfortably inside the 1000 Mb/s (1 Gbps) full-duplex link (11.8% of link capacity). On the previous 100 Mb/s switch, this gradient rate saturated Ethernet and caused severe slowdown; the 1 Gbps switch eliminated that link bottleneck.
- **3 Workers**: Pure training time **44.89 s** — **1.18× speedup (39.2% efficiency)**; job duration **54.68 s** (**1.11×**). Each rank moved **894.7 MB** of gradients, a line-rate floor of **7.2 s** on 1 Gb/s.
