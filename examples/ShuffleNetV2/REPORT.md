# ShuffleNetV2 Distributed Benchmark Report

Generated: `2026-12-06T15:05:01.024217+00:00`

## Workload & Dataset

- **Model**: `torchvision.models.shufflenet_v2_x1_0` (`1,263,854` trainable parameters, `5.0554 MB` FP32 gradient tensor)
- **Dataset**: CIFAR-10 subset (900 train / 200 test across 10 classes, 32x32 RGB) ([source](https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz))
- **Training budget**: `3` epochs, global batch size `36`, optimizer `SGD(lr=0.01)`, loss `CrossEntropyLoss`
- **Network fabric**: Ethernet, link speed read from each worker's `eth0` during the runs: `pi02.local` 1000 Mb/s, `pi03.local` 1000 Mb/s

## Benchmark Results (1, 2, and 3 Workers)

| Workers | Status | Train Time (s) | Job Duration (s) | Throughput (samples/s) | Speedup (Train / Job) | Efficiency (Train / Job) | Train Loss | Test Loss | Accuracy | mAP (Macro AP) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | COMPLETED | 14.74 | 22.28 | 183.2 | 1.00× / 1.00× | 100.0% / 100.0% | 2.3262 | 2.6335 | 21.50% | 0.1819 |
| 2 | COMPLETED | 21.01 | 30.33 | 128.5 | 0.70× / 0.73× | 35.1% / 36.7% | 2.3511 | 2.3390 | 19.00% | 0.2296 |
| 3 | COMPLETED | 21.70 | 32.41 | 124.4 | 0.68× / 0.69× | 22.6% / 22.9% | 2.4046 | 2.2360 | 21.50% | 0.2474 |

> **Note on mAP**: For single-label image/tabular classification, `mAP` reports Macro One-vs-Rest Average Precision (PR-AUC) on the held-out test set. Object-detection box `mAP@0.5` is N/A.

## Estimated Gloo AllReduce Bandwidth Consumption & Network Bottleneck

Using Ring AllReduce in FP32 ($M = 4 \times P$ bytes), each rank sends and receives $2 \cdot \frac{W - 1}{W} \cdot M$ bytes per optimizer step for $W \ge 2$ ($0$ for $W = 1$).

| Workers | Steps / Rank | Ring Factor | Per-Step Payload / Rank (MB) | Total Volume / Rank (MB TX & RX) | Est. AllReduce Bandwidth (Mb/s) | Measured `eth0` TX / RX (Mb/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 75 | 0.000 | 0.0000 | 0.000 | 0.00 | — |
| 2 | 75 | 1.000 | 5.0554 | 379.156 | 144.36 | 100.66 / 107.07 |
| 3 | 75 | 1.333 | 6.7406 | 505.542 | 186.34 | 125.64 / 132.79 |

## Did Distributed Training Improve Performance?

- **Verdict**: **No — distributed training did not provide meaningful end-to-end speedup for this workload.**
- **Scaling**: Pure training time moved from **14.74 s** (1 worker) to **21.01 s** (2 workers) — **0.70× speedup (35.1% scaling efficiency)**. Including Optimus startup, cache reconciliation, and checkpointing, full job duration moved from **22.28 s** to **30.33 s** (**0.73× speedup, 36.7% efficiency**).
- **Network Bottleneck**: Estimated Gloo AllReduce bandwidth on 2 workers is **144.36 Mb/s** (379.16 MB per rank over 21.01 s), which fits comfortably inside the 1000 Mb/s (1 Gbps) full-duplex link (14.4% of link capacity). On the previous 100 Mb/s switch, this gradient rate saturated Ethernet and caused severe slowdown; the 1 Gbps switch eliminated that link bottleneck.
- **3 Workers**: Pure training time **21.70 s** — **0.68× speedup (22.6% efficiency)**; job duration **32.41 s** (**0.69×**). Each rank moved **505.5 MB** of gradients, a line-rate floor of **4.0 s** on 1 Gb/s.
