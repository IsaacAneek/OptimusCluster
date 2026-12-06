# ResNet-50 Distributed Benchmark Report

Generated: `2026-12-06T15:05:01.044765+00:00`

## Workload & Dataset

- **Model**: `torchvision.models.resnet50` (`23,528,522` trainable parameters, `94.1141 MB` FP32 gradient tensor)
- **Dataset**: Imagenette-160 subset (360 train / 100 test across 10 classes, 64x64 RGB) ([source](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz))
- **Training budget**: `2` epochs, global batch size `36`, optimizer `SGD(lr=0.01)`, loss `CrossEntropyLoss`
- **Network fabric**: Ethernet, link speed read from each worker's `eth0` during the runs: `pi02.local` 1000 Mb/s, `pi03.local` 1000 Mb/s

## Benchmark Results (1, 2, and 3 Workers)

| Workers | Status | Train Time (s) | Job Duration (s) | Throughput (samples/s) | Speedup (Train / Job) | Efficiency (Train / Job) | Train Loss | Test Loss | Accuracy | mAP (Macro AP) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | COMPLETED | 109.93 | 120.08 | 6.5 | 1.00× / 1.00× | 100.0% / 100.0% | 5.9845 | 5992.4067 | 10.00% | 0.1931 |
| 2 | COMPLETED | 81.82 | 95.03 | 8.8 | 1.34× / 1.26× | 67.2% / 63.2% | 7.4816 | 8351.2832 | 10.00% | 0.2043 |
| 3 | COMPLETED | 63.16 | 77.28 | 11.4 | 1.74× / 1.55× | 58.0% / 51.8% | 8.9176 | 16329.9102 | 10.00% | 0.2264 |

> **Note on mAP**: For single-label image/tabular classification, `mAP` reports Macro One-vs-Rest Average Precision (PR-AUC) on the held-out test set. Object-detection box `mAP@0.5` is N/A.

## Estimated Gloo AllReduce Bandwidth Consumption & Network Bottleneck

Using Ring AllReduce in FP32 ($M = 4 \times P$ bytes), each rank sends and receives $2 \cdot \frac{W - 1}{W} \cdot M$ bytes per optimizer step for $W \ge 2$ ($0$ for $W = 1$).

| Workers | Steps / Rank | Ring Factor | Per-Step Payload / Rank (MB) | Total Volume / Rank (MB TX & RX) | Est. AllReduce Bandwidth (Mb/s) | Measured `eth0` TX / RX (Mb/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20 | 0.000 | 0.0000 | 0.000 | 0.00 | — |
| 2 | 20 | 1.000 | 94.1141 | 1882.282 | 184.05 | 159.28 / 173.77 |
| 3 | 20 | 1.333 | 125.4855 | 2509.709 | 317.90 | 261.22 / 281.41 |

## Did Distributed Training Improve Performance?

- **Verdict**: **Yes — distributed training improved throughput and reduced training time.**
- **Scaling**: Pure training time moved from **109.93 s** (1 worker) to **81.82 s** (2 workers) — **1.34× speedup (67.2% scaling efficiency)**. Including Optimus startup, cache reconciliation, and checkpointing, full job duration moved from **120.08 s** to **95.03 s** (**1.26× speedup, 63.2% efficiency**).
- **Network Bottleneck**: Estimated Gloo AllReduce bandwidth on 2 workers is **184.05 Mb/s** (1882.28 MB per rank over 81.82 s), which fits comfortably inside the 1000 Mb/s (1 Gbps) full-duplex link (18.4% of link capacity). On the previous 100 Mb/s switch, this gradient rate saturated Ethernet and caused severe slowdown; the 1 Gbps switch eliminated that link bottleneck.
- **3 Workers**: Pure training time **63.16 s** — **1.74× speedup (58.0% efficiency)**; job duration **77.28 s** (**1.55×**). Each rank moved **2509.7 MB** of gradients, a line-rate floor of **20.1 s** on 1 Gb/s.
