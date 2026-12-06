# Optimus examples: 1, 2 and 3-worker benchmark

Every example in this folder was run on 1, 2 and 3 Raspberry Pi workers over the new 1 Gb/s Ethernet switch. This report puts the results side by side and explains which workloads gain from distributed training and why. Per-model detail, raw CSV/JSON and worker logs are in each model's folder (`<Model>/REPORT.md`, `<Model>/benchmark/`).

**Run:** 6 December 2026, 20:39–21:01 (Asia/Dhaka), one trial per configuration, all models in one session. LinearSVR was re-run at 21:05 after a controller timeout fix (see [Issues found](#issues-found-during-the-run)).

## Setup

| | |
|---|---|
| Workers | `pi02`, `pi03`, `pi05`: Raspberry Pi 5, ~8 GB RAM, Python 3.11, torch 2.14.1+cpu, Gloo backend |
| Network | Gigabit switch. `eth0` reads 1000 Mb/s on all three Pis; the controller (`enp37s0`) is also wired at 1000 Mb/s |
| Controller | `isaac.local`, which also serves datasets and checkpoints over NFS |
| Method | Strong scaling: each model keeps the same global batch, epochs and data for 1, 2 and 3 workers; per-worker batch = global ÷ workers. Same number of optimizer steps per rank in every configuration. Caches were warmed before the first run. |
| Train time | Sum of epoch times of the **slowest** rank (forward, backward, gradient all-reduce, optimizer). Excludes startup. |
| Job time | Controller-side, from submission to completion: adds worker startup, rendezvous, checkpoint and final-model export. Polled every ~2 s, so short jobs are only accurate to about ±2 s. |
| Speedup / efficiency | speedup = 1-worker time ÷ N-worker time; efficiency = speedup ÷ N (100% = perfect linear scaling) |

## Side-by-side results

Quality is accuracy on the held-out test split for classifiers, R² for regressors. Sorted by model size.

| Model | Parameters | Train s, 1 w | 2 w | 3 w | Speedup 2 w | Speedup 3 w | Efficiency 3 w | Job s (1 / 2 / 3 w) | Quality (1 / 2 / 3 w) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LinearRegression | 6 | 0.72 | 0.95 | 1.55 | 0.76× | 0.47× | 16% | 6.1 / 6.1 / 8.1 | R² 0.484 / 0.485 / 0.484 |
| LinearSVR | 12 | 1.37 | 1.89 | 2.87 | 0.72× | 0.48× | 16% | 6.1 / 8.1 / 8.1 | R² 0.252 / 0.246 / 0.247 |
| LogisticRegression | 62 | 0.51 | 1.38 | 2.29 | 0.37× | 0.22× | 7% | 12.1 / 6.1 / 8.1 | 99.2% / 99.2% / 99.2% |
| ShuffleNetV2 | 1.26 M | 14.74 | 21.01 | 21.70 | 0.70× | 0.68× | 23% | 22.3 / 30.3 / 32.4 | 21.5% / 19.0% / 21.5% |
| MobileNetV2 | 2.24 M | 52.84 | 45.53 | 44.89 | 1.16× | 1.18× | 39% | 60.5 / 53.6 / 54.7 | 17.0% / 9.5% / 14.0% |
| EfficientNet-B0 | 4.02 M | 66.85 | 82.37 | 70.87 | 0.81× | 0.94× | 31% | 74.9 / 92.8 / 80.9 | 12.5% / 12.0% / 10.5% |
| ResNet-18 | 11.18 M | 120.91 | 104.65 | 93.76 | 1.16× | 1.29× | 43% | 131.3 / 115.6 / 110.9 | 33.5% / 26.5% / 19.0% |
| ResNet-50 | 23.53 M | 109.93 | 81.82 | 63.16 | 1.34× | **1.74×** | **58%** | 120.1 / 95.0 / 77.3 | 10.0% / 10.0% / 10.0% |
| RandForest | — | 0.60 (local) | n/a | n/a | — | — | — | — | R² 0.398 (local only) |

All 24 distributed runs completed with 0 restarts. RandForest is a tree ensemble with no gradients, so it cannot use DDP; its script reports a single-machine baseline only.

### Workloads

| Model | Dataset (train / test) | Epochs | Global batch | Optimizer |
|---|---|---:|---:|---|
| LinearRegression | UCI Airfoil Self-Noise (1,200 / 303) | 30 | 60 | Adam 0.05, MSE |
| LinearSVR | UCI Wine Quality White (3,900 / 998) | 20 | 60 | SGD 0.02, L1 + weight decay |
| LogisticRegression | UCI Breast Cancer Wisconsin (450 / 119) | 30 | 30 | SGD 0.03, cross-entropy |
| ShuffleNetV2 | CIFAR-10 subset, 32×32 (900 / 200) | 3 | 36 | SGD 0.01, cross-entropy |
| MobileNetV2 | Imagewoof subset, 64×64 (600 / 200) | 3 | 24 | SGD 0.01, cross-entropy |
| EfficientNet-B0 | Imagenette subset, 64×64 (600 / 200) | 3 | 24 | SGD 0.01, cross-entropy |
| ResNet-18 | CIFAR-10 subset, 32×32 (900 / 200) | 3 | 36 | SGD 0.01, cross-entropy |
| ResNet-50 | Imagenette subset, 64×64 (360 / 100) | 2 | 36 | SGD 0.01, cross-entropy |
| RandForest | UCI Wine Quality Red | — | — | 20 trees, depth 6, NumPy CART |

## Network: is 1 Gb/s still the bottleneck?

DDP all-reduces the full FP32 gradient every step. With ring all-reduce each rank sends (and receives) 2·(N−1)/N × the gradient size per step. The harness's estimate matched the `eth0` byte counters to within 1% (for example ResNet-18 on 3 workers: 4,473 MB estimated, 4,495–4,498 MB measured per rank).

"Line-rate floor" is the time it takes just to move those bytes at full link speed, with no compute at all.

| Model (3 workers) | Gradient MB | Steps / rank | MB per step per rank | Total MB per rank | Floor at 1 Gb/s (s) | Floor at 100 Mb/s (s) | Ideal compute, 1-w time ÷ 3 (s) | Measured train (s) | Average all-reduce rate (Mb/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LinearRegression | <0.01 | 600 | <0.01 | <1 | 0.0 | 0.0 | 0.2 | 1.6 | <1 |
| LinearSVR | <0.01 | 1300 | <0.01 | <1 | 0.0 | 0.0 | 0.5 | 2.9 | <1 |
| LogisticRegression | <0.01 | 450 | <0.01 | <1 | 0.0 | 0.0 | 0.2 | 2.3 | 1 |
| ShuffleNetV2 | 5.06 | 75 | 6.74 | 506 | 4.0 | 40 | 4.9 | 21.7 | 186 |
| MobileNetV2 | 8.95 | 75 | 11.93 | 895 | 7.2 | 72 | 17.6 | 44.9 | 159 |
| EfficientNet-B0 | 16.08 | 75 | 21.44 | 1,608 | 12.9 | 129 | 22.3 | 70.9 | 182 |
| ResNet-18 | 44.73 | 75 | 59.64 | 4,473 | 35.8 | 358 | 40.3 | 93.8 | 382 |
| ResNet-50 | 94.11 | 20 | 125.49 | 2,510 | 20.1 | 201 | 36.6 | 63.2 | 318 |

Average rates stay well below the 1000 Mb/s link, so the switch is no longer the limit. At 100 Mb/s the gradient traffic alone would have taken longer than the entire gigabit run for every CNN (for example ResNet-18: at least 358 s of transfer vs 93.8 s total training).

### Compared with the old 100 Mb/s switch

The earlier real-cluster benchmark (`benchmark/BENCHMARK.md` at commit `48ade94`, run on the 100 Mb/s switch) used the same Pis and Gloo. The workloads differ slightly, so compare trends, not exact values:

| Workload | Network | 1 w train s | 2 w | 3 w | Speedup 3 w |
|---|---|---:|---:|---:|---:|
| ResNet-18 (old: pretrained, 600 samples, global batch 12, 3 epochs) | 100 Mb/s | 111.9 | 626.8 | 826.2 | **0.14×** (7× slower) |
| ResNet-18 (now: 900 samples, global batch 36, 3 epochs) | 1 Gb/s | 120.9 | 104.7 | 93.8 | **1.29×** |
| Logistic regression (old `nano_lr`: same data, 30 epochs, global batch 30) | 100 Mb/s | 0.54 | 1.07 | 1.68 | 0.32× |
| LogisticRegression (now, same budget) | 1 Gb/s | 0.51 | 1.38 | 2.29 | 0.22× |

For ResNet-18 the switch changed distributed training from 7× slower to 1.29× faster. For logistic regression it changed nothing: its 62-parameter gradient is a few hundred bytes, so it was never limited by bandwidth.

## Analysis

**1. Distributed training now helps large CNNs.** ResNet-50 got the best result: 1.74× on 3 workers (58% efficiency), cutting training from 110 s to 63 s. ResNet-18 reached 1.29×, and MobileNetV2 1.18×. ResNet-50 scales best because each step does a lot of compute (a deep network on 64×64 images) for each byte of gradient exchanged, and it runs only 20 steps per rank. Its measured time (63.2 s) is close to ideal compute plus the line-rate floor (36.6 + 20.1 = 56.7 s).

**2. Tiny models always get slower.** The linear and logistic models have 6–62 parameters. One step takes microseconds, while each all-reduce costs a fixed delay between Pis regardless of size: about 0.4–1.9 ms per step on 2 workers and 1.2–3.9 ms on 3. With 450–1,300 steps, adding workers only adds those delays. Their job times are dominated by 5–7 s of Optimus startup and export, so the total barely changes. These models should run on one worker, or on the controller.

**3. Light CNNs fall between the two.** ShuffleNetV2 (0.68×) and EfficientNet-B0 (0.94×) are slower on 3 workers than on 1, even though bandwidth explains only part of it. For ShuffleNetV2, ideal compute plus the floor is 8.9 s, but it measured 21.7 s. These networks are built from many small depthwise layers and are cheap per image. Splitting the global batch leaves 8–12 images per worker, which a Pi CPU processes inefficiently, and every step still pays the fixed synchronization cost. EfficientNet-B0 on 2 workers (82 s vs 67 s on 1) is the clearest case where splitting was not worth it.

**4. Gains level off at 3 workers.** Adding the third worker adds a third of the gradient traffic per rank (ring factor 1.0 → 1.33) and another rank that everyone waits for. MobileNetV2 improved only from 1.16× to 1.18×. ResNet-18 rose from 1.16× to 1.29×. Only ResNet-50 kept scaling strongly (1.34× → 1.74×).

**5. Treat the quality columns as smoke tests, not results.** These runs train for 2–3 epochs on a few hundred images, from random weights.
- The classical models are stable across worker counts: identical accuracy (99.2%) and R² within 0.006.
- Accuracy for MobileNetV2, EfficientNet-B0 and ResNet-50 is at or near chance (10% for 10 classes).
- ResNet-50's training loss (6.0–8.9) is well above chance level (ln 10 ≈ 2.3), and its test loss is in the thousands. That is consistent with training diverging under SGD 0.01 at these tiny batch sizes, not with a distribution problem.
- ResNet-18 is the only CNN that learned meaningfully, and its accuracy drops with more workers (33.5% → 26.5% → 19.0%). DDP keeps BatchNorm statistics per worker, so each worker normalizes over 36 → 18 → 12 images. That likely explains the drop. Same budget, different statistics: a fixed global batch does not guarantee the same learning curve for BatchNorm networks.

**6. Startup cost matters for short jobs.** Every job pays roughly 5–17 s outside the training loop: scheduling, worker start, rendezvous, checkpoint and model export (job time minus train time above). For jobs under a minute, that overhead decides whether distribution pays off.

### When to use more workers on this cluster

| Workload | Recommendation |
|---|---|
| Classical or linear models, < 10 K parameters | 1 worker, or train on the controller |
| Light mobile CNNs (ShuffleNet, EfficientNet-B0) at small batch | 1 worker; distribute only with ≥ 32 images per worker |
| Mid/large CNNs (ResNet-18/50, MobileNetV2) | 2–3 workers; expect 1.2–1.7× |
| Non-gradient models (random forests, boosting) | Not supported by DDP; run locally |

For better scaling, raise the per-worker batch (the global batch now shrinks per worker as N grows), train longer so the fixed startup cost is spread out, and consider gradient accumulation or FP16 gradient compression for the largest models.

## Issues found during the run

1. **Job submission timed out (fixed).** The LinearSVR 3-worker run restarted once with `Timeout talking to http://pi02.local:45870/v1/jobs`. The controller allowed the default 3 s for `POST /v1/jobs`, but a worker accepting a job first checks shared storage (up to 2 s) and then starts the training process. Right after the previous job, pi02 needed more than 3 s. The restart doubled that run's job time (16.6 s). Fix: `SUBMIT_TIMEOUT_S = 20` in `src/optimus/controller/launcher.py`. The LinearSVR rerun had 0 restarts and 8.1 s job time.
2. **pi05's network counters were not recorded.** The harness reads `eth0` counters over `ssh pi@pi05.local`, but pi05's SSH key was saved only under its IP (192.168.0.106), so BatchMode SSH refused it. Measured traffic therefore covers pi02/pi03 only, and pi05 (rank 0 in every run) is missing from the per-model "Network fabric" line. pi05's link was checked separately at 1000 Mb/s, and the key has since been added under `pi05.local`.
3. **All 1-worker baselines ran on pi05**, because the scheduler always picks it first. If pi05 is slightly faster or slower than the others, every speedup shifts a little. Running the baselines on each Pi would remove that bias.
4. **Per-model reports were stale:** they hard-coded "pi02, pi03" as the network fabric and only analysed 1 vs 2 workers. `common.py` now reads the hosts and link speeds from the run and adds a 3-worker analysis. The reports were regenerated from the saved results without retraining.

## Reproduce

```bash
cd ~ && /path/to/OptimusDL/.venv/bin/python /path/to/OptimusDL/examples/<Model>/run.py   # 1, 2, 3 workers
```

Each `run.py` rewrites `<Model>/benchmark/results.{csv,json}`, worker logs and `<Model>/REPORT.md`.
