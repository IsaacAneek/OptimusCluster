# Real-worker benchmark suite

Three models, each on 1, 2 and 3 physical workers. Read [BENCHMARK.md](BENCHMARK.md)
for measured results, definitions, limitations and developer friction.

From the Optimus repository root:

```bash
# Optional controller dependencies for plots and local YOLO checks:
.venv/bin/pip install --target benchmark/vendor --no-deps -r benchmark/requirements-yolo.txt
.venv/bin/python -m benchmark.prepare
.venv/bin/python -m benchmark.deploy
.venv/bin/python -m benchmark.run
```

Preparation downloads UCI WDBC, CIFAR-10, COCO128 and pretrained image weights.
It creates only `benchmark_*` datasets under the configured default export.
`prepare --dataset-root PATH` can select another export; the controller config
used by the run must match. Downloads are cached in `benchmark/data/`.

Deployment requires idle workers, existing trusted IP host keys in
`.optimus/known_hosts`, key-based `pi` login and noninteractive sudo. It adds
`/opt/optimus/code/benchmark/` and installs pinned YOLO dependencies in its own
vendor directory. It does not reinstall Optimus or restart the daemon.
For a code-only update use `python -m benchmark.deploy --code-only`.

The runner uses Optimus's real scheduler, REST launcher and subprocess executor
with a custom task-aware entrypoint. It preserves the canonical configuration,
uses the existing checkpoint export for result transport and stores controller
run state inside `benchmark/artifacts/runs/`. Run only one matrix at a time.

```bash
# Retry incomplete cases without rerunning completed measurements:
.venv/bin/python -m benchmark.run --skip-completed
# Select specific cases:
.venv/bin/python -m benchmark.run --models heavy_yolo11n --workers 1 2 3
# Optional read-only resource observer, in another terminal; Ctrl+C stops it:
.venv/bin/python -m benchmark.observe
# Regenerate comparison from CSV evidence:
.venv/bin/python -m benchmark.report
```

If a benchmark controller process exits while workers keep running, reattach to
the same persisted job instead of launching duplicate training:

```bash
.venv/bin/python -m benchmark.run --models medium_resnet18 --workers 3 \
  --recover-job EXISTING_BENCHMARK_JOB_ID
```

This requires matching existing `benchmark/artifacts/runs/<job>/` state and worker
outputs on the checkpoint export. It monitors the original ranks; it is not a
durable job queue. Recovered end-to-end timing starts at the persisted JobManager
timestamp; worker training timers are unchanged.

Each case writes `results/<model>/workers_<N>/report.csv`, `ranks.json`, per-rank
epoch CSVs, logs and a final state dictionary. `summary.csv` combines the nine
cases. A blank metric is unavailable/not applicable. Failed startup attempts
from this session are retained separately under `results/startup_failures/`.
Do not mistake those diagnostic cases for completed benchmark measurements.

These are short-budget systems benchmarks. They do not establish convergence,
unseen-COCO generalization, statistically significant speedups, failure recovery,
power/energy consumption or exclusive network overhead. Detection is actual
bounding-box detection, not a classifier relabeled as YOLO.
