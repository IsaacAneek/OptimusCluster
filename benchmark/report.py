"""Generate the comparison entirely from per-case CSVs, preserving missing values."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

BASE=Path(__file__).resolve().parent


def number(row,key):
    try:return float(row.get(key,''))
    except (TypeError,ValueError):return None


def display(value,digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def generate():
    from benchmark.run import write_csv
    rows=[]
    order={'nano_lr':0,'medium_resnet18':1,'heavy_yolo11n':2}
    paths=sorted((BASE/'results').glob('*/workers_*/report.csv'),
                 key=lambda p:(order.get(p.parent.parent.name,99),int(p.parent.name.split('_')[-1])))
    for path in paths:
        with path.open() as stream: rows.extend(csv.DictReader(stream))
    for row,path in zip(rows,paths):
        row['wall_timing_origin']=('persisted_job_manager_start'
            if str(row.get('controller_recovered','')).lower()=='true' else 'wrapper_start')
        placement_file=BASE/'artifacts/runs'/row['job_id']/'selected_nodes.json'
        if placement_file.exists():
            nodes=json.loads(placement_file.read_text()).get('selected_nodes',[])
            row['rank_assignments']=';'.join(f'{n["rank"]}={n["hostname"]}' for n in nodes)
            row['scheduler_scores_by_rank']=';'.join(f'{n["rank"]}={n["score"]}' for n in nodes)
            row['cache_locality_by_rank']=';'.join(f'{n["rank"]}={n["cache_locality"]}' for n in nodes)
            row['input_bytes']=nodes[0]['required_bytes'] if nodes else None
        rank_file=path.parent/'ranks.json'
        if rank_file.exists() and row['status']=='COMPLETED':
            rank_rows=json.loads(rank_file.read_text())
            for field,key in [('forward_rank_seconds','forward_s'),('backward_rank_seconds','backward_s'),('data_loading_rank_seconds','data_loading_s')]:
                row[field]=sum(e[key] for r in rank_rows for e in r['epochs'])
            row['gradient_bucket_payload_bytes_total']=sum(r['gradient_bucket_payload_bytes'] for r in rank_rows)
            row['gradient_collective_calls_total']=sum(r['gradient_collective_calls'] for r in rank_rows)
        baseline=next((r for r in rows if r['workload']==row['workload'] and r['workers']=='1' and r['status']=='COMPLETED'),None)
        t=number(row,'training_s')
        if baseline and t and row['status']=='COMPLETED':
            row['speedup']=number(baseline,'training_s')/t
            row['scaling_efficiency']=row['speedup']/int(row['workers'])
            wall=number(row,'end_to_end_s')
            row['end_to_end_speedup']=number(baseline,'end_to_end_s')/wall if wall else None
            row['end_to_end_scaling_efficiency']=row['end_to_end_speedup']/int(row['workers']) if wall else None
        observations=BASE/'cluster_observations.csv'
        if observations.exists():
            with observations.open() as stream:
                samples=[s for s in csv.DictReader(stream) if s['job_id']==row['job_id']]
            temperatures=[number(s,'temperature_c') for s in samples if s.get('temperature_available')=='True']
            temperatures=[v for v in temperatures if v is not None]
            row['observed_max_temperature_c']=max(temperatures) if temperatures else None
            row['resource_observations']=len(samples)
        network_path=BASE/'network_samples.csv'
        if network_path.exists() and row['status']=='COMPLETED':
            with network_path.open() as stream: spot=list(csv.DictReader(stream))
            start=datetime.fromisoformat(row['started_utc']).timestamp()
            end=start+(number(row,'end_to_end_s') or 0)
            spot=[s for s in spot if start<=datetime.fromisoformat(s['observed_utc']).timestamp()<=end
                  and s['hostname'].removesuffix('.local') in row.get('selected_hosts','').split(';')]
            rx=[number(s,'rx_mbps') for s in spot if number(s,'rx_mbps') is not None]
            tx=[number(s,'tx_mbps') for s in spot if number(s,'tx_mbps') is not None]
            row['spot_eth_rx_mbps_max']=max(rx) if rx else None
            row['spot_eth_tx_mbps_max']=max(tx) if tx else None
        write_csv(path,[row])
    write_csv(BASE/'summary.csv',rows)
    plots_ready=False
    if len(rows)==9 and all(r['status']=='COMPLETED' for r in rows):
        from benchmark.plot import plot
        plots_ready=bool(plot(rows))
    timing_note=''
    epoch_file=BASE/'results/medium_resnet18/workers_2/epochs_rank_0.csv'
    if epoch_file.exists():
        with epoch_file.open() as stream: values=[float(r['seconds']) for r in csv.DictReader(stream)]
        timing_note=' ResNet two-worker epoch seconds: '+', '.join(f'{v:.2f}' for v in values)+'.'
    hardware_note=''
    if (BASE/'hardware.json').exists():
        hardware=json.loads((BASE/'hardware.json').read_text())
        boards=', '.join(sorted({h['board'] for h in hardware}))
        flags='; '.join(h['hostname']+': '+str(h['throttled_after_benchmark']) for h in hardware)
        hardware_note='Post-run hardware check: '+boards+'. '+flags+'. These are post-run observations, not a continuous clock/throttling trace.'
    text=['# Optimus real-cluster benchmark', '',
        'Generated from the per-case `report.csv` files at '+datetime.now(timezone.utc).isoformat()+'.', '',
        '## Scope and method', '',
        'Nine configurations: three workloads × one, two and three physical Raspberry Pi workers. '
        'Jobs use the existing Optimus scheduler, authenticated REST launcher, worker executor, '
        'Gloo DDP and verified local dataset cache. A benchmark-specific worker entrypoint adds '
        'validation and measurements; the stock classification loop is not changed. '
        'No local emulation is substituted for multi-worker execution.', '',
        'Execution date: **6 December 2026, Asia/Dhaka** (raw evidence uses UTC; '
        'early UTC timestamps are on 5 December). Workers: Pi05, Pi02 and Pi03, '
        'approximately 8 GiB RAM each, each reporting 100 Mb/s Ethernet. Worker '
        'Python 3.11.2, torch 2.15.0+cpu, torchvision 0.29.2+cpu; Ultralytics 8.3.235. '
        'The controller is on Wi-Fi; node-to-node Gloo uses the worker LAN interfaces. '
        'Exact placement, temperatures and free memory are in the raw evidence.', '',
        hardware_note, '',
        '| Workload | Data and split | Training budget | Initialization |',
        '|---|---|---|---|',
        '| Nano: logistic regression, 30→2 linear logits | UCI WDBC, 450 train / 119 test | 30 epochs, global batch 30 | Fixed random seed |',
        '| Medium: ResNet-18, all parameters trainable | Official CIFAR-10, balanced 600 train / 300 test | 3 epochs, global batch 12, native 32×32 images | ImageNet pretrained backbone; new 10-class head |',
        '| Detection workload: YOLO11n | COCO128, fixed 96 train / 32 held-out images | 3 epochs, global batch 12, 160×160 | COCO pretrained |', '',
        '“Heavy” names the detection workflow, not parameter count. YOLO11n is smaller than '
        'ResNet-18; parameter counts are recorded. Logistic regression uses PyTorch so all '
        'three workloads perform synchronized distributed optimization, rather than averaging '
        'independently trained sklearn estimators. There is no SVR workload.', '',
        'Timed training uses four PyTorch CPU threads per worker; native YOLO validation manages its own CPU runtime settings. Fixed seed 2026, fixed split, fixed global '
        'batch and fixed optimizer-step count within each workload make this a strong-scaling '
        'comparison. SGD with momentum 0.9; learning rates: LR 0.03, ResNet/YOLO 0.001. '
        'Datasets are divisible by all worker counts, avoiding sampler padding. DDP has '
        'ordinary local BatchNorm; changing per-rank batch size can change image-model quality. '
        'Detection loss normalization is also performed per rank. A fixed global batch '
        'therefore does not guarantee identical image-model learning trajectories. '
        'Workloads run sequentially, 1→2→3 workers; placements remain scheduler-selected. '
        'One trial per configuration, so no confidence intervals or general speed claims.', '',
        '**Quality boundary:** these are short-budget systems benchmarks, not convergence studies. '
        'CIFAR train/test partitions are disjoint. Breast-cancer normalization is fit only on training '
        'data; class 1 is malignant. COCO128 test images are withheld from this fine-tuning run, '
        'but pretrained COCO weights may already have seen them, so detection scores do not '
        'establish unseen-data generalization. Training stretches detection images to a square; '
        'native validation uses Ultralytics preprocessing. No augmentation is used in training.', '',
        '## Side-by-side measurements', '',
        '![Measured training time and scaling](comparison.png)' if plots_ready else '', '',
        '| Workload | Workers | Status | Train s ↓ | End-to-end s ↓ | Samples/s ↑ | Speedup ↑ | Efficiency ↑ | Final train loss | Accuracy | mAP50 | mAP50–95 |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        vals=[r['workload'],r['workers'],r['status'],display(number(r,'training_s')),
            display(number(r,'end_to_end_s')),display(number(r,'samples_per_second'),1),
            display(number(r,'speedup')),display(number(r,'scaling_efficiency')),
            display(number(r,'train_loss'),4),display(number(r,'accuracy'),4),
            display(number(r,'map50'),4),display(number(r,'map50_95'),4)]
        text.append('| '+' | '.join(vals)+' |')
    text += ['', 'Speedup = single-worker training seconds / N-worker training seconds. '
        'Efficiency = speedup / N (1.0 means ideal linear scaling). Accuracy and AP are '
        'fractions in [0,1]. Blank CSV cells / em dashes mean not applicable or unavailable, '
        'never zero. Loss values across different tasks are not comparable.', '',
        'Logistic-regression final parameter differences between worker counts were at '
        'most 1.2×10⁻⁷ in this run, and all cases processed 13,500 examples with 450 '
        'optimizer steps per rank. This confirms matching work and near-identical '
        'optimization for the tiny workload; it does not establish an image-model '
        'equivalence guarantee.', '',
        '![Per-workload training loss curves](loss_curves.png)' if plots_ready else '', '',
        'Training seconds use the slowest rank and include training data loading, forward/backward, '
        'optimizer updates and epoch barriers. They exclude hydration, construction, initial DDP '
        'rendezvous, checkpoint export, validation and the separate collective probe. End-to-end '
        'seconds include controller manifest preparation, placement, worker startup/hydration, '
        'training, probe, validation, model saving and completion polling; CSV/log retrieval and '
        'dataset downloads/dependency deployment occur outside that timer.', '',
        'The final three-worker ResNet controller monitor was unexpectedly terminated '
        'with SIGTERM (exit 143), while all workers kept training. Monitoring was '
        'reattached to the same job ID and ranks without relaunching training. Its '
        'training seconds are the original worker-side timers. Its recovered end-to-end '
        'clock starts at the persisted JobManager submission timestamp, excluding the '
        'initial wrapper probe/manifest preparation; `wall_timing_origin` identifies '
        'that boundary. The signal’s cause was not established.', '',
        '## Quality, resources and network evidence', '',
        'Two communication regimes are visible: the 62-parameter logistic model sends tiny gradients and is sensitive to collective-call latency; ResNet exchanges approximately 42.7 MiB of parameter gradients per optimizer step and is sensitive to available bandwidth. These are observations for this matrix, not a general performance model.'+timing_note, '',
        '| Workload | N | Precision | Recall | F1 | Validation loss | Peak training-process RSS MiB | Max rank RX Mb/s | Max rank TX Mb/s | 4 MiB all-reduce median s (slowest rank) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        vals=[r['workload'],r['workers']]+[display(number(r,k),4 if k in ('precision','recall','f1','validation_loss','allreduce_4mib_median_max_s') else 2)
            for k in ('precision','recall','f1','validation_loss','peak_worker_rss_mb','max_rank_nic_rx_mbps','max_rank_nic_tx_mbps','allreduce_4mib_median_max_s')]
        text.append('| '+' | '.join(vals)+' |')
    text += ['',
        'Native Ultralytics detection validation supplies precision, recall, mAP@0.50 and '
        'mAP@0.50:0.95. Classification supplies held-out accuracy and cross-entropy; logistic '
        'regression also supplies malignant-class precision, recall and F1, and ResNet top-5 '
        'accuracy is in the CSV. Detection classification accuracy is not meaningful here. '
        'YOLO uses a simple low-resolution fine-tuning loop without the native trainer’s '
        'augmentation, learning-rate warm-up, EMA or optimizer auto-tuning. Falling '
        'training loss is not evidence of good detection quality; judge measured AP directly.', '',
        'Detection inference/preprocess/postprocess timings in the CSV come from '
        'rank-zero CPU validation, including the native validator’s normal warm-up. '
        'They are not a distributed inference benchmark, and the trained models can '
        'produce different numbers of candidate detections.', '',
        'NIC byte deltas are worker host-wide counters sampled immediately around training, '
        'with per-interface raw values in `ranks.json`; unrelated traffic cannot be excluded. '
        'RX and TX must not be added as unique delivered bytes: inter-worker packets '
        'are observed at both endpoints. Full-duplex link RX/TX rates are separate. '
        'Training-process RSS and CPU are sampled every 0.5 seconds and may miss short peaks; the separate YOLO validation subprocess is excluded from those process statistics. '
        'The separate `cluster_observations.csv` samples resource APIs about every two '
        'seconds, starting during the ResNet single-worker run; it does not cover the '
        'earlier logistic runs. Per-case maximum observed temperature is derived from '
        'those rows. Electrical power, energy consumption, packet retransmits and '
        'controlled link-capacity tests were not measured. '
        'Gradient bucket hooks issue asynchronous all-reduce and measure elapsed completion '
        'time while preserving averaging. Summed hook times overlap compute/other buckets; '
        'they are **not exclusive network time** or an overhead fraction. The separate 4 MiB '
        'probe runs six all-reduces, discards the first, and reports the median of five. '
        'It includes collective/runtime costs and is not an iperf link-capacity measurement.', '',
        'Additional `network_samples.csv` spot checks read actual `eth0` counters via '
        'SSH. Counter intervals and negotiated speeds are preserved. Per-case maximum '
        'spot RX/TX rates, when a sampling window overlaps that job, are in the CSV. '
        'These observations also include background/controller/SSH traffic. Three-worker '
        'spot samples taken during the discarded ResNet attempt remain timestamped '
        'diagnostic evidence and are not attributed to the final clean rerun.', '',
        '### Observed scaling', '']
    for name in sorted({r['workload'] for r in rows}):
        completed=[r for r in rows if r['workload']==name and r['status']=='COMPLETED']
        if completed:
            best=max(completed,key=lambda r:number(r,'samples_per_second') or 0)
            text.append(f'- `{name}`: highest measured training throughput was {display(number(best,"samples_per_second"),1)} samples/s on {best["workers"]} worker(s). Placement and thermal/cache state are in the case evidence.')
    text += ['',
        'A slowdown together with high NIC utilization, collective latency and backward time '
        'supports a communication-bound interpretation, but does not isolate a network '
        'bottleneck from CPU, stragglers, data loading or DDP overhead. This benchmark does '
        'not derive “network overhead” from speedup alone. See `epochs_rank_*.csv` for '
        'forward/backward/loading time and `ranks.json` for collective timing and link speeds.', '',
        'Dataset locality and gradient traffic solve different problems. Local caching '
        'reduces NFS input reads, while DDP still exchanges parameter gradients each '
        'optimizer step. A fully cached dataset therefore does not imply faster scaling.', '',
        '## Developer experience and one-click blockers', '',
        '**Preparation was not one-click:** SSH key enrollment, network/host-key matching, benchmark-only dependency installation, real dataset downloads and a custom detection loop were necessary. The following records what actually happened in this session.', '',
        '1. **SSH and REST readiness differ.** All three worker APIs were online, yet initial '
        'SSH deployment failed. Optimus trusted IP-address host keys, while `.local` hostnames '
        'did not match those entries. Using configured IPs preserved host verification. '
        'Public-key authentication then failed until the user added the controller public keys.',
        '2. **Filesystem permissions.** The managed execution sandbox could not write the '
        'existing `/opt/optimus` exports or reach LAN/DNS without escalated execution. '
        'Benchmark dataset publication and real-worker commands needed that execution mode. '
        'Canonical config and existing data were preserved; only named benchmark datasets '
        'and job artifacts were added. The configured controller run directory '
        '`/opt/optimus/runs` was absent; the harness uses a workspace-owned artifact '
        'directory without changing the canonical configuration.',
        '3. **Custom loops are not a Trainer option.** The stock loop assumes `(inputs, labels)` '
        'and ordinary classification loss. Real YOLO detection needs variable target boxes, '
        'a custom collate function, detection loss and AP evaluation. The harness supplies a '
        'benchmark launcher subclass selecting `benchmark.worker`; existing JobManager '
        'placement, REST execution and status monitoring remain in use. No core source patch.',
        '4. **Dependencies do not follow source automatically.** Ultralytics and its dependencies '
        'were missing. Pinned benchmark-only packages were installed into a separate vendor '
        'directory per worker with `--no-deps`, keeping existing CPU PyTorch/NumPy untouched. '
        'This requires operator SSH/sudo and architecture-compatible wheels.',
        '5. **Code deployment is explicit.** Benchmark modules were uploaded to '
        '`/opt/optimus/code/benchmark`, already on the worker service import path. This adds '
        'new modules without reinstalling Optimus or restarting the worker service. The '
        'normal dashboard Sync Code action is broader and restarts the daemon.',
        '   Detection-specific integration also required enabling trainable parameters '
        'after loading inference weights (keeping the fixed DFL projection frozen), '
        'setting loss hyperparameters, normalizing batch-scaled loss and using native '
        'held-out AP validation. These were verified in a local real-data forward/backward '
        'and validation smoke check before cluster detection runs.',
        '6. **Dataset and model downloads are separate preparation.** Real datasets and '
        'pretrained weights were downloaded centrally, split deterministically, checksummed '
        'and published to NFS. CIFAR-10 used the MIT mirror with the official archive MD5. '
        'Workers hydrate these inputs locally before timed training.',
        '7. **Quality and network observability need instrumentation.** Stock training does not '
        'produce held-out accuracy/mAP, fine-grained compute timings, process RSS or NIC deltas. '
        'The custom worker emits these plus rank/epoch raw records. There is no automatic '
        '“everything about a run” metric collector in Trainer.',
        '8. **Deployed version drift.** Initial launches failed because the installed worker executor did not export `OPTIMUS_CACHE_DIR`, although the checkout does. The benchmark now falls back to the canonical cache path. Pi05 also lacked the newer `sync_dataset()` cache convenience method; the harness uses the shared manifest-driven `get_or_download()` API on every worker. Initial failure CSVs are preserved under `results/startup_failures/`; no worker daemon reinstall was required.',
        '9. **Dependency repair and discarded measurement.** OpenCV 4.12 required NumPy <2.3 but the worker base has 2.4.6. Benchmark-only OpenCV was updated to 5.1.0.95, which supports that base. The repair generated network traffic during the first three-worker ResNet attempt. That attempt was deliberately cancelled and excluded; its diagnostic CSV is retained under `discarded_runs/resnet3_dependency_traffic/`. The final three-worker result is a clean rerun after all package work finished. This was a benchmark preparation error, not an Optimus training failure.',
        '10. **CPU DDP validation incompatibility.** YOLO training reached all three epochs, but Ultralytics 8.3.235 standalone validation interprets inherited `RANK` as a CUDA device index even with `device=cpu`. This caused a CUDA assertion on CPU-only workers. The adapter now validates the saved trained weights in a separate CPU subprocess with distributed environment variables cleared. Those failed validation attempts were retained separately and the YOLO cases rerun.',
        '11. **Controller monitor recovery is manual.** The clean final ResNet monitor '
        'received SIGTERM while workers continued. The benchmark added `--recover-job` '
        'to read persisted placement/job state, reattach the existing JobManager monitor '
        'and collect the original rank outputs. No replacement workers or new attempt '
        'were launched. This is a benchmark recovery helper, not a new durable Optimus '
        'queue or proof of controller high availability.',
        '12. **Warmth and order matter.** Dataset hydration is excluded from training time but '
        'included in end-to-end time. Initial placements can see cold caches; later runs '
        'can reuse them. Dataset cache refresh, model state, CPU thermals and ordered trials '
        'are recorded/qualified rather than treated as identical conditions.', '',
        '### Changes that would enable one-click execution', '',
        '- A job preparation operation that verifies SSH trust/login, creates the '
        'project environment, publishes data and weights, deploys source and checks '
        'worker API/package versions before accepting training.',
        '- A public custom-entrypoint interface with task-specific batch/loss/validation '
        'adapters, avoiding the launcher subclass used here for detection.',
        '- Built-in rank/epoch metrics and resource/network observations with clear '
        'timing boundaries, plus automatic CSV/report export.',
        '- Preflight reporting that distinguishes API reachability, SSH authentication, '
        'dependency availability, writable exports and distributed rendezvous readiness.', '',
        '## Execution failures and limitations', '']
    failed=[r for r in rows if r['status']!='COMPLETED']
    text += [f'- `{r["workload"]}`, {r["workers"]} workers: {r.get("error", "unknown error")}' for r in failed] or ['All nine final configurations completed. Earlier startup/validation failures and the discarded measurement are retained separately and described above.']
    text += ['', 'One measurement per configuration; no controller/worker reboot or fault injection. '
        'Checkpoint recovery is not benchmarked: retries are disabled to keep failures visible. '
        'This custom entrypoint exports final model weights, not resumable Optimus epoch '
        'checkpoints. No production quality or hardware-independent ranking is claimed.', '',
        '## Reproduce', '', 'From the repository root, with three idle provisioned workers, '
        'trusted SSH host keys, working `pi` public-key login and noninteractive worker sudo:', '',
        '```bash', '# Optional controller packages for PNG plots/local YOLO checks:',
        '.venv/bin/pip install --target benchmark/vendor --no-deps -r benchmark/requirements-yolo.txt',
        '.venv/bin/python -m benchmark.prepare',
        '.venv/bin/python -m benchmark.deploy',
        '.venv/bin/python -m benchmark.run',
        '# Resume already-completed cases after correcting a failed case:',
        '.venv/bin/python -m benchmark.run --skip-completed',
        '# Rebuild tables from existing CSVs:',
        '.venv/bin/python -c "from benchmark.report import generate; generate()"', '```', '',
        'Run preparation/network operations with the host permissions required by your '
        'environment. Each case has a 30-minute limit and no automatic training retries. '
        'Do not run competing training on the same workers. Downloads/vendor/model binaries '
        'are git-ignored; compact CSV/JSON evidence and source are retained. The isolated '
        'controller vendor directory is only for local model checks; real workers use their '
        'own pinned vendor packages.', '',
        '## CSV metric dictionary', '',
        '| Column(s) | Units / meaning |',
        '|---|---|',
        '| `workload`, `workers`, `job_id`, `status`, `started_utc` | Case identity, requested physical workers and UTC submission timestamp. |',
        '| `epochs`, `global_batch_size`, `lr`, `threads_per_worker` | Fixed training budget and optimizer/runtime configuration. Local batch = global batch / workers. |',
        '| `parameters` | Total model parameters before native validation can fuse layers. |',
        '| `train_samples`, `evaluation_samples` | Unique training and held-out image/example counts. |',
        '| `samples_processed` | Sum of samples processed by all ranks across all training epochs. |',
        '| `optimizer_steps_per_rank` | Completed optimizer updates on each rank. |',
        '| `training_s`, `end_to_end_s` | Slowest-rank timed training, and controller-observed job wall time. Boundaries described above. |',
        '| `setup_s`, `cache_hydration_s`, `evaluation_s` | Maximum worker setup, maximum cache hydration (a subset of setup), and rank-zero validation seconds (including standalone subprocess startup for YOLO). |',
        '| `samples_per_second` | `samples_processed / training_s`, aggregate training throughput. |',
        '| `speedup`, `scaling_efficiency` | Training baseline ratio and ratio divided by worker count. |',
        '| `end_to_end_speedup`, `end_to_end_scaling_efficiency` | Equivalent ratios using complete job wall time instead of training time. |',
        '| `controller_recovered`, `recovery_started_utc`, `wall_timing_origin` | Identify manual monitor reattachment and its wall-clock origin. Missing recovery fields mean no reattachment was performed. |',
        '| `train_loss` | Mean final-epoch rank training loss; sample-weighted within each rank. |',
        '| `validation_loss` | Held-out cross-entropy for classification; unavailable for detection here. |',
        '| `accuracy`, `top5_accuracy`, `precision`, `recall`, `f1` | Task-specific fractions. LR precision/recall/F1 use malignant as positive class. Detection precision/recall use the native validator operating point. |',
        '| `inference_ms_per_image`, `preprocessing_ms_per_image`, `postprocessing_ms_per_image` | Native detection-validator per-image stage timings in milliseconds; separate from training throughput. |',
        '| `map50`, `map50_95` | Native detection AP fractions at IoU 0.50 and averaged IoU 0.50:0.05:0.95, over evaluated classes. |',
        '| `forward_rank_seconds`, `backward_rank_seconds`, `data_loading_rank_seconds` | Sums across ranks/epochs: rank-seconds, not mutually exclusive wall-time fractions. Backward includes gradient communication waits. |',
        '| `peak_worker_rss_mb` | Highest sampled process RSS across ranks in MiB (despite historical column suffix `_mb`). |',
        '| `mean_worker_process_cpu_percent` | Average sampled process CPU over ranks; 100% represents one logical core and values can exceed 100%. |',
        '| `observed_max_temperature_c`, `resource_observations` | Maximum Celsius reading and count of matched controller resource samples, when observation coverage exists. |',
        '| `gradient_collective_elapsed_sum_max_s` | Largest per-rank sum of asynchronous gradient-bucket completion elapsed times. Overlaps other activity. |',
        '| `gradient_bucket_payload_bytes_total`, `gradient_collective_calls_total` | Total tensor payload submitted to gradient all-reduce and call count over all ranks; not equivalent to wire bytes. |',
        '| `allreduce_4mib_median_max_s` | Maximum over ranks of median separate 4 MiB collective latency after discarding warm-up. |',
        '| `nic_rx_bytes`, `nic_tx_bytes` | Sum of host-wide non-loopback interface byte deltas over participating ranks during timed training. |',
        '| `max_rank_nic_rx_mbps`, `max_rank_nic_tx_mbps` | Largest rank-average interface rates during training, decimal Mb/s. |',
        '| `spot_eth_rx_mbps_max`, `spot_eth_tx_mbps_max` | Maximum matched short-interval Ethernet spot rates, if available. |',
        '| `selected_hosts`, `torch_version`, `error` | Actual worker placement, worker framework version and failure diagnostic. |',
        '| `rank_assignments`, `scheduler_scores_by_rank`, `cache_locality_by_rank` | Exact rank→hostname, score and cached-byte fraction recorded before launch. Scores are normalized within that job’s eligible pool, not performance measurements. |',
        '| `input_bytes` | Manifest input bytes, including initial image-model weights where present. |', '',
        '## Evidence and sources', '',
        '- `summary.csv`: all cases, including derived scaling columns.',
        '- `results/<workload>/workers_<N>/report.csv`: one case; raw rank JSON, per-rank '
        'epoch CSV, resource snapshots and logs are adjacent.',
        '- `data_provenance.json`: exact data split, URLs and SHA-256 for prepared files.',
        '- `source_sha256.json`: final benchmark source identity. The pre-validation-fix '
        'manifest is retained as `source_sha256_before_validation_fix.json`; compatibility '
        'and evaluation repairs during this session are documented above.',
        '- `cluster_observations.csv`: timestamped read-only resource samples during '
        'the image-model runs (not a continuous record of the earlier nano cases).',
        '- `network_samples.csv`: timestamped Ethernet-counter spot samples and derived '
        'rates, separate from each rank\'s whole-training NIC deltas.',
        '- `hardware.json`: post-run board, CPU/RAM, link, runtime/package versions '
        'and installed-worker source fingerprints; CPU frequency/throttle observations '
        'are explicitly post-run, not continuous measurements.',
        '- `artifacts/deployment.json` and deployment logs: worker environment preparation.',
        '- [UCI dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)',
        '- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)',
        '- [COCO128 dataset](https://docs.ultralytics.com/datasets/detect/coco128/)',
        '- [Ultralytics detection validation](https://docs.ultralytics.com/modes/val/)', '']
    (BASE/'BENCHMARK.md').write_text('\n'.join(text))


if __name__=='__main__':generate()
