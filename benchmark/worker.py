"""Worker entrypoint launched through Optimus REST, rank assignment and executor."""
import argparse
import csv
import importlib
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

# Dependencies are deployed separately; do not replace the daemon's torch/numpy.
sys.path.insert(0, str(Path(__file__).resolve().parent / 'vendor'))
import psutil
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from optimus.training.ddp import init_distributed
from optimus.training.worker_entry import update_status_file


def nic_snapshot():
    return {k: dict(rx=v.bytes_recv, tx=v.bytes_sent) for k,v in psutil.net_io_counters(pernic=True).items() if k != 'lo'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-args', required=True)
    args = json.loads(parser.parse_args().training_args)
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(args['threads'])
    torch.set_num_interop_threads(1)
    torch.manual_seed(2026)
    started = time.perf_counter()
    root = Path(os.environ['OPTIMUS_DATASET_ROOT']) / os.environ['OPTIMUS_DATASET_ID'] / 'v1'
    output = Path(os.environ['OPTIMUS_CHECKPOINT_DIR']) / os.environ['OPTIMUS_JOB_ID']
    output.mkdir(parents=True, exist_ok=True)
    # Match normal Optimus behavior: hydrate inputs into its local verified cache.
    from optimus.cache.manager import CacheManager
    cache_started = time.perf_counter()
    manager = CacheManager(cache_dir=os.environ.get('OPTIMUS_CACHE_DIR', '/opt/optimus/cache'))
    manifest = json.loads((root/'manifest.json').read_text())
    for entry in manifest['files']:
        manager.get_or_download(os.environ['OPTIMUS_DATASET_ID'], 'v1',
            entry['path'], str(root), expected_sha256=entry['sha256'], expected_size=entry['size'])
    root = Path(manager.get_cached_path(os.environ['OPTIMUS_DATASET_ID'], 'v1', ''))
    cache_s = time.perf_counter()-cache_started
    module = importlib.import_module('benchmark.models.' + args['workload'])
    model, dataset, evaluation = module.build(root)
    model.train()
    parameters = sum(p.numel() for p in model.parameters())
    init_distributed(timeout_seconds=180)
    ddp = DistributedDataParallel(model, find_unused_parameters=args['workload']=='heavy_yolo11n')
    comm = dict(seconds=0., calls=0, payload_bytes=0)
    def hook(state, bucket):
        if world == 1:
            future = torch.futures.Future(); future.set_result(bucket.buffer()); return future
        begin = time.perf_counter()
        work = dist.all_reduce(bucket.buffer(), async_op=True)
        def finish(future):
            tensor = future.value()[0]
            tensor.div_(world)
            state['seconds'] += time.perf_counter()-begin
            state['calls'] += 1
            state['payload_bytes'] += tensor.numel()*tensor.element_size()
            return tensor
        return work.get_future().then(finish)
    ddp.register_comm_hook(comm, hook)
    batch = args['global_batch_size']//world
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=2026, drop_last=False)
    loader = DataLoader(dataset, batch_size=batch, sampler=sampler,
                        num_workers=0, collate_fn=getattr(module,'collate',None))
    optimizer = torch.optim.SGD(ddp.parameters(), lr=args['lr'], momentum=.9)
    stop = threading.Event()
    observations = []
    def monitor():
        process = psutil.Process()
        process.cpu_percent(None)
        while not stop.wait(.5):
            observations.append(dict(rss=process.memory_info().rss,
                cpu=process.cpu_percent(None), available_ram=psutil.virtual_memory().available))
    monitor_thread = threading.Thread(target=monitor, daemon=True); monitor_thread.start()
    dist.barrier()
    setup_s = time.perf_counter()-started
    network_before = nic_snapshot()
    train_begin = time.perf_counter()
    epochs = []
    step = 0
    for epoch in range(args['epochs']):
        sampler.set_epoch(epoch)
        ddp.train()
        begin = time.perf_counter()
        total_loss, samples, backward, compute, load = 0., 0, 0., 0., 0.
        last = begin
        for batch_data in loader:
            load += time.perf_counter()-last
            count = len(batch_data['img']) if isinstance(batch_data,dict) else len(batch_data[0])
            optimizer.zero_grad(set_to_none=True)
            t = time.perf_counter(); loss = module.loss(ddp,batch_data); compute += time.perf_counter()-t
            if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
            t = time.perf_counter(); loss.backward(); backward += time.perf_counter()-t
            optimizer.step()
            total_loss += loss.item()*count; samples += count; step += 1
            last = time.perf_counter()
        dist.barrier()
        elapsed = time.perf_counter()-begin
        row = dict(epoch=epoch+1, rank=rank, seconds=elapsed, samples=samples,
                   loss=total_loss/samples, forward_s=compute, backward_s=backward, data_loading_s=load)
        epochs.append(row)
        update_status_file(os.environ.get('OPTIMUS_LOGS_DIR', '/opt/optimus/logs'),os.environ['OPTIMUS_JOB_ID'],epoch+1,step,row['loss'],samples/elapsed)
        print(json.dumps(row),flush=True)
    training_s = time.perf_counter()-train_begin
    network_after = nic_snapshot()
    stop.set(); monitor_thread.join()
    # Separate collective probe; never counted as training speed/network traffic.
    probe = []
    tensor = torch.ones(1024*1024)
    if world > 1:
        for _ in range(6):
            dist.barrier(); t=time.perf_counter(); dist.all_reduce(tensor); probe.append(time.perf_counter()-t)
    dist.barrier()
    # Native detection validation can fuse layers; preserve the trainable architecture.
    if rank == 0:
        torch.save(model.state_dict(), output/'model.pt')
    eval_begin=time.perf_counter()
    metrics = module.evaluate(model.eval(),evaluation,root,output) if rank == 0 else {}
    evaluation_s=time.perf_counter()-eval_begin if rank == 0 else None
    result = dict(rank=rank, world_size=world, hostname=os.uname().nodename,
        workload=args['workload'], parameters=parameters, train_samples=len(dataset),
        samples_processed=sum(e['samples'] for e in epochs), optimizer_steps=step,
        setup_s=setup_s, cache_hydration_s=cache_s, training_s=training_s,
        evaluation_s=evaluation_s, train_loss=epochs[-1]['loss'],
        gradient_collective_elapsed_sum_s=comm['seconds'], gradient_collective_calls=comm['calls'],
        gradient_bucket_payload_bytes=comm['payload_bytes'],
        allreduce_4mib_median_s=statistics.median(probe[1:]) if probe else None,
        peak_rss_bytes=max((r['rss'] for r in observations),default=psutil.Process().memory_info().rss),
        mean_process_cpu_percent=statistics.mean(r['cpu'] for r in observations) if observations else None,
        nic_bytes={nic:dict(rx=network_after[nic]['rx']-v['rx'],tx=network_after[nic]['tx']-v['tx'])
                   for nic,v in network_before.items() if nic in network_after},
        nic_link_mbps={k:v.speed for k,v in psutil.net_if_stats().items() if k != 'lo'},
        versions=dict(torch=torch.__version__, python=sys.version.split()[0]),
        metrics=metrics, epochs=epochs)
    (output/f'rank-{rank}.json').write_text(json.dumps(result,indent=2))
    dist.barrier();dist.destroy_process_group()


if __name__ == '__main__':
    main()
