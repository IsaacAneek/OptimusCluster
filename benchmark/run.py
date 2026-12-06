"""Run the nine real-cluster configurations and collect auditable CSV/JSON evidence."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil
import threading
import time

from optimus import Optimus, Dataset
from optimus.cluster import OptimusConfig
from optimus.controller.launcher import DDPLauncher
from optimus.controller.job_manager import JobRecord
from optimus.controller.checkpoint import CheckpointManager
from optimus.protocol.messages import JobState

BASE=Path(__file__).resolve().parent
WORKLOADS={
    'nano_lr':dict(epochs=30,global_batch_size=30,lr=.03),
    'medium_resnet18':dict(epochs=3,global_batch_size=12,lr=.001),
    'heavy_yolo11n':dict(epochs=3,global_batch_size=12,lr=.001),
}


class BenchmarkLauncher(DDPLauncher):
    def launch(self, *args, **kwargs):
        kwargs['training_entrypoint']='benchmark.worker'
        return super().launch(*args,**kwargs)


def write_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def run_one(name, count, args):
    destination=BASE/'results'/name/f'workers_{count}'
    destination.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    job_id=getattr(args,'recover_job',None) or f'bench-{name}-n{count}-{stamp}'
    row=dict(workload=name,workers=count,job_id=job_id,status='FAILED',
             started_utc=datetime.now(timezone.utc).isoformat(),**WORKLOADS[name],threads_per_worker=4,
             accuracy=None,top5_accuracy=None,precision=None,recall=None,f1=None,map50=None,map50_95=None,
             training_s=None,end_to_end_s=None,train_loss=None,validation_loss=None,
             samples_per_second=None,speedup=None,scaling_efficiency=None,error='')
    row['wall_timing_origin']='wrapper_start'
    config=OptimusConfig.load(str(BASE.parent/'config.yaml'))
    config.scheduler.output_directory=str(BASE/'artifacts'/'runs')
    cluster=Optimus(config=config)
    cluster.job_manager.launcher=BenchmarkLauncher(cluster.client_manager)
    handler=logging.FileHandler(destination/'controller.log')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logging.getLogger().addHandler(handler)
    start=time.perf_counter()
    timer=None
    try:
        cluster.probe_manager.probe_all_resources()
        before=[asdict(s) for s in cluster.probe_manager.get_all_states()]
        snapshot_name='resources_recovery.json' if getattr(args,'recover_job',None) else 'resources_before.json'
        (destination/snapshot_name).write_text(json.dumps(before,indent=2))
        dataset_id='benchmark_'+name
        original=None
        if getattr(args,'recover_job',None):
            original=json.loads((BASE/'artifacts/runs'/job_id/'job.json').read_text())
            if (not job_id.startswith('bench-') or original['dataset_id']!=dataset_id
                    or original['world_size']!=count or original['status']!=JobState.JOB_RUNNING):
                raise ValueError('Recovery requires the matching existing running benchmark job')
            row['started_utc']=datetime.fromtimestamp(original['start_time'],timezone.utc).isoformat()
            row['controller_recovered']=True
            row['wall_timing_origin']='persisted_job_manager_start'
            row['recovery_started_utc']=datetime.now(timezone.utc).isoformat()
            start=time.perf_counter()-(time.time()-original['start_time'])
        else:
            dataset=Dataset(source=str(Path(config.dataset.controller_storage)/dataset_id/'v1'),dataset_id=dataset_id,version='v1')
            manifest=cluster.dataset_manager.prepare_dataset(dataset)
        def cancel():
            run_dir=BASE/'artifacts'/'runs'/job_id
            run_dir.mkdir(parents=True,exist_ok=True)
            (run_dir/'cancel.json').write_text('{"reason":"benchmark time limit"}')
        timer=threading.Timer(args.timeout,cancel);timer.daemon=True;timer.start()
        if original:
            record=JobRecord(**original)
            cluster.job_manager._active_jobs[job_id]=record
            selection=DDPLauncher.load_selected_nodes_file(str(BASE/'artifacts/runs'/job_id/'selected_nodes.json'))
            checkpoint=CheckpointManager(base_dir=config.training.checkpoint_directory,job_id=job_id)
            finished=cluster.job_manager._monitor_job_execution(record,selection,checkpoint,poll_interval=1.)
            if not finished:raise RuntimeError('Existing worker attempt did not complete during recovery')
            cluster.job_manager._finalize_completed_job(record,checkpoint,dict(workload=name,threads=4,**WORKLOADS[name]))
        else:
            record=cluster.job_manager.run_training_job(job_id,manifest,world_size=count,
                training_args=dict(workload=name,threads=4,**WORKLOADS[name]),max_restarts=0,poll_interval=1.)
        row['end_to_end_s']=time.perf_counter()-start
        if record.status != JobState.JOB_COMPLETED: raise RuntimeError(record.error_message or JobState.Name(record.status))
        shared=Path(config.training.checkpoint_directory)/job_id
        ranks=[json.loads((shared/f'rank-{rank}.json').read_text()) for rank in range(count)]
        (destination/'ranks.json').write_text(json.dumps(ranks,indent=2))
        for rank in ranks:
            write_csv(destination/f'epochs_rank_{rank["rank"]}.csv',rank['epochs'])
        row.update(ranks[0]['metrics'])
        row.update(status='COMPLETED',training_s=max(r['training_s'] for r in ranks),
            train_loss=sum(r['train_loss'] for r in ranks)/count,
            samples_processed=sum(r['samples_processed'] for r in ranks),
            train_samples=ranks[0]['train_samples'],parameters=ranks[0]['parameters'],
            optimizer_steps_per_rank=ranks[0]['optimizer_steps'],
            setup_s=max(r['setup_s'] for r in ranks),evaluation_s=ranks[0]['evaluation_s'],
            cache_hydration_s=max(r['cache_hydration_s'] for r in ranks),
            peak_worker_rss_mb=max(r['peak_rss_bytes'] for r in ranks)/1024**2,
            gradient_collective_elapsed_sum_max_s=max(r['gradient_collective_elapsed_sum_s'] for r in ranks),
            allreduce_4mib_median_max_s=max((r['allreduce_4mib_median_s'] or 0) for r in ranks) if count>1 else None,
            nic_rx_bytes=sum(v['rx'] for r in ranks for v in r['nic_bytes'].values()),
            nic_tx_bytes=sum(v['tx'] for r in ranks for v in r['nic_bytes'].values()),
            selected_hosts=';'.join(r['hostname'] for r in ranks),
            torch_version=ranks[0]['versions']['torch'])
        row['max_rank_nic_rx_mbps']=max(sum(v['rx'] for v in r['nic_bytes'].values())*8/r['training_s']/1e6 for r in ranks)
        row['max_rank_nic_tx_mbps']=max(sum(v['tx'] for v in r['nic_bytes'].values())*8/r['training_s']/1e6 for r in ranks)
        row['mean_worker_process_cpu_percent']=sum(r['mean_process_cpu_percent'] or 0 for r in ranks)/count
        row['samples_per_second']=row['samples_processed']/row['training_s']
        # Copy artifacts to benchmark-only output for independent inspection.
        if (shared/'model.pt').is_file(): shutil.copy2(shared/'model.pt',destination/'model.pt')
        for node in record.selected_nodes or []:
            client=cluster.client_manager.get_client(node['hostname'],node['port'])
            try:
                _,logs=client.request('GET',f'/v1/jobs/{job_id}/logs',query={'rank':node['rank']})
                (destination/f'worker_rank_{node["rank"]}.json').write_text(json.dumps(logs,indent=2))
            except Exception as exc: logging.warning('Log collection: %s',exc)
    except Exception as exc:
        row['error']=str(exc);row['end_to_end_s']=time.perf_counter()-start
        logging.exception('Benchmark case failed')
    finally:
        if timer:timer.cancel()
        cluster.close();logging.getLogger().removeHandler(handler);handler.close()
        write_csv(destination/'report.csv',[row])
    print(json.dumps(row),flush=True)
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',default=list(WORKLOADS),choices=list(WORKLOADS))
    p.add_argument('--workers',nargs='+',type=int,default=[1,2,3]);p.add_argument('--timeout',type=int,default=1800)
    p.add_argument('--skip-completed',action='store_true')
    p.add_argument('--recover-job',help='Monitor and collect one existing running benchmark without relaunching it')
    args=p.parse_args()
    if args.recover_job and (len(args.models)!=1 or len(args.workers)!=1):
        p.error('--recover-job requires exactly one --models and one --workers value')
    logging.basicConfig(level=logging.INFO)
    sources={str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in [*BASE.glob('*.py'),*(BASE/'models').glob('*.py')]}
    (BASE/'source_sha256.json').write_text(json.dumps(sources,indent=2))
    for name in args.models:
        for count in args.workers:
            existing=BASE/'results'/name/f'workers_{count}'/'report.csv'
            if args.skip_completed and existing.exists():
                with existing.open() as f:
                    if next(csv.DictReader(f))['status']=='COMPLETED':continue
            run_one(name,count,args)
    from benchmark.report import generate
    generate()


if __name__=='__main__':main()
