"""Merge controller run artifacts with live rank observations for the MVP console."""
import asyncio
import json
import re
import socket
from pathlib import Path
from optimus.protocol.messages import JobState
from optimus.worker.diagnostics import safe_component, storage_inventory


def read_json(path):
    try:
        data = json.loads(Path(path).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def saved_jobs(cluster):
    results = {}
    root = Path(cluster.config.scheduler.output_directory)
    if not root.is_dir():
        return results
    for directory in root.iterdir():
        if not directory.is_dir() or not safe_component(directory.name):
            continue
        record = read_json(directory / 'job.json')
        metrics = read_json(directory / 'training_metrics.json')
        placement = read_json(directory / 'selected_nodes.json')
        if not record and not metrics and not placement:
            continue
        record.setdefault('job_id', directory.name)
        record['status'] = JobState.Name(record['status']) if isinstance(record.get('status'), int) else record.get('status', 'JOB_COMPLETED' if metrics else 'UNCONFIRMED')
        record.setdefault('epoch', metrics.get('final_epoch', 0))
        record.setdefault('global_step', metrics.get('final_step', 0))
        record.setdefault('loss', metrics.get('final_loss'))
        record.setdefault('restart_count', metrics.get('restarts', 0))
        record['selected_nodes'] = record.get('selected_nodes') or placement.get('selected_nodes', [])
        record['config'] = read_json(directory / 'config.json')
        record['metrics'] = metrics
        record['source'] = 'saved run'
        record['ranks'] = []
        record['stale'] = record['status'] in ('JOB_RUNNING', 'JOB_PENDING')
        # A placement preview is not a training job.
        if not record.get('start_time') and not metrics and directory.name.startswith('sched_'):
            continue
        results[directory.name] = record
    return results


async def collect_jobs(cluster):
    jobs = await asyncio.to_thread(saved_jobs, cluster)
    for record in cluster.job_manager.list_jobs():
        from dataclasses import asdict
        data = asdict(record)
        data['status'] = JobState.Name(record.status)
        data.update(source='controller process', ranks=[], stale=False)
        existing = jobs.setdefault(record.job_id, {})
        existing.update(data)
    errors = []
    async def query(worker):
        try:
            client = cluster.client_manager.get_client(worker.hostname, worker.port)
            _, response = await asyncio.to_thread(client.request, 'GET', '/v1/jobs', timeout=2.5)
            return worker, response.get('jobs', []), None
        except Exception as exc:
            return worker, [], str(exc)
    observations = await asyncio.gather(*(query(w) for w in cluster.config.workers if w.enabled))
    for worker, records, error in observations:
        if error:
            errors.append({'hostname': worker.hostname, 'error': error})
        for rank in records:
            job_id = rank['job_id']
            record = jobs.setdefault(job_id, dict(job_id=job_id, source='worker', selected_nodes=[], ranks=[], config={}, metrics={}))
            rank['hostname'] = worker.hostname
            rank['port'] = worker.port
            rank['status'] = JobState.Name(rank['status'])
            record['ranks'].append(rank)
            record['dataset_id'] = rank.get('dataset_id', '')
            record['dataset_version'] = rank.get('dataset_version', '')
            record['world_size'] = rank.get('world_size', 1)
    for job_id, record in jobs.items():
        ranks = record.get('ranks', [])
        if ranks:
            states = {r['status'] for r in ranks}
            expected = record.get('world_size', len(ranks))
            record['status'] = ('JOB_FAILED' if 'JOB_FAILED' in states else
                                'JOB_STOPPED' if 'JOB_STOPPED' in states else
                                'JOB_RUNNING' if 'JOB_RUNNING' in states else
                                'JOB_COMPLETED' if states == {'JOB_COMPLETED'} and len(ranks) == expected else 'UNCONFIRMED')
            leader = next((r for r in ranks if r['rank'] == 0), ranks[0])
            for key in ('epoch', 'global_step', 'loss', 'start_time'):
                record[key] = leader.get(key, record.get(key))
            record['throughput'] = sum(r.get('throughput_samples_per_sec', 0) for r in ranks)
            record['stale'] = len(ranks) < expected
        record['restarts'] = record.get('restart_count', 0)
        record['stoppable'] = bool(Path(cluster.config.scheduler.output_directory, job_id, 'job.json').is_file() and record['status'] == 'JOB_RUNNING' and not record.get('stale'))
    return {'jobs': sorted(jobs.values(), key=lambda j: j.get('start_time') or 0, reverse=True), 'errors': errors}


def _current_controller_ips(cluster):
    """Returns live IPv4 addresses for this controller / configured NFS server."""
    ips = set()
    try:
        from optimus.discover import detect_network
        net = detect_network(cluster.config.discovery.interface or "")
        if net.get("address"):
            ips.add(net["address"])
    except Exception:
        pass
    for host in (cluster.config.dataset.nfs_server, cluster.config.controller.hostname):
        if not host:
            continue
        try:
            for info in socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM):
                addr = info[4][0]
                if not addr.startswith("127."):
                    ips.add(addr)
        except OSError:
            pass
    return ips


def _annotate_stale_mounts(node_data, nfs_server, current_ips):
    """Flags worker NFS mounts whose kernel ``addr=`` no longer matches the server's live IP."""
    stale = []
    if not current_ips or node_data.get("role") != "Worker":
        node_data["stale_mounts"] = stale
        return
    expected = sorted(current_ips)[0]
    for mount in node_data.get("mounts") or []:
        if mount.get("filesystem") not in ("nfs", "nfs4"):
            continue
        source_host = (mount.get("source") or "").split(":", 1)[0]
        if nfs_server and source_host and source_host != nfs_server:
            continue
        match = re.search(r"(?:^|,)addr=([^,\s]+)", mount.get("options") or "")
        if match and match.group(1) not in current_ips:
            mounted_ip = match.group(1)
            mount["stale_addr"] = True
            mount["mounted_addr"] = mounted_ip
            mount["expected_addr"] = expected
            stale.append(mount["target"])
            msg = (
                f"Stale NFS mount at {mount['target']}: pinned to {mounted_ip}, "
                f"but {nfs_server or 'controller'} now resolves to {expected}. Remount required."
            )
            if msg not in node_data.setdefault("errors", []):
                node_data["errors"].append(msg)
    node_data["stale_mounts"] = stale


async def collect_storage(cluster):
    from optimus.dashboard.nfs import exports, command
    local = await asyncio.to_thread(storage_inventory)
    local.update(hostname=cluster.config.controller.hostname, role='Controller', error=None)
    async def fallback(data, host):
        expected_server = (
            data['role'] != 'Worker'
            or host == cluster.config.dataset.nfs_server
        )
        # A successful empty worker inventory is valid: NFS clients need not
        # run an export server. Still fall back for unavailable/broken APIs.
        if (
            'exports' not in data
            or (expected_server and not data.get('exports'))
            or data.get('error')
            or any('export' in e.lower() for e in data.get('errors', []))
        ):
            report = await asyncio.to_thread(exports, host)
            data['exports'] = report['exports'] or data.get('exports', [])
            data['exports_source'] = report['exports_source']
            if report['fallback_error']:
                data.setdefault('errors', []).append(report['fallback_error'])
        else:
            data['exports_source'] = 'worker API'
        return data
    async def query(worker):
        try:
            client = cluster.client_manager.get_client(worker.hostname, worker.port)
            _, data = await asyncio.to_thread(client.request, 'GET', '/v1/storage', timeout=2.5)
            data = dict(data, hostname=worker.hostname, role='Worker', error=None)
        except Exception as exc:
            data = dict(hostname=worker.hostname, role='Worker', mounts=[], exports=[], errors=[], error=str(exc))
        return await fallback(data, worker.hostname)
    local, workers = await asyncio.gather(fallback(local, 'localhost'), asyncio.gather(*(query(w) for w in cluster.config.workers if w.enabled)))
    current_ips = await asyncio.to_thread(_current_controller_ips, cluster)
    for w_data in workers:
        _annotate_stale_mounts(w_data, cluster.config.dataset.nfs_server, current_ips)
    # nfsstat reports this machine's statistics, never remote export listings.
    stats, stats_error = await asyncio.to_thread(command, ['nfsstat', '--mounts'])
    local['nfs_statistics'] = stats[-65536:]
    if stats_error:
        local['errors'].append(stats_error)
    results = [local, *workers]
    server = cluster.config.dataset.nfs_server
    if server and server not in {n['hostname'] for n in results}:
        results.append(await fallback(dict(hostname=server, role='Storage server', mounts=[], exports=[], errors=[], error=None), server))
    return results
