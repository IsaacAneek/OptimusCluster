"""
Optimus Controller Web Dashboard.
FastAPI web application providing cluster observability, LAN topology discovery,
and unified scheduling.
Hosted on the controller node only.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import datetime
import json
import logging
import os
import shutil
import socket
import threading
from urllib.parse import urlencode
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from optimus.worker.diagnostics import safe_component
from optimus.dashboard.observability import collect_jobs, collect_storage
from pydantic import BaseModel, SecretStr

from optimus.protocol.messages import (
    WorkerState,
    JobState,
)
from optimus.discover import DiscoveryError, discover_and_write
from optimus.configuration import ConfigStore, config_path as canonical_path
from dataclasses import asdict

logger = logging.getLogger("optimus.dashboard")

dist_dir = Path(__file__).parent / "dist"

# Shared Optimus cluster instance
cluster_instance: Optional[Optimus] = None
cluster_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Serve the shell immediately. No discovery, config writes or network probes
    # run until requested; loading the ML controller is deferred to API use.
    from optimus.monitoring import install_capture
    install_capture()
    yield
    if cluster_instance is not None:
        cluster_instance.close()


app = FastAPI(title="Optimus Cluster Dashboard", lifespan=lifespan)

# Vite bundles all dependencies and fonts for offline LAN operation.
app.mount("/static", StaticFiles(directory=str(dist_dir), check_dir=False), name="static")


class ScheduleRequest(BaseModel):
    dataset_id: str
    dataset_version: str = "v1"
    workers: int = 2
    job_id: Optional[str] = None


class WorkerOpsRequest(BaseModel):
    hostnames: Optional[List[str]] = None
    user: str = "pi"
    code_only: bool = False


def get_cluster() -> Optimus:
    global cluster_instance
    with cluster_lock:
        if cluster_instance is None:
            from optimus.sdk import Optimus
            config_path = str(canonical_path())
            cluster_instance = Optimus(config=config_path, allow_empty=True)
    return cluster_instance


from optimus.provisioning.manager import ProvisioningManager
from optimus.dashboard.onboarding import create_router

provisioning_manager = ProvisioningManager(get_cluster)
app.include_router(create_router(provisioning_manager))


@app.get("/api/monitoring")
def monitoring_nodes():
    cluster = get_cluster()
    states = {(s.hostname, s.port): s for s in cluster.probe_manager.get_all_states()}
    nodes = [dict(hostname=cluster.config.controller.hostname, role="Controller", status="ONLINE", last_error=None)]
    for worker in cluster.config.workers:
        if worker.enabled:
            state = states.get((worker.hostname, worker.port))
            nodes.append(dict(hostname=worker.hostname, role="Worker",
                              status=WorkerState.Name(state.state) if state else "UNKNOWN",
                              last_error=state.last_error if state else None))
    return {"nodes": nodes}


@app.get("/api/monitoring/logs")
async def monitoring_logs(hostname: str, source: str = "daemon"):
    from optimus.monitoring import node_logs
    cluster = get_cluster()
    try:
        if hostname == cluster.config.controller.hostname:
            # Controller files are under its own logs directory, not worker deployment paths.
            return await asyncio.to_thread(node_logs, cluster.config.logging.directory, source)
        worker = next((w for w in cluster.config.workers if w.enabled and w.hostname == hostname), None)
        if worker is None:
            raise HTTPException(404, "Unknown configured node.")
        client = cluster.client_manager.get_client(worker.hostname, worker.port)
        _, result = await asyncio.to_thread(client.request, "GET", "/v1/logs?" + urlencode({"source": source}), timeout=3)
        return result
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(503, f"{hostname}: {type(exc).__name__}: {exc}. If the API is offline, use the node's installation console or journalctl -u optimusd on that node. Older daemons must be updated to provide /v1/logs.")


@app.get("/api/config")
def config_status():
    cluster = get_cluster()
    return {
        "config_path": str(canonical_path(cluster.config_path)),
        "network": asdict(cluster.config.network),
        "controller_hostname": cluster.config.controller.hostname,
        "worker_api_port": cluster.config.controller.tcp_port,
        "nfs_server": cluster.config.dataset.nfs_server,
        "worker_dataset_mount": cluster.config.dataset.worker_nfs_mount,
        "worker_checkpoint_mount": cluster.config.worker_checkpoint_root,
        "warnings": (provisioning_manager.generation_report or {}).get("warnings", []),
        "generated_this_session": provisioning_manager.generation_report is not None,
    }


@app.post("/api/config/generate")
async def generate_config(request: Request):
    from optimus.dashboard.onboarding import same_origin
    from optimus.provisioning.manager import OnboardingError
    same_origin(request)
    try:
        return await asyncio.to_thread(provisioning_manager.generate_config)
    except OnboardingError as exc:
        raise HTTPException(409, str(exc))
    except (OSError, ValueError) as exc:
        raise HTTPException(503, f"{type(exc).__name__}: {exc}")


from fastapi import APIRouter
from optimus.dashboard.onboarding import PrivateValidationRoute

# Bodies here carry a sudo password or the cluster secret: never echo them in 422s.
setup_router = APIRouter(route_class=PrivateValidationRoute)


class PrepareControllerRequest(BaseModel):
    sudo_password: Optional[SecretStr] = None


class JoinClusterRequest(BaseModel):
    token: str
    force: bool = False


@app.get("/api/controller/status")
async def controller_setup_status():
    from optimus.controller_setup import controller_status

    return await asyncio.to_thread(controller_status, get_cluster().config)


@setup_router.post("/api/controller/prepare")
async def prepare_controller(body: PrepareControllerRequest, request: Request):
    """Run the one-time root setup for this PC (folders, NFS exports or mounts)."""
    from optimus.dashboard.onboarding import local_provisioning
    from optimus.controller_setup import controller_status, run_prepare

    local_provisioning(request)
    cluster = get_cluster()
    password = body.sudo_password.get_secret_value() if body.sudo_password else None
    body.sudo_password = None
    try:
        result = await asyncio.to_thread(run_prepare, cluster.config, password)
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    finally:
        password = None
    result["status"] = await asyncio.to_thread(controller_status, cluster.config)
    return result


@app.get("/api/cluster/invite")
async def cluster_invite(request: Request):
    """Copy-paste token for another developer's PC. Contains the cluster secret."""
    from optimus.dashboard.onboarding import local_provisioning
    from optimus.cluster_invite import InviteError, make_invite

    local_provisioning(request)
    try:
        return {"token": make_invite(get_cluster().config)}
    except InviteError as exc:
        raise HTTPException(409, str(exc))


@setup_router.post("/api/cluster/join")
async def cluster_join(body: JoinClusterRequest, request: Request):
    from optimus.dashboard.onboarding import local_provisioning
    from optimus.cluster_invite import InviteError, join

    local_provisioning(request)
    cluster = get_cluster()
    try:
        summary = await asyncio.to_thread(join, body.token, cluster.config_path, body.force)
    except InviteError as exc:
        raise HTTPException(409, str(exc))
    await asyncio.to_thread(cluster.reload_workers, cluster.config_path)
    cluster.probe_manager.start_probing_loop()
    return summary


app.include_router(setup_router)


@app.get("/")
def index_page():
    index = dist_dir / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=503, detail="Dashboard is not built. Run npm ci && npm run build in dashboard/.")
    return FileResponse(index, headers={"Cache-Control": "no-cache"})


@app.get("/api/overview")
def get_overview():
    cluster = get_cluster()
    states = cluster.probe_manager.get_all_states()
    avail = sum(1 for s in states if s.state == WorkerState.AVAILABLE)
    busy = sum(1 for s in states if s.state == WorkerState.BUSY)
    unavail = sum(1 for s in states if s.state == WorkerState.UNAVAILABLE)

    jobs = cluster.job_manager.list_jobs()
    active_jobs = sum(1 for j in jobs if j.status == JobState.JOB_RUNNING)

    total_cached_bytes = 0
    for s in states:
        if s.state in (WorkerState.AVAILABLE, WorkerState.BUSY):
            try:
                summary = cluster.cache_coordinator.get_summary(s.hostname, s.port, "", "")
                total_cached_bytes += summary.total_cached_bytes
            except Exception:
                pass

    checkpoint_dir = cluster.config.training.checkpoint_directory
    total_checkpoints = 0
    if os.path.isdir(checkpoint_dir):
        try:
            for j in os.listdir(checkpoint_dir):
                jpath = os.path.join(checkpoint_dir, j)
                if os.path.isdir(jpath):
                    total_checkpoints += sum(
                        1 for c in os.listdir(jpath) if c.startswith("checkpoint-") and not c.endswith(".tmp")
                    )
        except Exception:
            pass

    return {
        "controller_hostname": cluster.config.controller.hostname,
        "controller_system_hostname": socket.gethostname(),
        "configured_controller": cluster.config.controller.hostname,
        "total_workers": len(states),
        "available_workers": avail,
        "busy_workers": busy,
        "unavailable_workers": unavail,
        "active_jobs": active_jobs,
        "total_cached_bytes": total_cached_bytes,
        "total_checkpoints": total_checkpoints,
        "subnet": cluster.config.network.subnet or cluster.config.discovery.subnet or "auto-detect",
        "gateway": cluster.config.network.gateway,
        "interface": cluster.config.network.interface,
        "workers_configured": len(cluster.config.workers),
    }


@app.get("/api/workers")
async def get_workers():
    cluster = get_cluster()
    states = cluster.probe_manager.get_all_states()
    results = []
    for s in states:
        results.append({
            "worker_id": s.worker_id,
            "hostname": s.hostname,
            "port": s.port,
            "status": WorkerState.Name(s.state),
            "cpu_percent": s.cpu_percent,
            "ram_total_mb": s.ram_total_mb,
            "ram_available_mb": s.ram_available_mb,
            "cache_disk_available_gb": s.cache_disk_available_gb,
            "temperature_c": s.temperature_c if s.temperature_available else None,
            "active_jobs": s.active_jobs,
            "uptime_seconds": s.uptime_seconds,
            "consecutive_failures": s.consecutive_failures,
        })
    return results


@app.post("/api/probe")
async def trigger_probe():
    cluster = get_cluster()
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, cluster.probe_manager.probe_all)
    cluster.probe_manager.start_probing_loop()
    return {"status": "ok", "message": "Probes completed"}


@app.get("/api/discovery")
async def get_discovery():
    cluster = get_cluster()
    cached = cluster.discovery_manager.get_cached_lan_hosts()
    return [h.to_dict() for h in cached]


@app.post("/api/discovery/scan")
async def scan_lan():
    """
    Runs the same discovery as `optimus discover` (nmap port scan for optimusd,
    Avahi name resolution, /v1/status verification), rewrites config.yaml with
    the hosts found, and reloads the cluster's worker list.
    """
    cluster = get_cluster()
    config_path = cluster.config_path
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(
            None, lambda: discover_and_write(config_path, port=cluster.config.controller.tcp_port)
        )
    except DiscoveryError as e:
        raise HTTPException(status_code=503, detail=str(e))
    if result.hosts:
        await loop.run_in_executor(None, cluster.reload_workers, config_path)
    return {
        "subnet": result.subnet,
        "config_path": os.path.abspath(config_path),
        "config_updated": bool(result.hosts),
        "warnings": result.warnings,
        "hosts": [
            {
                "ip": h.ip,
                "hostname": h.hostname,
                "is_optimus_worker": True,
                "worker_id": h.worker_id,
                "status": h.status,
                "port": h.port,
                "is_controller": h.is_local,
                "is_gateway": False,
                "active_jobs": h.active_jobs,
            }
            for h in result.hosts
        ],
    }


@app.get("/api/datasets")
async def get_datasets():
    """List shared dataset versions independently of worker cache contents."""
    cluster = get_cluster()
    root = cluster.config.dataset.controller_storage

    def scan():
        datasets = []
        if not os.path.isdir(root):
            return datasets
        for dataset_id in sorted(os.listdir(root)):
            dataset_root = os.path.join(root, dataset_id)
            if not os.path.isdir(dataset_root):
                continue
            for version in sorted(os.listdir(dataset_root)):
                version_root = os.path.join(dataset_root, version)
                if not os.path.isdir(version_root):
                    continue
                files, size = 0, 0
                classes = [
                    d
                    for d in os.listdir(version_root)
                    if os.path.isdir(os.path.join(version_root, d)) and not d.startswith(".")
                ]
                for folder, _, names in os.walk(version_root):
                    for name in names:
                        if name == "manifest.json" or name.startswith("."):
                            continue
                        path = os.path.join(folder, name)
                        if os.path.isfile(path):
                            files += 1
                            size += os.path.getsize(path)
                from optimus.controller.dataset_manager import DatasetManager
                dm = getattr(cluster, "dataset_manager", None) or DatasetManager(root)
                manifest = None
                try:
                    manifest = dm.load_manifest(dataset_id, version)
                except Exception:
                    manifest = None
                has_manifest = manifest is not None
                manifest_files = manifest.total_files if manifest else 0
                manifest_stale = (
                    not has_manifest
                    or manifest_files != files
                    or (manifest is not None and not dm._manifest_matches_disk(version_root, manifest))
                )
                datasets.append({
                    "dataset_id": dataset_id,
                    "version": version,
                    "files": files,
                    "bytes": size,
                    "classes": len(classes),
                    "has_manifest": has_manifest,
                    "manifest_files": manifest_files,
                    "manifest_stale": manifest_stale,
                })
        return datasets

    return await asyncio.get_running_loop().run_in_executor(None, scan)


@app.post("/api/datasets/{dataset_id}/{version}/manifest")
async def rebuild_dataset_manifest(dataset_id: str, version: str, request: Request):
    from optimus.dashboard.onboarding import same_origin
    from optimus.dataset import Dataset

    same_origin(request)
    if not safe_component(dataset_id) or not safe_component(version):
        raise HTTPException(400, "Invalid dataset_id or version")
    cluster = get_cluster()
    src = os.path.join(cluster.config.dataset.controller_storage, dataset_id, version)
    if not os.path.isdir(src):
        raise HTTPException(404, f"Dataset '{dataset_id}/{version}' not found")
    try:
        manifest = await asyncio.to_thread(
            cluster.dataset_manager.prepare_dataset,
            Dataset(source=src, dataset_id=dataset_id, version=version),
            True,
        )
        return {
            "dataset_id": dataset_id,
            "version": version,
            "total_files": manifest.total_files,
            "total_bytes": manifest.total_bytes,
        }
    except FileNotFoundError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/datasets/{dataset_id}/{version}/warm")
async def warm_dataset_cache(dataset_id: str, version: str, request: Request):
    from optimus.dashboard.onboarding import same_origin
    from optimus.dataset import Dataset

    same_origin(request)
    if not safe_component(dataset_id) or not safe_component(version):
        raise HTTPException(400, "Invalid dataset_id or version")
    cluster = get_cluster()
    src = os.path.join(cluster.config.dataset.controller_storage, dataset_id, version)
    if not os.path.isdir(src):
        raise HTTPException(404, f"Dataset '{dataset_id}/{version}' not found")
    try:
        manifest = await asyncio.to_thread(
            cluster.dataset_manager.prepare_dataset,
            Dataset(source=src, dataset_id=dataset_id, version=version),
        )
    except FileNotFoundError as exc:
        raise HTTPException(400, str(exc))

    workers = [w for w in cluster.config.workers if w.enabled]
    results = []
    for w in workers:
        try:
            summary = await asyncio.to_thread(
                cluster.cache_coordinator.warm_cache, w.hostname, w.port, dataset_id, version
            )
            results.append({
                "hostname": w.hostname,
                "ok": True,
                "cached_files": summary.cached_files_count,
                "cached_bytes": summary.total_cached_bytes,
                "cache_hits": summary.cache_hits,
                "cache_misses": summary.cache_misses,
            })
        except Exception as exc:
            results.append({"hostname": w.hostname, "ok": False, "error": str(exc)})
    return {
        "dataset_id": dataset_id,
        "version": version,
        "total_files": manifest.total_files,
        "total_bytes": manifest.total_bytes,
        "workers": results,
    }


@app.delete("/api/datasets/{dataset_id}/{version}")
async def delete_dataset_version(dataset_id: str, version: str, request: Request):
    from optimus.dashboard.onboarding import local_provisioning

    local_provisioning(request)
    if not safe_component(dataset_id) or not safe_component(version):
        raise HTTPException(400, "Invalid dataset_id or version")
    cluster = get_cluster()
    root = Path(cluster.config.dataset.controller_storage).resolve()
    target = (root / dataset_id / version).resolve()
    if root not in target.parents or not target.is_dir():
        raise HTTPException(404, f"Dataset '{dataset_id}/{version}' not found")
    await asyncio.to_thread(shutil.rmtree, target)
    parent = target.parent
    if parent != root and parent.is_dir() and not any(parent.iterdir()):
        await asyncio.to_thread(parent.rmdir)
    return {"status": "deleted", "dataset_id": dataset_id, "version": version}


@app.get("/api/health/preflight")
async def get_preflight():
    from optimus.ops import preflight_report

    return await asyncio.to_thread(preflight_report, get_cluster())


@app.post("/api/storage/remount")
async def remount_storage(req: WorkerOpsRequest, request: Request):
    from optimus.dashboard.onboarding import local_provisioning
    from optimus.ops import remount_workers

    local_provisioning(request)
    results = await asyncio.to_thread(
        remount_workers, get_cluster(), req.hostnames, req.user
    )
    return {"results": results, "ok": all(r["ok"] for r in results)}


@app.post("/api/nodes/sync-code")
async def sync_nodes_code(req: WorkerOpsRequest, request: Request):
    from optimus.dashboard.onboarding import local_provisioning
    from optimus.ops import sync_worker_code

    local_provisioning(request)
    try:
        results = await asyncio.to_thread(
            sync_worker_code,
            get_cluster(),
            req.hostnames,
            req.user,
            not req.code_only,
        )
    except FileNotFoundError as exc:
        raise HTTPException(400, str(exc))
    return {"results": results, "ok": all(r["ok"] for r in results)}


@app.get("/api/cache")
def get_cache_info(dataset_id: str = "", version: str = ""):
    cluster = get_cluster()
    states = cluster.probe_manager.get_all_states()
    results = []
    for s in states:
        try:
            summary = cluster.cache_coordinator.get_summary(s.hostname, s.port, dataset_id, version)
            results.append({
                "hostname": s.hostname,
                "dataset_id": dataset_id,
                "version": version,
                "cached_files": summary.cached_files_count,
                "cached_bytes": summary.total_cached_bytes,
                "cache_hits": summary.cache_hits,
                "cache_misses": summary.cache_misses,
                "downloaded_bytes": summary.downloaded_bytes,
                "revision": summary.registry_revision,
            })
        except Exception as e:
            results.append({
                "hostname": s.hostname,
                "dataset_id": dataset_id,
                "version": version,
                "error": str(e),
            })
    return results


@app.post("/api/schedule")
async def schedule_workers(req: ScheduleRequest):
    cluster = get_cluster()
    try:
        result = cluster.schedule(
            dataset_id=req.dataset_id,
            dataset_version=req.dataset_version,
            workers=req.workers,
            job_id=req.job_id,
        )
        return result.to_dict()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/jobs")
async def get_jobs():
    return (await collect_jobs(get_cluster()))["jobs"]


@app.get("/api/jobs/observations")
async def get_job_observations():
    return await collect_jobs(get_cluster())


@app.get("/api/storage")
async def get_storage():
    return await collect_storage(get_cluster())


@app.get("/api/jobs/{job_id}/logs")
async def get_job_logs(job_id: str, hostname: str, rank: int = 0):
    cluster = get_cluster()
    if not safe_component(job_id) or rank < 0:
        raise HTTPException(400, "Invalid job ID or rank")
    worker = next((w for w in cluster.config.workers if w.enabled and w.hostname == hostname), None)
    if worker is None:
        raise HTTPException(404, "Worker is not configured")
    from optimus.protocol.rest import job_path
    try:
        client = cluster.client_manager.get_client(worker.hostname, worker.port)
        _, data = await asyncio.to_thread(client.request, "GET", job_path(job_id) + "/logs", query={"rank": rank}, timeout=3)
        return data
    except Exception as exc:
        raise HTTPException(502, str(exc))


@app.post("/api/jobs/{job_id}/stop")
async def stop_job(job_id: str):
    cluster = get_cluster()
    if not safe_component(job_id):
        raise HTTPException(400, "Invalid job ID")
    jobs = (await collect_jobs(cluster))["jobs"]
    job = next((j for j in jobs if j["job_id"] == job_id), None)
    if not job or not job.get("stoppable"):
        raise HTTPException(409, "This job cannot be stopped from this controller. Its originating controller must share the run directory.")
    directory = Path(cluster.config.scheduler.output_directory) / job_id
    # Originating JobManager sees the cancellation and stops the group without restarting.
    await asyncio.to_thread((directory / "cancel.json").write_text, json.dumps({"reason": "Stopped from dashboard"}))
    return {"status": "requested", "message": "Cancellation requested; awaiting originating controller"}


def _scan_local_checkpoints(base_dir: str, runs_dir: str) -> List[Dict[str, Any]]:
    base_dir = os.path.abspath(base_dir)
    runs_dir = os.path.abspath(runs_dir)
    results = []
    if not os.path.isdir(base_dir):
        return results

    for job_name in os.listdir(base_dir):
        job_path = os.path.join(base_dir, job_name)
        if not os.path.isdir(job_path):
            continue

        latest_target = ""
        latest_file = os.path.join(job_path, "latest.json")
        if os.path.isfile(latest_file):
            try:
                with open(latest_file, "r") as f:
                    ldata = json.load(f)
                latest_target = os.path.basename(ldata.get("latest_checkpoint", ""))
            except Exception:
                pass

        saved_by_node = "Unknown"
        participating_nodes = []
        sched_file = os.path.join(runs_dir, job_name, "selected_nodes.json")
        if os.path.isfile(sched_file):
            try:
                with open(sched_file, "r") as f:
                    sdata = json.load(f)
                nodes = sdata.get("selected_nodes", [])
                for n in nodes:
                    participating_nodes.append(n.get("hostname", ""))
                    if n.get("rank") == 0:
                        saved_by_node = f"{n.get('hostname')} ({n.get('worker_id', 'Rank 0')})"
            except Exception:
                pass

        for item in os.listdir(job_path):
            if item.startswith("checkpoint-") and not item.endswith(".tmp"):
                ckpt_dir = os.path.join(job_path, item)
                if not os.path.isdir(ckpt_dir):
                    continue

                meta_dict = {}
                meta_path = os.path.join(ckpt_dir, "metadata.json")
                if os.path.isfile(meta_path):
                    try:
                        with open(meta_path, "r") as f:
                            meta_dict = json.load(f)
                    except Exception:
                        pass

                files = []
                total_bytes = 0
                model_bytes = 0
                mtime = 0.0
                try:
                    for fname in os.listdir(ckpt_dir):
                        fpath = os.path.join(ckpt_dir, fname)
                        if os.path.isfile(fpath):
                            files.append(fname)
                            sz = os.path.getsize(fpath)
                            total_bytes += sz
                            if fname == "model.pt":
                                model_bytes = sz
                            mt = os.path.getmtime(fpath)
                            if mt > mtime:
                                mtime = mt
                except Exception:
                    pass

                epoch = meta_dict.get("epoch", 0)
                if "epoch" not in meta_dict and item.startswith("checkpoint-"):
                    try:
                        epoch = int(item.split("-")[1])
                    except Exception:
                        pass

                created_str = (
                    datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
                    if mtime > 0
                    else "-"
                )

                results.append({
                    "job_id": job_name,
                    "checkpoint_name": item,
                    "epoch": epoch,
                    "global_step": meta_dict.get("global_step", 0),
                    "loss": round(float(meta_dict.get("loss", 0.0)), 4),
                    "dataset_id": meta_dict.get("dataset_id", "default"),
                    "dataset_version": meta_dict.get("dataset_version", "v1"),
                    "world_size": meta_dict.get("world_size", 1),
                    "model_size_mb": round(model_bytes / (1024 * 1024), 2),
                    "total_size_mb": round(total_bytes / (1024 * 1024), 2),
                    "is_latest": (item == latest_target),
                    "saved_by_node": saved_by_node,
                    "participating_nodes": participating_nodes,
                    "saved_files": files,
                    "mtime": mtime,
                    "created_at": created_str,
                    "path": ckpt_dir,
                    "verified_nodes": [],
                })

    results.sort(key=lambda x: (x["mtime"], x["job_id"], x["epoch"]), reverse=True)
    return results


async def collect_checkpoints_data(cluster: Optimus) -> Dict[str, Any]:
    base_dir = cluster.config.training.checkpoint_directory
    worker_dir = cluster.config.training.worker_checkpoint_directory or base_dir
    runs_dir = cluster.config.scheduler.output_directory
    loop = asyncio.get_event_loop()

    # 1. Local controller scan
    controller_ckpts = await loop.run_in_executor(
        None, _scan_local_checkpoints, base_dir, runs_dir
    )

    nodes_data = []
    controller_host = cluster.config.controller.hostname

    controller_avail_gb = 0
    try:
        controller_avail_gb = int(shutil.disk_usage(base_dir).free / (1024 * 1024 * 1024))
    except Exception:
        pass

    nodes_data.append({
        "hostname": controller_host,
        "worker_id": "controller",
        "role": "Controller",
        "status": "ONLINE",
        "accessible": os.path.isdir(base_dir),
        "checkpoint_dir": base_dir,
        "disk_available_gb": controller_avail_gb,
        "checkpoints_count": len(controller_ckpts),
    })

    worker_ckpts_by_node: Dict[str, List[Any]] = {}

    for w_cfg in cluster.config.workers:
        if not w_cfg.enabled:
            continue
        hostname = w_cfg.hostname
        port = getattr(w_cfg, "port", 45870)

        node_info = {
            "hostname": hostname,
            "worker_id": f"worker-{hostname.split('.')[0]}",
            "role": "Worker",
            "status": "UNAVAILABLE",
            "accessible": False,
            "checkpoint_dir": worker_dir,
            "disk_available_gb": 0,
            "checkpoints_count": 0,
        }

        try:
            client = cluster.client_manager.get_client(hostname, port)
            c_resp = await loop.run_in_executor(
                None, lambda: client.list_checkpoints(checkpoint_dir=worker_dir, timeout=2.5)
            )

            if c_resp:
                node_info["status"] = "AVAILABLE" if c_resp.accessible else "ERROR"
                node_info["accessible"] = c_resp.accessible
                node_info["worker_id"] = c_resp.worker_id or node_info["worker_id"]
                node_info["disk_available_gb"] = int(
                    c_resp.disk_available_bytes / (1024 * 1024 * 1024)
                )
                node_info["checkpoints_count"] = len(c_resp.checkpoints)
                if c_resp.error_message:
                    node_info["error_message"] = c_resp.error_message
                worker_ckpts_by_node[hostname] = c_resp.checkpoints
        except Exception as e:
            node_info["error_message"] = str(e)

        nodes_data.append(node_info)

    # Union inventories: remote-only checkpoints must remain visible.
    merged = {(c["job_id"], c["checkpoint_name"]): c for c in controller_ckpts}
    for checkpoint in controller_ckpts:
        checkpoint["verified_nodes"] = [controller_host]
        checkpoint["locations"] = [{"hostname": controller_host, "path": checkpoint["path"]}]
    for hostname, entries in worker_ckpts_by_node.items():
        for entry in entries:
            key = (entry.job_id, entry.checkpoint_name)
            if key not in merged:
                checkpoint = entry.to_dict()
                checkpoint.update(model_size_mb=round(entry.model_size_bytes / 1048576, 2),
                                  total_size_mb=round(entry.total_size_bytes / 1048576, 2),
                                  saved_by_node="Unknown", participating_nodes=[], verified_nodes=[], locations=[],
                                  created_at=datetime.datetime.fromtimestamp(entry.mtime).isoformat() if entry.mtime else "-")
                merged[key] = checkpoint
            merged[key]["verified_nodes"].append(hostname)
            merged[key]["locations"].append({"hostname": hostname, "path": entry.path})
    controller_ckpts = sorted(merged.values(), key=lambda c: c["mtime"], reverse=True)

    total_size_mb = sum(c["total_size_mb"] for c in controller_ckpts)

    summary = {
        "total_checkpoints": len(controller_ckpts),
        "total_size_mb": round(total_size_mb, 2),
        "nodes_count": len(nodes_data),
        "nodes_accessible_count": sum(1 for n in nodes_data if n["accessible"]),
        "latest_job": controller_ckpts[0]["job_id"] if controller_ckpts else "-",
        "latest_checkpoint": controller_ckpts[0]["checkpoint_name"] if controller_ckpts else "-",
    }

    return {
        "summary": summary,
        "nodes": nodes_data,
        "checkpoints": controller_ckpts,
    }


@app.get("/api/checkpoints")
async def get_checkpoints():
    cluster = get_cluster()
    return await collect_checkpoints_data(cluster)


@app.get("/api/checkpoints/{job_id}/{checkpoint_name}/metadata")
async def get_checkpoint_metadata(job_id: str, checkpoint_name: str):
    cluster = get_cluster()
    base_dir = cluster.config.training.checkpoint_directory
    if not safe_component(job_id) or not safe_component(checkpoint_name):
        raise HTTPException(400, "Invalid checkpoint identifier")
    meta_path = os.path.join(base_dir, job_id, checkpoint_name, "metadata.json")
    if not os.path.isfile(meta_path):
        raise HTTPException(status_code=404, detail="Checkpoint metadata not found")
    try:
        with open(meta_path, "r") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
