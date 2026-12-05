"""
``optimus`` command line interface.

    optimus discover [--subnet CIDR] [--config config.yaml] ...

Scans the LAN for optimusd workers and generates config.yaml.
"""

import argparse
import logging
import os
import sys

import yaml
from optimus.configuration import config_path

from optimus.discover import (
    DEFAULT_PORT,
    DiscoveryError,
    build_config_dict,
    discover_and_write,
    run_discovery,
)


def _cmd_discover(args: argparse.Namespace) -> int:
    try:
        if args.dry_run:
            cfg = {}
            if os.path.isfile(args.config):
                with open(args.config, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
            result = run_discovery(
                subnet=args.subnet or (cfg.get("discovery") or {}).get("subnet_override") or None,
                port=args.port or (cfg.get("controller") or {}).get("tcp_port") or DEFAULT_PORT,
                secret=args.secret or (cfg.get("cluster") or {}).get("secret") or "",
                verify=not args.no_verify, include_local=args.include_local,
            )
        else:
            result = discover_and_write(
                args.config, subnet=args.subnet, port=args.port, secret=args.secret,
                verify=not args.no_verify, include_local=args.include_local,
                merge=args.merge, output_path=args.output,
            )
    except DiscoveryError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(f"Scanned {result.subnet} for optimusd on port {result.port}")
    for h in result.hosts:
        extra = f"  [{h.status}, {h.worker_id}]" if h.verified else ""
        print(f"  {h.ip:<16} {h.hostname}{extra}")
    for w in result.warnings:
        print(f"warning: {w}", file=sys.stderr)

    if not result.hosts:
        return 2
    target = args.output or args.config
    if args.dry_run:
        print("\n(dry run) config that would be written:\n")
        print(yaml.safe_dump(build_config_dict(None, result, secret=args.secret), sort_keys=False))
    else:
        print(f"Wrote {len(result.hosts)} worker(s) to {target}")
    return 0


def _cmd_dashboard(args):
    import uvicorn
    from optimus.configuration import config_path, read_data
    path=config_path(args.config)
    data=read_data(path)
    os.environ['OPTIMUS_CONFIG']=str(path)
    uvicorn.run('optimus.dashboard.app:app',host=data['controller']['dashboard_host'],port=data['controller']['dashboard_port'])
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from optimus.ops import preflight_report
    from optimus.sdk import Optimus

    cluster = Optimus(config=args.config, allow_empty=True)
    report = preflight_report(cluster)
    print(f"Controller: {report['controller_hostname']} (NFS server: {report['nfs_server']})")
    print(f"Live IP(s): {', '.join(report['live_ips']) or 'none'} (config.yaml: {report['configured_ip'] or 'unset'})")
    print("Controller directories:")
    for name, info in report["directories"].items():
        status = "OK" if info["ok"] else ("MISSING" if not info["exists"] else "NOT WRITABLE")
        print(f"  {name:<12} {info['path']:<30} [{status}]")
    if report["workers"]:
        print("Workers:")
        for w in report["workers"]:
            state = "OK" if w["reachable"] and not w["stale_mounts"] else (
                "STALE NFS" if w["stale_mounts"] else "UNREACHABLE"
            )
            print(f"  {w['hostname']:<24} [{state}]")
            for err in w["errors"]:
                print(f"    - {err}")
    if report["issues"]:
        print("\nIssues found:")
        for issue in report["issues"]:
            print(f"  * {issue}")
        return 1
    print("\nAll controller and worker checks passed.")
    return 0


def _cmd_warm_cache(args: argparse.Namespace) -> int:
    from optimus.dataset import Dataset
    from optimus.sdk import Optimus

    cluster = Optimus(config=args.config)
    src = os.path.join(cluster.config.dataset.controller_storage, args.dataset_id, args.version)
    ds = Dataset(source=src, dataset_id=args.dataset_id, version=args.version)
    manifest = cluster.dataset_manager.prepare_dataset(ds, force_rehash=args.rehash)
    print(f"Prepared manifest for {args.dataset_id}:{args.version} ({manifest.total_files} files, {manifest.total_bytes:,} bytes)")
    summaries = cluster.warm_cache(args.dataset_id, args.version)
    for host, summary in summaries.items():
        print(
            f"  {host:<24} {summary.cached_files_count}/{manifest.total_files} files "
            f"({summary.total_cached_bytes:,} bytes, hits={summary.cache_hits})"
        )
    return 0


def _cmd_remount(args: argparse.Namespace) -> int:
    from optimus.ops import remount_workers
    from optimus.sdk import Optimus

    cluster = Optimus(config=args.config)
    results = remount_workers(cluster, hostnames=args.workers or None, user=args.user)
    failed = 0
    for r in results:
        tag = "OK" if r["ok"] else "FAILED"
        print(f"  {r['hostname']:<24} [{tag}] {r['stderr'] if not r['ok'] else ''}".rstrip())
        if not r["ok"]:
            failed += 1
    return 1 if failed else 0


def _cmd_sync(args: argparse.Namespace) -> int:
    from optimus.ops import sync_worker_code
    from optimus.sdk import Optimus

    cluster = Optimus(config=args.config)
    results = sync_worker_code(
        cluster,
        hostnames=args.workers or None,
        user=args.user,
        include_package=not args.code_only,
    )
    failed = 0
    for r in results:
        tag = "OK" if r["ok"] else "FAILED"
        detail = ", ".join(r.get("synced") or []) if r["ok"] else r["stderr"]
        print(f"  {r['hostname']:<24} [{tag}] {detail}")
        if not r["ok"]:
            failed += 1
    return 1 if failed else 0


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="optimus", description="Optimus cluster tools")
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("discover", help="scan the LAN for optimusd workers and write config.yaml")
    d.add_argument("--config", default=str(config_path()), help="config file to read defaults from and update")
    d.add_argument("--output", default=None, help="write here instead of --config")
    d.add_argument("--subnet", default=None, help="CIDR to scan (default: detected from the local interface)")
    d.add_argument("--port", type=int, default=None, help=f"optimusd port (default: {DEFAULT_PORT})")
    d.add_argument("--secret", default=None, help="cluster secret for /v1/status verification (default: from config)")
    d.add_argument("--no-verify", action="store_true", help="skip the /v1/status check; trust the open port")
    d.add_argument("--include-local", action="store_true", help="also list this machine if it runs optimusd")
    d.add_argument("--merge", action="store_true", help="keep previously configured workers that were not found")
    d.add_argument("--dry-run", action="store_true", help="scan and print; do not write any file")
    d.set_defaults(func=_cmd_discover)

    dashboard = sub.add_parser("dashboard", help="start the backend using config.yaml host/port settings")
    dashboard.add_argument("--config", default=None, help="canonical config path (or OPTIMUS_CONFIG)")
    dashboard.set_defaults(func=_cmd_dashboard)

    doc = sub.add_parser("doctor", help="check controller directories, mDNS/IP drift, and worker NFS mounts")
    doc.add_argument("--config", default=str(config_path()), help="config file path")
    doc.set_defaults(func=_cmd_doctor)

    warm = sub.add_parser("warm-cache", help="prepare manifest and hydrate local dataset cache on all workers")
    warm.add_argument("dataset_id", help="dataset ID under dataset.controller_storage")
    warm.add_argument("--version", default="v1", help="dataset version (default: v1)")
    warm.add_argument("--rehash", action="store_true", help="force manifest rehash before warming")
    warm.add_argument("--config", default=str(config_path()), help="config file path")
    warm.set_defaults(func=_cmd_warm_cache)

    rem = sub.add_parser("remount", help="remount NFS dataset and checkpoint shares on workers via mDNS")
    rem.add_argument("--config", default=str(config_path()), help="config file path")
    rem.add_argument("--user", default="pi", help="SSH username on workers (default: pi)")
    rem.add_argument("--workers", nargs="*", default=None, help="specific worker hostnames to remount")
    rem.set_defaults(func=_cmd_remount)

    sync = sub.add_parser("sync", help="fast sync of worker-code, examples, and optimus package to workers")
    sync.add_argument("--config", default=str(config_path()), help="config file path")
    sync.add_argument("--user", default="pi", help="SSH username on workers (default: pi)")
    sync.add_argument("--workers", nargs="*", default=None, help="specific worker hostnames to sync")
    sync.add_argument("--code-only", action="store_true", help="sync only worker-code/ and example/ without reinstalling optimus")
    sync.set_defaults(func=_cmd_sync)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
