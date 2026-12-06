"""Deploy only new benchmark files to idle workers, preserving existing services."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import yaml
from optimus import Optimus

BASE = Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--code-only',action='store_true')
    args=parser.parse_args()
    cfg = yaml.safe_load((BASE.parent/'config.yaml').read_text())
    cluster = Optimus(config=str(BASE.parent/'config.yaml'))
    cluster.probe_manager.probe_all_resources()
    states = cluster.probe_manager.get_all_states()
    if any(s.active_jobs or s.last_error for s in states):
        raise RuntimeError('Deployment requires all configured workers reachable and idle')
    archive = BASE/'artifacts/code.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in [*BASE.glob('*.py'), BASE/'requirements-yolo.txt', * (BASE/'models').glob('*.py')]:
            tar.add(p,arcname='benchmark/'+str(p.relative_to(BASE)))
    trust = str(BASE.parent/'.optimus/known_hosts')
    receipts = []
    for worker in cfg['workers']:
        if not worker.get('enabled',True): continue
        address = worker.get('ip_address') or worker['hostname']
        common = ['-o','BatchMode=yes','-o','ConnectTimeout=10','-o','UserKnownHostsFile='+trust]
        target = 'pi@'+address
        subprocess.run(['scp',*common,str(archive),target+':/tmp/optimus-benchmark.tar.gz'],check=True)
        command = ('sudo install -d -m 0755 /opt/optimus/code && '
            'sudo tar -xzf /tmp/optimus-benchmark.tar.gz -C /opt/optimus/code && ')
        if not args.code_only:
            command += ('sudo /opt/optimus/venv/bin/python -m pip install --disable-pip-version-check '
            '--no-deps --only-binary=:all: --target /opt/optimus/code/benchmark/vendor '
            '-r /opt/optimus/code/benchmark/requirements-yolo.txt && ')
        command += ('PYTHONPATH=/opt/optimus/code/benchmark/vendor:/opt/optimus/code '
            '/opt/optimus/venv/bin/python -c '+shlex.quote(
                'import torch,torchvision,ultralytics,sys; print(torch.__version__,torchvision.__version__,ultralytics.__version__,sys.version)')+
            ' && cat /sys/class/net/eth0/speed && df -h /opt/optimus/cache')
        print('DEPLOY',worker['hostname'],flush=True)
        result = subprocess.run(['ssh',*common,target,command],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (BASE/'artifacts'/('deploy-'+worker['hostname']+'.txt')).write_text(result.stdout)
        print(result.stdout[-2000:],flush=True)
        receipts.append(dict(hostname=worker['hostname'],exit_code=result.returncode))
        (BASE/'artifacts'/('deployment-code-only.json' if args.code_only else 'deployment.json')).write_text(json.dumps(receipts,indent=2))
        if result.returncode: raise RuntimeError('Worker deployment failed; see receipt')


if __name__ == '__main__': main()
