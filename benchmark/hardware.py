"""Collect static worker hardware/runtime metadata after timed training."""
import json
from pathlib import Path
import subprocess
import yaml

BASE=Path(__file__).resolve().parent
SCRIPT='''import datetime, hashlib, inspect, json, os, platform, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0,'/opt/optimus/code/benchmark/vendor')
from importlib.metadata import version
import psutil, torch, torchvision
from optimus.cache.manager import CacheManager
from optimus.worker.executor import TrainingExecutor
board=Path('/proc/device-tree/model')
throttle=None
if shutil.which('vcgencmd'):
    result=subprocess.run(['vcgencmd','get_throttled'],capture_output=True,text=True,timeout=5)
    throttle=result.stdout.strip() or result.stderr.strip()
print(json.dumps(dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    hostname=platform.node(), board=board.read_bytes().decode().strip('\\0') if board.exists() else None,
    architecture=platform.machine(), os=platform.platform(), logical_cpus=os.cpu_count(),
    ram_bytes=psutil.virtual_memory().total,
    cpu_freq_mhz=psutil.cpu_freq()._asdict() if psutil.cpu_freq() else None,
    link_mbps={k:v.speed for k,v in psutil.net_if_stats().items()},
    torch=torch.__version__,torchvision=torchvision.__version__,python=platform.python_version(),
    benchmark_packages={name:version(name) for name in ['numpy','ultralytics','opencv-python-headless','scipy','matplotlib','polars']},
    throttled_after_benchmark=throttle,
    installed_source_sha256={cls.__name__:hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
        for cls in [CacheManager,TrainingExecutor]})))'''


def main():
    cfg=yaml.safe_load((BASE.parent/'config.yaml').read_text())
    import shlex
    rows=[]
    for node in cfg['workers']:
        if not node.get('enabled',True):continue
        command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',
            '-o','UserKnownHostsFile='+str(BASE.parent/'.optimus/known_hosts'),
            'pi@'+node['ip_address'],'/opt/optimus/venv/bin/python -c '+shlex.quote(SCRIPT)]
        result=subprocess.run(command,capture_output=True,text=True,check=True)
        rows.append(json.loads(result.stdout))
    (BASE/'hardware.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
