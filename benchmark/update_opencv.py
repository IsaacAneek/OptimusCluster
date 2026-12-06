"""Session repair: update the benchmark-only OpenCV wheel for base NumPy 2.4."""
import json
from pathlib import Path
import shlex
import subprocess
import yaml

BASE=Path(__file__).resolve().parent


def main():
    cfg=yaml.safe_load((BASE.parent/'config.yaml').read_text())
    rows=[]
    for node in cfg['workers']:
        if not node.get('enabled',True):continue
        common=['-o','BatchMode=yes','-o','ConnectTimeout=8',
            '-o','UserKnownHostsFile='+str(BASE.parent/'.optimus/known_hosts')]
        host='pi@'+node['ip_address']
        subprocess.run(['scp',*common,str(BASE/'requirements-yolo.txt'),host+':/tmp/optimus-benchmark-requirements.txt'],check=True)
        cleanup="from pathlib import Path;import shutil;p=Path('/opt/optimus/code/benchmark/vendor/opencv_python_headless-4.12.0.88.dist-info');shutil.rmtree(p) if p.exists() else None"
        verify="import cv2,numpy;from importlib.metadata import requires;print(cv2.__version__,numpy.__version__);print(requires('opencv-python-headless'))"
        command=('sudo /opt/optimus/venv/bin/python -m pip install --disable-pip-version-check '
            '--no-deps --only-binary=:all: --upgrade --target /opt/optimus/code/benchmark/vendor '
            'opencv-python-headless==5.1.0.95 && '
            'sudo /opt/optimus/venv/bin/python -c '+shlex.quote(cleanup)+' && '
            'sudo install -m 0644 /tmp/optimus-benchmark-requirements.txt /opt/optimus/code/benchmark/requirements-yolo.txt && '
            'PYTHONPATH=/opt/optimus/code/benchmark/vendor /opt/optimus/venv/bin/python -c '+shlex.quote(verify))
        print('Updating benchmark OpenCV:',node['hostname'],flush=True)
        result=subprocess.run(['ssh',*common,host,command],capture_output=True,text=True)
        (BASE/'artifacts'/('opencv-'+node['hostname']+'.txt')).write_text(result.stdout+result.stderr)
        print(result.stdout[-1200:],flush=True)
        rows.append(dict(hostname=node['hostname'],exit_code=result.returncode))
        if result.returncode:raise RuntimeError(result.stderr)
    (BASE/'artifacts/opencv-update.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':main()
