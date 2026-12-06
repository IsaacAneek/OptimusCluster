"""Read-only periodic cluster resource/job observations during the matrix."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import signal
import time
from optimus import Optimus

BASE=Path(__file__).resolve().parent
running=True


def stop(*args):
    global running
    running=False


def main():
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    cluster=Optimus(config=str(BASE.parent/'config.yaml'))
    fields=['observed_utc','hostname','job_id','rank','state','cpu_percent','ram_available_mb',
            'temperature_c','temperature_available','cache_disk_available_gb','active_jobs','error']
    path=BASE/'cluster_observations.csv'
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        deadline=time.monotonic()+3600
        while running and time.monotonic()<deadline:
            for worker in cluster.config.workers:
                if not worker.enabled:continue
                row=dict(observed_utc=datetime.now(timezone.utc).isoformat(),hostname=worker.hostname)
                try:
                    client=cluster.client_manager.get_client(worker.hostname,worker.port)
                    resource=client.get_resources()
                    row.update({k:getattr(resource,k) for k in fields if hasattr(resource,k)})
                    row['state']=resource.status
                    _,data=client.request('GET','/v1/jobs',timeout=2.)
                    active=[j for j in data.get('jobs',[]) if j.get('status')==2]
                    if active:row.update(job_id=active[0]['job_id'],rank=active[0]['rank'])
                except Exception as exc:row['error']=str(exc)
                writer.writerow(row)
            stream.flush()
            time.sleep(2)
    cluster.close()


if __name__=='__main__':main()
