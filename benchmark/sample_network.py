"""Optional read-only SSH NIC counter sampling; reports host-wide Ethernet traffic."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import yaml

BASE=Path(__file__).resolve().parent


def main():
    cfg=yaml.safe_load((BASE.parent/'config.yaml').read_text())
    records=[]
    previous={}
    for sample in range(4):
        for worker in cfg['workers']:
            if not worker.get('enabled',True):continue
            command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',
                '-o','UserKnownHostsFile='+str(BASE.parent/'.optimus/known_hosts'),
                'pi@'+worker['ip_address'],
                'cat /sys/class/net/eth0/statistics/rx_bytes /sys/class/net/eth0/statistics/tx_bytes /sys/class/net/eth0/speed']
            completed=subprocess.run(command,check=True,capture_output=True,text=True)
            rx,tx,speed=map(int,completed.stdout.split())
            tick=time.monotonic();host=worker['hostname']
            row=dict(observed_utc=datetime.now(timezone.utc).isoformat(),hostname=host,
                     interface='eth0',rx_bytes=rx,tx_bytes=tx,link_mbps=speed,
                     interval_s='',rx_mbps='',tx_mbps='')
            if host in previous:
                old=previous[host];dt=tick-old[0]
                row.update(interval_s=dt,rx_mbps=(rx-old[1])*8/dt/1e6,tx_mbps=(tx-old[2])*8/dt/1e6)
            previous[host]=(tick,rx,tx);records.append(row)
        if sample<3:time.sleep(5)
    path=BASE/'network_samples.csv'
    exists=path.exists()
    with path.open('a',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        if not exists:writer.writeheader()
        writer.writerows(records)
    print(json.dumps(records[-3:],indent=2))


if __name__=='__main__':main()
