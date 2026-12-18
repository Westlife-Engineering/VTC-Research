"""Close E006 without touching other running tasks. Only report their total number."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import subprocess
from collections import Counter
import os
from hashlib import sha256
from gpu_ledger import FLEETS, RAW

def release_checks(base):
    ledger=json.loads((base/'gpu_ledger.json').read_bytes())
    assert ledger['status']=='complete' and not ledger['open_receipts']
    with (base/'gpu_processes.csv').open() as f:
        rows=list(csv.DictReader(f))
    expected={r['uuid'] for r in rows}
    assert len(expected)==8
    pids={int(r['pid']) for r in rows if r['pid']}
    end_by_card={i:max(float(r['end'])for r in rows if int(r['physical'])==i)for i in range(8)}
    queues={}
    for tag,name in dict(FLEETS,adaptive_normal='extension/adaptive/response-fleet').items():
        d=RAW/name
        state={k:len(list((d/k).glob('*.json*'))) for k in ('pending','active','completed','failed')}
        assert not state['pending']and not state['active']and state['completed']
        assert (d/'control/stop').is_file(),tag
        assert all((slot/'end.json').exists()for slot in (d/'slots').glob('g*-*'))
        queues[tag]=state
    assert queues['P25']==dict(pending=0,active=0,completed=508,failed=1)
    proof=RAW/'extension/operations/canceled-before-launch.json'
    waiting=json.loads(proof.read_bytes())['waiting']
    canceled=dict(Counter(r['stage'] for r in waiting))
    assert len(waiting)==36 and set(canceled)=={'diffuse_scale','window_mixture','residual_axis'}
    for stage in (*canceled,'coverage_path'):
        assert not (RAW/'extension'/stage/'fleet').exists()
        assert not (Path(__file__).resolve().parents[1]/stage/'results').exists()
    return dict(pids=pids,expected=expected), dict(queues=queues,last_window_end=end_by_card,
        canceled=canceled,cancel_sha256=sha256(proof.read_bytes()).hexdigest())


def snapshot(identities):
    def query(k,fields):
        raw=subprocess.check_output(['nvidia-smi','--query-'+k+'='+fields,
             '--format=csv,noheader,nounits'],text=True)
        return list(csv.reader(raw.splitlines(),skipinitialspace=True))
    devices=query('gpu','uuid')
    assert {x[0]for x in devices}==identities['expected']
    active=query('compute-apps','gpu_uuid,pid')
    matches=0
    for device,pid in active:
        folder=Path('/proc')/pid
        try:
            if folder.stat().st_uid!=os.getuid():continue
            raw=(folder/'cmdline').read_bytes()
            wd=str((folder/'cwd').readlink())
            if str(RAW.parents[1]).encode() in raw or str(RAW.parents[1])in wd:
                matches+=1
            elif int(pid)in identities['pids'] and b'lane6.py'in raw:matches+=1
        except FileNotFoundError:
            continue
    assert matches==0
    return dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                cards=len(devices),compute_contexts=len(active),e006_compute_contexts=matches)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=Path(__file__).resolve().parents[1]/'results/overview/resources')
    p.add_argument('--compare',type=Path)
    p.add_argument('--record',action='store_true')
    a=p.parse_args()
    identities,fixed=release_checks(a.base)
    if a.compare:
        for name in ('gpu_ledger.csv','gpu_processes.csv','gpu_ledger.json'):
            left=(a.base/name).read_bytes()
            right=(a.compare/name).read_bytes()
            if name.endswith('.json'):
                left,right=json.loads(left),json.loads(right)
                for obj in (left,right):obj.pop('recorded_at_utc')
            assert left==right,name
    live=snapshot(identities)
    out=a.base/'release.json'
    if a.record:
        with out.open('x')as f:json.dump(dict(**fixed,observed=live),f,indent=2,sort_keys=True)
    record=json.loads(out.read_bytes())
    assert record.pop('observed')['e006_compute_contexts']==0
    assert record==json.loads(json.dumps(fixed))
    print(live)
if __name__=='__main__':
    main()
