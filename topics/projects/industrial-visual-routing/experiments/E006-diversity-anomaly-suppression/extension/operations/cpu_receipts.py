"""Account for explicitly timed CPU work preserved in E006 extension review snapshots.

Only process CPU seconds from a specific leaf receipt or timing field are
admitted. Other phases remain unmeasured. Never extrapolate from elapsed time.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
from evidence_audit import PACKETS, CACHE, sha
from compare_results import OV,table

FOLDERS=('', 'usage','timing','clock')
COLUMNS=('cpu','cpu_seconds')
SIZE=1024*1024
MAX=10000000


def analysis(record):
    path,size,expected,rel=record
    payload=path.read_bytes()
    assert len(payload)==int(size) and hashlib.sha256(payload).hexdigest()==expected
    if b'"cpu"'not in payload and b'"cpu_seconds"'not in payload:return None
    value=json.loads(payload)
    if not isinstance(value,dict):return None
    readings=[]
    for key in FOLDERS:
        part=value.get(key)if key else value
        if not isinstance(part,dict):continue
        for column in COLUMNS:
            seconds=part.get(column)
            if type(seconds) in (int,float):
                assert 0<=seconds<=MAX
                readings.append((key+'.'+column if key else column,seconds))
    if len(readings)!=1:return None
    field,seconds=readings[0]
    return [rel,field,seconds,expected]


def part(manifest,cache,workers,force):
    tag=manifest.parent.name
    digest=sha(manifest)
    path=cache/(tag+'.json')
    if path.is_file() and not force:
        old=json.loads(path.read_bytes())
        if old['manifest']==digest and old['source']==sha(Path(__file__)):return old
    with manifest.open()as f:
        inputs=[(manifest.parent/r['file'],r['bytes'],r['sha256'],r['file'])
                for r in csv.DictReader(f) if r['file'].startswith('detail/') and
                r['file'].endswith('.json') and int(r['bytes'])<=SIZE]
    print('reading',tag,len(inputs),flush=True)
    records=[]
    with ThreadPoolExecutor(max_workers=workers)as pool:
        for offset in range(0,len(inputs),1024):
            records.extend(r for r in pool.map(analysis,inputs[offset:offset+1024])if r is not None)
    data=dict(manifest=digest,source=sha(Path(__file__)),tag=tag,checked=len(inputs),leaf=records)
    assert sha(manifest)==digest
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(data,sort_keys=True)+'\n')
    tmp.replace(path)
    return data


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache-only',action='store_true')
    p.add_argument('--full',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--workers',type=int,default=2,choices=(1,2,3,4))
    opt=p.parse_args()
    cache=CACHE.parent/'cpu'
    cache.mkdir(exist_ok=True,parents=True)
    packets=sorted(PACKETS.glob('*/manifest.csv'),key=lambda x:x.parent.name)
    all_records=[part(path,cache,opt.workers,opt.full)for path in packets]
    if opt.cache_only:
        print('cached',len(all_records),sum(len(r['leaf'])for r in all_records))
        return
    assert len(all_records)==101
    seen=set()
    totals=[]
    for item in all_records:
        group=defaultdict(list)
        for rel,name,seconds,key in item['leaf']:
            if key in seen:continue
            seen.add(key)
            group[name].append((rel,seconds,key))
        for name,items in sorted(group.items()):
            sig=hashlib.sha256(''.join(rel+' '+key+'\n' for rel,_,key in items).encode()).hexdigest()
            total=math.fsum(s for _,s,_ in items)
            totals.append(dict(packet=item['tag'],field=name,count=len(items),cpu_seconds=total,
                               cpu_hours=total/3600,members_sha256=sig,example=items[0][0]))
    table(OV/'resources/cpu_samples.csv',totals,opt.verify)
    print('snapshot',len(seen),len({r['packet']for r in totals}),math.fsum(r['cpu_hours']for r in totals))


if __name__=='__main__':
    main()
