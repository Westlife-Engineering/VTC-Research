"""Read each member of each causal-review manifest. Never rewrite or hard-link the evidence."""
import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import time

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[5] / '.tmp/e006'
PACKETS = ROOT/'tmp/rounds'
CACHE = ROOT/'extension/closeout/evidence'
REVIEW = BASE/'REVIEW.md'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb',buffering=0) as f:
        while chunk := f.read(1024*1024):
            h.update(chunk)
    return h.hexdigest()


def verify_member(item):
    path, size, expected = item
    try:
        if path.stat().st_size != size or sha(path) != expected:
            return str(path.relative_to(PACKETS))
    except OSError as e:
        return str(e)
    return ''


def track(manifest,workers,read_again):
    group = manifest.parent.name
    cache = CACHE / (group+'.json')
    sign = sha(manifest)
    if not read_again and cache.is_file():
        data = json.loads(cache.read_text())
        if data['manifest']==sign and not data['failures']:
            print('already checked',group,flush=True)
            return data
    rows = list(csv.DictReader(manifest.open()))
    typed = [r for r in rows if '/' in r['file']]
    if len({r['file']for r in rows})!=len(rows):
        raise ValueError('duplicate member '+group)
    sigs = []
    for end in ('\n',r'\n'):
        buf = ''.join(r['file']+' '+r['sha256']+end for r in typed)
        sigs.append(hashlib.sha256(buf.encode()).hexdigest())
    files = [(manifest.parent/r['file'],int(r['bytes']),r['sha256'])for r in rows]
    start = time.time()
    size = sum(v[1] for v in files)
    failures = []
    print('reading',group,len(files),size,flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for a in range(0,len(files),512):
            failures.extend(x for x in pool.map(verify_member,files[a:a+512]) if x)
            if a and a%8192==0:
                print('checked',group,a,round(time.time()-start,1),flush=True)
    if sha(manifest)!=sign:
        raise RuntimeError('changed while reading '+group)
    data = dict(packet=group,manifest=sign,files=len(files),bytes=size,
                evidence_files=len(typed),evidence_bytes=sum(int(r['bytes']) for r in typed),
                formats=dict(Counter(Path(r['file']).suffix for r in typed)),digest=sigs[0],
                legacy=sigs[1],failures=failures,seconds=time.time()-start)
    pending = cache.with_suffix('.tmp-'+str(os.getpid()))
    pending.write_text(json.dumps(data,sort_keys=True)+'\n')
    pending.replace(cache)
    print('verified',group,len(files),round(data['seconds'],2),len(failures),failures[:2],flush=True)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--full',action='store_true',help='ignore the checksum receipts and open every file again')
    p.add_argument('--before-final',action='store_true')
    p.add_argument('--only',nargs='+')
    args = p.parse_args()
    if not 1<=args.workers<=4:
        raise ValueError('use 1 to 4 low-priority readers')
    CACHE.mkdir(parents=True,exist_ok=True)
    src = sorted(PACKETS.glob('*/manifest.csv'),key=lambda p:(p.stat().st_size,p.parent.name))
    if args.only:src=[p for p in src if p.parent.name in args.only]
    if not src:raise ValueError('no manifests')
    data=[track(f,args.workers,args.full)for f in src]
    if not args.before_final and not args.only:
        check(data)
    print('total',len(data),sum(r['files']for r in data),sum(r['bytes'] for r in data),
          'failed',sum(len(r['failures'])for r in data),flush=True)
    if any(r['failures']for r in data):
        raise ValueError('hash mismatch in review packets')


def review_rows():
    review=REVIEW.read_text()
    return re.findall(r'^\| \[([^\]]+)\]\(([^)]+)\) \| ([^|]*) \| ([0-9,]+) / ([0-9,]+)[^|]*\| `?([a-f0-9]{16})`? \|',review,re.M)


def check(records):
    headings=review_rows()
    by={x['packet']:x for x in records}
    if len(headings)!=100 or len({r[0]for r in headings})!=100 or len(by)!=101 or 'P46-mapping' not in by:
        raise ValueError('expected 100 reviews plus one P46 supporting index')
    for name,_,_,n,m,s in headings:
        key={'固定公式 155 项':'F155','P8 几何':'P8geo'}.get(name,name)
        row=by[key]
        if (int(n.replace(',',''))!=row['evidence_files'] or
            int(m.replace(',',''))!=row['formats'].get('.csv',0) or
            s!=row['digest'][:16] or row['failures']):
            raise ValueError((key,n,m,s,row))


if __name__=='__main__':
    main()
