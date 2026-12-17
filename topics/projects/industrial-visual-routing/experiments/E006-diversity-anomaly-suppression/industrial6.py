"""Frozen expert run, one CPU process per shard; no reference or test peeking in the adapter."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import functools
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import time

import numpy as np

from common6 import (DS, R, ROOT, HERE, DIRECT, EXTERNAL, allocate, cohort, digest, grouped,
                     hashfile, keyset, load, plan_check, put, require, run_dir)
from expert_maps import selection_maps, mean_top_one_percent
from expert_assets import fingerprint

ASSETS = R/'expert'


def tag(ds, phase):
    return 'expert-smoke' if phase=='smoke' else f'expert-{phase}-{ds}'


def image(s):
    return dict(id=s['id'], path=s['image_path'], sha256=s['sha256'], pixel_sha=s['pixel_sha'])


def same_image(row, s):
    require(all(row[k]==s[k] for k in ('id','sha256','pixel_sha','size'))
            and Path(row['path']).samefile(s['image_path']), 'unmatched expert image')


def read_arrays(path, hashed, scores, full=True):
    require(hashfile(path)==hashed, 'expert map mismatch')
    with np.load(path, allow_pickle=False) as arrays:
        if full:
            pc, dino = arrays['pc_neighbors'], arrays['dino_raw']
            require(pc.shape==(28,28,5) and dino.shape==(48,48)
                    and scores['PatchCore224']==float(pc[:,:,0].max())
                    and scores['AnomalyDINO672']==mean_top_one_percent(dino), 'expert scoring')
            rebuilt = selection_maps(dino,pc)
            require(all(np.array_equal(arrays[k],v) for k,v in rebuilt.items()), 'expert routing drift')
        orders = {a:arrays[a.lower()+'_order'].astype(np.int64) for a in EXTERNAL}
        vectors = {a:arrays[a.lower()+'_heatmap'].reshape(-1) for a in EXTERNAL}
    return orders,vectors


def validate(source, ds, phase, product, refs, query, run, protocol=None):
    file = source/'manifest.json'
    report = load(file)
    require(report['run_id']==run and report['dataset']==ds and report['phase']==phase
            and report['product']==product and report['protocol_sha256']==fingerprint(report['protocol'])
            and (not protocol or report['protocol_sha256']==protocol)
            and report['input']['sha256']==hashfile(report['input']['path']), 'wrong expert manifest')
    for row,s in zip(report['references'],refs,strict=True):
        same_image(row,s)
    bank = report['bank']
    require(hashfile(bank['path'])==bank['sha256'] and bank['binding']['references']==
            [{k:s[k] for k in ('id','sha256','pixel_sha')} for s in refs]
            and bank['binding']['protocol_sha256']==report['protocol_sha256']
            and bank['shapes']=={'dino':[2304*len(refs),384],'patchcore':[784*len(refs)//10,1024]},
            'wrong expert bank')
    records = {}
    for index,(row,s) in enumerate(zip(report['queries'], query, strict=True)):
        same_image(row,s)
        path = source/row['npz']['path']
        require(path.stat().st_size==row['npz']['bytes'] and set(row['scores'])==set(DIRECT),
                'expert score schema')
        read_arrays(path,row['npz']['sha256'],row['scores'])
        records[s['id']] = dict(path=str(path), sha256=row['npz']['sha256'],scores=row['scores'],
                                 index=index, source=run, bank=bank['sha256'], image=s['sha256'],
                                 product=product, timings=row['timings_s'])
    return dict(records=records,manifest=str(file),sha256=hashfile(file),
                protocol=report['protocol_sha256'],bank=bank['sha256'],product=product,
                src=run,dataset=ds,phase=phase,keys=keyset(query))


def accept_smoke(attempt):
    folder=run_dir('expert-smoke')
    root=folder/attempt
    report=load(root/'out/manifest.json')
    reg=report['upstream_regression']
    check=root/'out'/reg['path']
    require(hashfile(check)==reg['sha256'] and load(check)['passed']
            and (root/'rc').read_text().strip()=='0','expert regression did not pass')
    hashes=report['protocol']['adapter_sha256'].copy()
    hashes['experts/assets.json']=hashfile(root/'source/experts/assets.json')
    require(all(hashfile(HERE/k)==h==hashfile(root/'source'/k) for k,h in hashes.items()),
            'expert code changed after pilot')
    b,q=cohort('KSDD2','smoke')
    checked=validate(root/'out','KSDD2','smoke','surface',b['surface'],q,folder.name)
    # Reuse the exact accepted library bytes; independently re-check every index on reopening.
    old=Path(report['bank']['path']).parent
    new=ASSETS/'banks/formal/KSDD2/surface'
    new.mkdir(exist_ok=True,parents=True)
    for f in old.iterdir():
        if not (new/f.name).exists():
            os.link(f,new/f.name)
        require((new/f.name).samefile(f),'bank alias drift')
    put(folder/'accepted.json',dict(checked,hashes=hashes,attempt=attempt,regression=reg,
                                   count=len(q),keys=keyset(q),base=plan_check()),pretty=True)
    print('sealed expert smoke',folder.name,checked['protocol'],flush=True)


def boundary(ds,phase):
    if phase!='test':
        return None
    folder = run_dir('cal-'+ds)
    gate=load(folder/'accepted.json')
    require(gate['cuts_sha256']==hashfile(folder/'cuts.json')
            and not (folder/'cuts.json').stat().st_mode & 0o222
            and gate['dataset']==ds and gate['phase']=='cal', 'unsealed calibration')
    return gate['cuts_sha256']


def command(root, folder, ds, phase, input_path, out):
    cmd = [os.environ['PY'],'-B','-u',str(root/'source/expert.py'),'--assets',str(ASSETS),
           '--dataset',ds,'--phase',phase,'--manifest',str(input_path),'--output-dir',str(out),
           '--device','cpu','--threads','4','--run-id',folder.name]
    env=dict(PYTHONPATH=str(ASSETS/'isolated'), CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1',
             PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
             OPENBLAS_NUM_THREADS='4', MPLBACKEND='Agg', MPLCONFIGDIR=str(ASSETS/'mpl'),
             TMPDIR=str(ASSETS/'tmp'), XFORMERS_DISABLED='1')
    return cmd, env


def execute(item):
    folder,ds,phase,product,id_,ref,q,smoke=item
    job=folder/'jobs'/id_
    job.mkdir(exist_ok=True,parents=True)
    manifest=dict(dataset=ds,phase=phase,product=product,references=list(map(image,ref)),
                  queries=list(map(image,q)))
    if (job/'accepted.json').exists():
        info=load(job/'accepted.json')
        require(load(job/'input.json')==manifest and hashfile(info['manifest'])==info['sha256']
                and info['protocol']==smoke['protocol'] and info['keys']==keyset(q),'stale expert shard')
        return info
    if not (job/'input.json').exists():
        put(job/'input.json',manifest)
    require(load(job/'input.json')==manifest,'expert restart input mismatch')
    source=run_dir('expert-smoke')/smoke['attempt']
    for n in range(2):
        attempt=job/f"attempt-{len(list(job.glob('attempt-*')))+1:03d}"
        attempt.mkdir()
        cmd,env=command(source,folder,ds,phase,job/'input.json',attempt/'out')
        require(boundary(ds,phase)==load(folder/'config.json')['scope']['cuts'],'test gate')
        put(attempt/'launch.json',dict(cmd=cmd,env=env,start=time.time(),cwd=str(ROOT)))
        print('begin',time.time(),ds,phase,id_,len(q),attempt.name,flush=True)
        with (attempt/'worker.log').open('xb') as log:
            code=subprocess.call(cmd,env={**os.environ,**env},cwd=ROOT,
                                 stdout=log,stderr=subprocess.STDOUT)
        put(attempt/'exit.json',dict(end=time.time(),rc=code))
        if code==0:
            break
        print('expert failed',code,str(attempt),flush=True)
    require(code==0, f'expert attempts failed: {job}')
    result=validate(attempt/'out',ds,phase,product,ref,q,folder.name,smoke['protocol'])
    put(job/'accepted.json',result)
    print('complete',time.time(),ds,phase,id_,len(q),flush=True)
    return result


def stage(ds, phase, workers, chunk):
    smoke=load(run_dir('expert-smoke')/'accepted.json')
    src=run_dir('expert-smoke')/smoke['attempt']/'source'
    require(all(hashfile(src/k)==h==hashfile(HERE/k) for k,h in smoke['hashes'].items()),
            'expert source drift')
    require((run_dir('inputs')/'accepted.json').is_file(), 'RGB verification')
    cuts = boundary(ds,phase)
    refs,q=cohort(ds,phase)
    prior=run_dir('expert-smoke' if phase=='dev' else
                  ('expert-dev-KSDD2' if phase=='cal' else tag(ds,'cal')))
    parents=[prior.name]
    if phase=='test':
        parents.append(run_dir('cal-'+ds).name)
    require((prior/'accepted.json').exists(), 'previous expert stage missing')
    folder=allocate(tag(ds,phase),parents,dataset=ds,phase=phase,cuts=cuts,
                    expert=smoke['protocol'],inputs=keyset(q),threads=4,chunk=chunk,
                    runner=hashfile(__file__),base=plan_check())
    if (folder/'accepted.json').exists():
        return
    start=time.time()
    existing=smoke['records'].copy() if phase=='dev' else {}
    jobs=[]
    cats=grouped([s for s in q if s['id'] not in existing])
    for cat,rows in cats.items():
        n=math.ceil(len(rows)/chunk)
        for j in range(n):
            group=rows[len(rows)*j//n:len(rows)*(j+1)//n]
            jobs.append((folder,ds,phase,cat,f'{cat}-{j:03}',refs[cat],group,smoke))
    # Largest first with the first shard of each product prioritized for bank construction.
    jobs.sort(key=lambda item:(int(item[4][-3:]),-len(item[6]),item[3]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(execute,jobs))
    report={}
    banks={}
    for shard in results:
        bank=banks.setdefault(shard['product'],shard['bank'])
        require(bank==shard['bank'] and not set(existing).intersection(shard['records']),
                'expert bank drift or duplicated query')
        existing.update(shard['records'])
        report[shard['manifest']]=shard['sha256']
    require(set(existing)=={s['id'] for s in q} and len(q)==len(existing)
            and all(v['bank']==banks[v['product']] for v in existing.values()),
            'expert stage coverage')
    if phase=='test':
        require(banks==load(prior/'accepted.json')['banks'], 'test bank drift')
    if ds=='KSDD2':
        require(banks['surface']==smoke['bank'], 'smoke to formal drift')
    index=dict(dataset=ds,phase=phase,cuts=cuts,start=start,end=time.time(),records=existing,
               protocol=smoke['protocol'],manifests=report,banks=banks,count=len(q),keys=keyset(q))
    put(folder/'accepted.json',index)
    print('expert stage sealed',ds,phase,len(q),time.time()-start,flush=True)


@functools.lru_cache(maxsize=10)
def index(ds,phase):
    return load(run_dir(tag(ds,phase))/'accepted.json')


def lookup(sample, phase):
    item=index(sample['source'],phase)['records'][sample['id']]
    require(item['image']==sample['sha256'] and item['product']==sample['category'],
            'different expert query')
    orders,vectors=read_arrays(item['path'],item['sha256'],item['scores'],full=False)
    return orders, vectors, item


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['smoke','pretest','test'])
    parser.add_argument('--dataset',choices=DS)
    parser.add_argument('--attempt',default='attempt-001')
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.phase=='smoke':
        accept_smoke(args.attempt)
    elif args.phase=='pretest':
        stage('KSDD2','dev',args.workers,80)
        for dataset in DS:
            stage(dataset,'cal',args.workers,120)
    else:
        require(args.dataset in DS, 'one calibrated dataset at a time')
        stage(args.dataset,'test',args.workers,100)

