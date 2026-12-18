"""Bounded replay of unseen P19 development rows, only during the final CPU acceptance."""
from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import shutil
import time

import fleet6
from context import AUTH,END,ROOT,setup
from common6 import load,run_dir,require,put,hashfile,digest

SCOPE=ROOT/'spatial_coverage'
FLEET=SCOPE/'fleet'
DEST=ROOT/'operations'/'replay-p19tail'
OLD=('p19n','p19n2','p19m')


def plan_rows():
    setup('spatial_coverage')
    from extension.spatial_coverage.wc_session import plan
    from extension.spatial_coverage.wc_accept import load_index
    stamp=plan.check()
    directory=run_dir('coverage-dev')
    jobs=load(directory/'jobs.json')
    receipt=load(directory/'accepted.json')
    index=load_index('dev','KSDD2')
    require(receipt['experiment']==stamp and receipt['jobs_sha256']==hashfile(directory/'jobs.json')
        and receipt['index_sha256']==hashfile(directory/'index.json'),'original source')
    original={}
    for key in sorted(jobs):
        for sample in plan.check_job(jobs[key],key,stamp):
            require(sample['id'] not in original,'duplicate dev row')
            original[sample['id']]=sample
    previous={}
    for name in OLD:
        for path in sorted((ROOT/'operations'/('replay-'+name)).glob('*/[0-9]??.json')):
            row=load(path)
            require(row['sample'] in original and row['sample']not in previous and
                    row['original']==index[row['sample']]['sha']and row['arms']==60,'old check')
            previous[row['sample']]=hashfile(path)
    todo=sorted(set(original)-set(previous),key=lambda sid:(digest([stamp,sid]),sid))
    require(len(original)==615 and len(previous)==167 and len(todo)==448,'complement')
    return stamp,index,original,todo,digest(previous)


def sign():
    stamp,index,original,todo,prior=plan_rows()
    data=dict(experiment=stamp,authorization=AUTH,source=hashfile(__file__),
          origin=hashfile(run_dir('coverage-dev')/'accepted.json'),prior=prior,
          rows=[todo[g::8]for g in range(8)])
    path=DEST/'design.json'
    if not path.exists():
        put(path,data)
    require(data==load(path),'row assignment changed')
    print('P19 complement',stamp,len(todo),hashfile(path),flush=True)


def stopped():
    return ((SCOPE/'finish-01.rc').is_file() or (SCOPE/'accept-test-KSDD2-01.rc').is_file()
           or any((FLEET/'control'/k).exists()for k in ('pause','stop'))
           or time.time()>END-200 or shutil.disk_usage(ROOT).free<=10*2**30)


def ready():
    return (not any((FLEET/'pending').glob('*.json')) and
         len(list((FLEET/'completed').glob('08-coverage-test-KSDD2-*.json')))>=24 and
         time.time()-(FLEET/'control'/'current-heartbeat').stat().st_mtime<15)


def owner(g):
    """Wait for this card only. Errors or a successor's launch stop further work."""
    path=DEST/'design.json'
    meta=load(path)
    require(meta['source']==hashfile(__file__)and meta['authorization']==AUTH and g in range(8),'scope')
    print('waiting for final accepted GPU work',g,flush=True)
    while not stopped()and not ready():
        time.sleep(2.)
    if stopped():
        return
    start_check=time.time()
    with (ROOT/'fleet/control'/f'gpu-{g}.lock').open('a')as lock:
        while not stopped()and ready():
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(.65)
                continue
            break
        else:
            return
        d=fleet6.devices()[g]
        require(d['uuid']==load(FLEET/'inventory.json')[str(g)]['uuid'],'device changed')
        if not fleet6.is_free(d):
            print('device already occupied, yielding',g,d,flush=True)
            return
        if stopped() or not ready():
            return
        start=time.time()
        target=DEST/str(g)
        target.mkdir(exist_ok=False)
        os.environ['CUDA_VISIBLE_DEVICES']=d['uuid']
        put(target/'start.json',dict(physical=g,start=start,state=d,authorization=AUTH,source=hashfile(__file__),
                                     design=hashfile(path),eligible=start_check,limit=len(meta['rows'][g])))
        done=0
        success=False
        reason='exception'
        try:
            stamp,index,original,todo,prior=plan_rows()
            require(prior==meta['prior'] and stamp==meta['experiment'] and todo[g::8]==meta['rows'][g],
                    'changed dev rows')
            from extension.spatial_coverage.wc_session import Coverage,torch,read_row,validate_replay
            device=fleet6.devices()[g]
            if device['uuid']!=d['uuid'] or not fleet6.is_free(device) or not ready() or stopped():
                success=True
                reason='released-before-load'
                return
            engine=Coverage(stamp)
            bank=engine.load_bank('KSDD2','surface')
            engine.engine.bank=None
            print('loaded',g,time.time()-start,flush=True)
            with torch.inference_mode():
                for key in meta['rows'][g]:
                    if stopped()or not ready():
                        reason='handoff'
                        break
                    if set(fleet6.devices()[g]['pids'])!={os.getpid()}:
                        reason='other process'
                        break
                    before=read_row(index[key])
                    trial=engine.score(original[key],bank,'dev',None)
                    require(trial['mapping']==before['mapping']and trial['gram']==before['gram']and
                         digest(trial['diagnostics'])==digest(before['diagnostics'])and
                         len(trial['outputs'])==60 and set(trial['outputs'])==set(before['outputs']),'selection replay')
                    for arm,val in trial['outputs'].items():
                        validate_replay(val,before['outputs'][arm],arm)
                    put(target/f'{done:03}.json',dict(sample=key,original=index[key]['sha'],arms=60,
                             responses=digest(trial['outputs']),gpu=before['physical']))
                    done+=1
                    print('rechecked',done,g,time.time()-start,flush=True)
                else:
                    reason='complete'
            torch.cuda.synchronize()
            success=True
        finally:
            put(target/'end.json',dict(physical=g,start=start,end=time.time(),success=success,
                                       completed=done,reason=reason))
            print('released',g,done,reason,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=['sign',*map(str,range(8))])
    args=ap.parse_args()
    sign() if args.action=='sign' else owner(int(args.action))
