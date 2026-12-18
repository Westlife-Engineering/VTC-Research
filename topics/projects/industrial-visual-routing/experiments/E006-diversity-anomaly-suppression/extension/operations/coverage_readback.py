"""One independent device readback of previously accepted KSDD2 development responses."""
from pathlib import Path
import os
import fcntl
import sys
import time
import shutil
import traceback
import fleet6
from context import AUTH,END,ROOT,setup,session
from common6 import load,run_dir,require,put,hashfile,digest


def read(g,serial,batch,limit):
    start=time.time()
    target=ROOT/'operations'/('replay-'+serial)/str(g)
    target.mkdir(exist_ok=False,parents=True)
    with (ROOT/'fleet/control'/f'gpu-{g}.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d=fleet6.devices()[g]
        require(fleet6.is_free(d)and time.time()<END-200 and shutil.disk_usage(ROOT).free>10*2**30,'not free')
        os.environ['CUDA_VISIBLE_DEVICES']=d['uuid']
        put(target/'start.json',dict(physical=g,start=start,state=d,authorization=AUTH,
                    source=hashfile(__file__),batch=batch,limit=limit))
        success=False
        n=0
        try:
            setup('spatial_coverage')
            from extension.spatial_coverage.wc_session import Coverage,torch,plan,read_row,validate_replay
            from extension.spatial_coverage.wc_accept import load_index
            root=run_dir('coverage-dev')
            index=load_index('dev','KSDD2')
            jobs=load(root/'jobs.json')
            k=sorted(jobs)[batch]
            job=jobs[k]
            rows=plan.check_job(job,k,plan.check())
            device=fleet6.devices()[g]
            require(device['uuid']==d['uuid'] and fleet6.is_free(device),'GPU in use')
            engine=Coverage(job['experiment'])
            bank=engine.load_bank('KSDD2','surface')
            engine.engine.bank=None
            print('loaded',g,time.time()-start,flush=True)
            with torch.inference_mode():
                for u in rows[:limit]:
                    require(set(fleet6.devices()[g]['pids'])=={os.getpid()},'device changed')
                    before=read_row(index[u['id']])
                    trial=engine.score(u,bank,'dev',None)
                    require(trial['mapping']==before['mapping']and trial['gram']==before['gram'] and
                            digest(trial['diagnostics'])==digest(before['diagnostics']),
                               'dev positions or selectors')
                    for arm,val in trial['outputs'].items():
                        validate_replay(val,before['outputs'][arm],arm)
                    put(target/f'{n:03}.json',dict(sample=u['id'],original=index[u['id']]['sha'],
                       arms=len(trial['outputs']),responses=digest(trial['outputs']),gpu=before['physical']))
                    n+=1
                    print('rechecked',n,g,u['id'],time.time()-start,flush=True)
            torch.cuda.synchronize()
            success=n==limit
            require(success,'readback incomplete')
        finally:
            put(target/'end.json',dict(physical=g,start=start,end=time.time(),success=success,completed=n))


if __name__=='__main__':
    read(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
