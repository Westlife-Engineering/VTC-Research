"""Require all 28 sealed development shards before computing any quality metric."""
from __future__ import annotations
from contextlib import contextmanager
import argparse
import fcntl
import math
import os
import subprocess
import sys
from signalops.audit import replay_packet
from signalops.dispatch import task_dir
from signalops.pixels import sealed_predictions
from signalops.provenance import HERE,new_id,sha,read,write,stamp
from signalops.validate import threshold
from signalops.windows import AREAS
from postmap import runner as service
from .prepare import STUDY,SPECS,snapshot,verify

def collect(j):
    folder = task_dir(j)
    if not (folder/'sealed.json').exists():
        d = folder/new_id()
        write(d/'request.json',j['request'])
        # exec launches a fresh interpreter importing only the anonymous CPU frontend.
        entry = 'from pathlib import Path; from regrid.blind import quality; import sys; quality(Path(sys.argv[1]))'
        with (d/'blind.log').open('xb') as log:
            subprocess.run([sys.executable,'-B','-u','-c',entry,str(d)],check=True,cwd=HERE,
                           env={**os.environ,'CUDA_VISIBLE_DEVICES':''},stdout=log,stderr=subprocess.STDOUT)
        write(folder/'sealed.json',dict(task=j['task'],protocol=j['request']['protocol'],attempt=d.name,
                                        seal=sha(d/'seal.json'),at=stamp()))
    d = service.submitted(j)
    req,rows = sealed_predictions(d)
    nq,nc = len(req['queries']),len(req['support'])
    assert nc>=19 and req==j['request']
    assert all(row['meta']['diagnostics']['valid']>0 for row in rows)
    assert all(len(set(row['scores'].values()))==1 for row in rows[:nc])
    assert all(len({m['score'] for m in row['methods'].values()})==1 for row in rows[nc:])
    for row in rows[nc:]:
        assert set(row['methods'])==set(SPECS)
        for method,r in row['methods'].items():
            assert [(v[0],v[1]) for v in r['windows']]==list(AREAS)
            assert 0<=r['score']<=2 and len(r['map_sha256'])==64
    cuts = {m:threshold([r['scores'][m] for r in rows[:nc]]) for m in SPECS}
    assert all(math.isfinite(x) and 0<=x<=2 for x in cuts.values())
    assert len(set(cuts.values()))==1
    replay = replay_packet(d)
    assert replay['window_pairs']==len(SPECS)*len(AREAS)*nq
    print('sealed',j['cat'],j['arm'],d.name,replay['window_pairs'],flush=True)
    return sha(folder/'sealed.json'),cuts,replay



@contextmanager
def configured():
    settings = dict(STUDY=STUDY,SPECS=SPECS,verify=verify,snapshot=snapshot,collect=collect)
    initial = {k:getattr(service,k) for k in settings}
    try:
        for k,v in settings.items():
            setattr(service,k,v)
        yield service
    finally:
        for k,v in initial.items():
            setattr(service,k,v)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=('quality','pixels','score'))
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    assert 1<=args.workers<=28 and not os.environ.get('CUDA_VISIBLE_DEVICES')
    with (STUDY/'execution.lock').open('a') as mutex,configured() as current:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tasks = current.jobs()
        if args.phase=='score':
            current.score(tasks)
        else:
            dict(quality=current.quality,pixels=current.pixels)[args.phase](tasks,args.workers)
