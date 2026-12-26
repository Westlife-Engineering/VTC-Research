"""Checks used at each quality boundary, separate from the blind services."""
from collections import Counter
import json
import math
import sys
import zlib
import numpy as np
from .provenance import (ROOT, ARMS, BASE, sha, read, write, digest, new_id, capture,
                         t0, elapsed, checked)
from .dispatch import STAGES, META, TASKS, gate, job_data, completed, active
from .catalog import invariants, suite, timing_suite, diagnostics
from .pixels import sealed_predictions
from .windows import ALL, PRIMARY, from_counts, grid


def threshold(scores):
    count=len(scores)
    if count < 19:
        return None
    assert np.isfinite(scores).all()
    return float(sorted(scores)[(95*(count+1)+99)//100-1])


def replay_counts(f,prediction,w,h,uid,variants):
    start,size=prediction['integrals']
    f.seek(start)
    packed=np.frombuffer(zlib.decompress(f.read(size)),dtype='i4')
    hot=list(dict.fromkeys(k for area,k in variants))
    at=4*len(hot)
    meta=packed[:at].reshape(-1,4)
    assert not meta[:,3].any()
    assert prediction['empty']==bool(meta[0,2])
    result=[]
    for area,k in variants:
        gt,eq=map(int,meta[hot.index(k),:2])
        end=at+2*len(grid(w,h,area)[0])
        counts=packed[at:end].reshape(-1,2)
        result.append([area,k,*from_counts(uid,w,h,area,k,gt,eq,counts)])
        at=end
    assert result==prediction['windows'] and at==packed.size


def plans(stage,kind):
    sources=['P2a','P2b'] if stage=='P2b' else [stage]
    for s in sources:
        for j in read(STAGES/s/(kind+'-plan.json')):
            j['request']=read(active(j)/'request.json')
            assert digest([kind,j['request']])==j['task']
            assert completed(j)
            yield j


def verify(stage,all_integrals=False):
    clock=t0()
    lock=gate(stage)
    expected={}
    cfg=read(META/'inputs.json')['stages'][stage]
    protocol=digest(invariants())
    for cat,scope in cfg.items():
        for arm in ARMS:
            for role in (['main','ref2','ref3']+(['M'] if arm!='M' else []) if stage=='P2b' else ['main']):
                for m in suite(stage,arm,role,lock):
                    expected[(cat,arm,role,m)]=set(scope['queries'])
    source_pool='confirm' if stage=='P3' else 'dev'
    pixels=read(META/(source_pool+'-pixels.json'))
    assert digest(pixels)==read(META/(source_pool+'-verified.json'))['decoded']
    observed=set()
    tests=None
    tasks={}
    counts=Counter()
    calib={c:{a:{} for a in ARMS} for c in cfg}
    for job in plans(stage,'quality'):
        path=active(job)
        tasks[job['task']]=sha(task_receipt(job))
        if job['smoke']:
            tests=read(path/'smoke.json')
            continue
        req,preds=sealed_predictions(path)
        assert req['protocol']==protocol
        c,a,r=job['cat'],job['arm'],job['ref']
        scope=cfg[c]
        assert req==job_data(stage,'quality',c,a,r,job['methods'],scope,pixels,protocol,None)
        assert req['arm']==a and req['native']==[scope['width'],scope['height']]
        assert job['methods']==req['methods']
        if any(m.startswith('R') for m in job['methods']):
            assert req['reference']['uid']==scope['refs'][r if r in ('ref2','ref3') else 'ref']
        assert [p['uid'] for p in req['support']]==([] if stage=='P1' else scope['cal'])
        assert [p['uid'] for p in req['queries']]==scope['queries']
        p=read(path/'pixel.json')
        assert p['seal']==sha(path/'seal.json') and set(p['ap'])==set(job['methods'])
        assert p['positive']>0 and p['n']==len(scope['queries']) and p['pixels']==p['n']*math.prod(req['native'])
        support=preds[:len(req['support'])]
        queries=preds[len(support):]
        for method in req['methods']:
            key=(c,a,r,method)
            assert key in expected and key not in observed
            assert expected[key]==set(row['uid'] for row in queries)
            observed.add(key)
            assert 0<=p['ap'][method]<=1
            if method in BASE:
                counts['base_queries']+=len(queries)
            counts['method_queries']+=len(queries)
            counts['method_support']+=len(support)
            if stage!='P1' and r=='main':
                calib[c][a][method]=threshold([row['scores'][method] for row in support])
        with (path/'grid.z').open('rb') as source:
            for i,row in enumerate(queries):
                assert set(row['methods'])==set(req['methods'])
                if stage=='P1':
                    assert row['meta']['repeat_exact']==len(req['methods'])
                assert set(row['channels'])==(set(diagnostics(req['methods'])) if req['detailed'] else set())
                for m,entry in row['methods'].items():
                    assert np.isfinite(entry['score']) and entry['score']>=0
                    variants=ALL if req['detailed'] and m in BASE else PRIMARY
                    assert [(v[0],v[1]) for v in entry['windows']]==list(variants)
                    for _,_,x,y,u,v,s,*extra in entry['windows']:
                        assert min(x,y,u,v)>=0 and max(x,u)+s<=scope['width'] and max(y,v)+s<=scope['height']
                        assert abs(x-u)>=s or abs(y-v)>=s
                        counts['window_pairs']+=1
                    if all_integrals or i in (0,len(queries)-1):
                        replay_counts(source,entry,*req['native'],row['uid'],variants)
                        counts['window_pairs_replayed']+=len(variants)
    assert set(expected)==observed
    counts['panels']=len(observed)
    run=dict(protocol=protocol,stage=stage,tasks=tasks,counts=dict(counts),time=elapsed(clock),
             command=sys.argv,query_images=sum(len(s['queries']) for s in cfg.values()))
    if stage=='P1':
        assert tests and counts['base_queries']==768
        run.update(synthetic=tests,status='passed',source=capture(new_id()))
        write(STAGES/stage/'accepted.json',run)
    else:
        for c,d in calib.items():
            for a,result in d.items():
                assert set(result)==set(suite(stage,a,'main',lock))
        write(STAGES/stage/'thresholds.json',calib)
        run.update(thresholds=sha(STAGES/stage/'thresholds.json'))
    write(STAGES/stage/'quality-verified.json',run)
    print(stage,'quality verified',run['counts'],run['time'],flush=True)


def task_receipt(job):
    return TASKS/job['task']/'accepted.json'


if __name__=='__main__':
    verify(sys.argv[1], '--full' in sys.argv)
