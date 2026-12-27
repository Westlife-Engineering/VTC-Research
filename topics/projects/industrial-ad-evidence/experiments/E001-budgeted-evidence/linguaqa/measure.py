"""NS01. Compare joint hits, language agreement and compression transitions."""
from collections import Counter
import numpy as np
from fruitqa.design import parse,targets,RECORD,NUMERIC
from fruitqa.score import gap,permutation
from linguaqa.design import KEYS,SOURCES,ARMS

METHODS=(*ARMS,'blind')
TASKS=dict(singles=NUMERIC[:2],ordered=RECORD,total=('total',),record=('both',),reverse=('reverse',))
EDGES=(('EA','ZA'),('EB','ZB'),('EA','EB'),('ZA','ZB'))

def readout(k,s):
    v=s.strip()
    if v.endswith('。'):v=v[:-1]+'.'
    return parse(k,v)

def parse_rows(a):
    assert len(a)==5
    return {k:readout(k,r['raw']) for k,r in zip(KEYS,a,strict=True)}

def vector(data,s,method,keys):
    return [tuple(r['out'][s][method][k] for k in keys) for r in data]

def correct(data,s,method,keys):
    return np.array([int(all(r['out'][s][method][k]==r['truth'][k] for k in keys)) for r in data])

def combine(a):
    if not all(a):return None
    return tuple(int(x) for x in a)

def counts(data):
    for s in SOURCES:
        for arm in METHODS:
            outs=[r['out'][s][arm] for r in data]
            cs={k:int(correct(data,s,arm,q).sum()) for k,q in TASKS.items()}
            n,t=[sum(r['out'][s][arm][q]==r['truth'][q] for r in data) for q in NUMERIC[:2]]
            pair=lambda x:tuple(map(int,x.split())) if x else ()
            yield dict(version=s,arm=arm,n=len(data),nectarine=n,tangerine=t,**cs,
                joint=int(correct(data,s,arm,KEYS).sum()),
                order_agree=sum(bool(a['both'] and pair(a['both'])==pair(a['reverse'])[::-1]) for a in outs),
                record_agree=sum(pair(a['both'])==combine([a[k] for k in NUMERIC[:2]]) for a in outs),
                invalid=sum(not a[k] for a in outs for k in KEYS),
                strict=sum(r['raw'][s][arm][k]['raw']==r['truth'][k] for r in data for k in KEYS),
                hits=sum(r['out'][s][arm][k]==r['truth'][k] for r in data for k in KEYS))

def reversal(a,b,x,y):
    # a,b for version 1 and x,y for version 2 are full/mean or mean/restored correctness.
    da,db=b-a,y-x
    joint=(a==1)&(x==1)
    return dict(n=len(a),net1=int(da.sum()),net2=int(db.sum()),net2_minus_net1=int((db-da).sum()),
                changed=int((da!=db).sum()),opposite=int((da*db<0).sum()),
                both_lost=int(((da<0)&(db<0)).sum()),both_gained=int(((da>0)&(db>0)).sum()),
                source_both=int(joint.sum()),lost_first_only=int(((b<y)&joint).sum()),
                lost_second_only=int(((b>y)&joint).sum()))

def edges(data):
    for name,keys in TASKS.items():
        for src,dst in (('full','mean'),('mean','visual'),('mean','post'),('mean','both')):
            for a,b in EDGES:
                vecs=[correct(data,s,m,keys) for s in (a,b) for m in (src,dst)]
                yield dict(task=name,src=src,dst=dst,v1=a,v2=b,
                    kind='translation' if a[0]!=b[0] else 'rewrite',**reversal(*vecs))

def agreement(data):
    for name,keys in TASKS.items():
        for arm in METHODS:
            for a,b in EDGES:
                v=vector(data,a,arm,keys)
                w=vector(data,b,arm,keys)
                x=correct(data,a,arm,keys)
                y=correct(data,b,arm,keys)
                yield dict(task=name,arm=arm,v1=a,v2=b,
                         equal=sum(r==s and all(r) for r,s in zip(v,w,strict=True)),
                         both=int((x*y).sum()),first_only=int((x>y).sum()),second_only=int((x<y).sum()))

def moves(data):
    for task,keys in TASKS.items():
        for s in SOURCES:
            full=correct(data,s,'full',keys)
            mean=correct(data,s,'mean',keys)
            for arm in ('mean','post','visual','both'):
                start=full if arm=='mean' else mean
                end=correct(data,s,arm,keys)
                yield dict(version=s,task=task,arm=arm,base='full' if arm=='mean' else 'mean',
                     kept=int((start*end).sum()),gain=int((start<end).sum()),loss=int((end<start).sum()),
                     restored=int(((full>mean)&(end==1)).sum()),lost_full=int((full>mean).sum()))

def matched(data):
    for task in ('singles','ordered'):
        for s in SOURCES:
            for arm in METHODS:
                summary={}
                for t in (2,3):
                    group=[dict(qty=r['qty'],raw=r['raw'][s]) for r in data if sum(r['qty'])==t]
                    z=gap(group,arm,TASKS[task],t)
                    obs,_,trial=permutation(z,np.array([r['qty'][0] for r in group]))
                    assert len(trial)=={2:4,3:27}[t]
                    summary[t]=(int((trial>0).sum()),int((trial==0).sum()),obs)
                (a,u,x),(b,v,y)=summary.values()
                yield dict(task=task,version=s,arm=arm,n=13,total2=a,ties2=u,total3=b,ties3=v,positive=a+b,
                           tie=u+v,half=(a+b+.5*(u+v))/31,gap2=x,gap3=y,balanced_gap=(x+y)/2)
