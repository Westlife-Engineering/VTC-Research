"""P11. Evaluate the realized, one-call policies and fixed three-seed averages."""
from collections import defaultdict
import argparse
import sys
import numpy as np

from common6 import DS, require
import replay_matched as study
import decision_assessment as stats

p=study.design
NAME='match-assess-'
OPPOSITE={'high':'low','rise':'fall'}


def parent(a):
    return p.ANCHORS[p.DESIGN[a]['base']]


def flip(a):
    return p.changed(a,direction=OPPOSITE[p.DESIGN[a]['direction']])


def families():
    items=dict(primary=[(a,parent(a)) for a in p.PRIMARY],AP192=[(a,'AP192') for a in p.PATHS],
               expert=[(a,'AnomalyDINO672') for a in p.PATHS],
               previous=[(a,p.P3) for a in p.PATHS if a!=p.P3],
               offset=[(a,'ONLY_'+a) for a in p.PATHS],removed=[('REM_'+a,'AP192') for a in p.PATHS],
               matched=[(a,parent(a)) for a in p.BALANCED],
               residual=[('REM_'+a,('REM_'+parent(a) if parent(a)!='AP192' else 'AP192'))
                         for a in p.BALANCED])
    for a,v in p.DESIGN.items():
        if v['direction'] in OPPOSITE:
            items.setdefault('free_opposed' if v['group']=='free' else 'opposed',[]).append((a,flip(a)))
    return items


def averaged(a,b):
    w=1./len(p.SEEDS)
    return [(p.changed(a,seed=k),w) for k in p.SEEDS]+(
        [(p.changed(b,seed=k),-w) for k in p.SEEDS] if b in p.BALANCED else [(b,-1.)])


def contrasts():
    groups=defaultdict(list)
    for a in p.BALANCED:
        v=p.DESIGN[a]
        if v['seed']!=p.SEEDS[0]:
            continue
        groups['mean_parent'].append((a,averaged(a,parent(a))))
        if v['direction'] in OPPOSITE:
            groups['mean_direction'].append((a,averaged(a,flip(a))))
        if v['group']=='limited':
            groups['mean_cap'].append((a,averaged(a,p.changed(a,cap=1.))))
        if v['group']=='risk':
            baseline=p.changed(a,direction='high' if v['direction']=='rise' else 'low')
            groups['mean_gate'].append((a,averaged(a,baseline)))
    return dict(groups)


def diagnostics(ds,q,x,meta,est):
    n=len(q)
    base=np.array([p.PATHS.index(parent(a)) if parent(a)!='AP192' else -1 for a in p.PATHS])
    orig=np.column_stack((meta['choices'],np.full(n,p.HOST[p.ANCHOR])))
    bias=np.column_stack((meta['shift'],np.zeros(n)))
    change=meta['change']
    obs=meta['shift']-bias[:,base]
    same=meta['choices']==orig[:,base]
    var=meta['variance']
    require(np.max(np.abs(obs[same]))==0. and (var>=0.).all(),'normal-mean diagnostic')
    # Independent recomputation of realized utility from the archived geometry lookup.
    feature=p.u.read('test',ds)
    jx=np.full(len(p.ALL),-1,dtype=int)
    jx[p.HOST]=np.arange(len(p.HOST))
    utilities=np.zeros_like(change)
    for k,op in enumerate(p.OPS):
        cols=[j for j,a in enumerate(p.PATHS) if p.DESIGN[a]['utility']==op]
        utility=feature[:,k,:]
        chosen=jx[meta['choices'][:,cols]]
        before=jx[orig[:,base[cols]]]
        require(min(chosen.min(),before.min())>=0,'utility column')
        utilities[:,cols]=np.take_along_axis(utility,chosen,axis=1)-np.take_along_axis(utility,before,axis=1)
    rows=[dict(dataset=ds,arm=a,reference=parent(a),max_deviation=float(abs(obs[:,j]).max()),
              distinct=len(np.unique(meta['choices'][:,j]))) for j,a in enumerate(p.PATHS)]
    positive=np.asarray([bool(s['gold']) for s in q])
    micro=np.asarray([bool(s.get('micro')) for s in q])
    for label,mask in (('normal',~positive),('defect',positive),('micro',micro)):
        data=dict(n=np.full(len(rows),mask.sum()),same=same[mask].sum(0),mean=obs[mask].mean(0),
              rmse=np.sqrt((obs[mask]**2).mean(0)),predicted_rms=np.sqrt(var[mask].mean(0)),
              expectation=change[mask].mean(0),realized=utilities[mask].mean(0))
        for key,v in data.items():
            for j,r in enumerate(rows):
                r[label+'_'+key]=v[j]
    return dict(balance=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--mode',choices=('run','tables','audit'),default='run')
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    stats.run(sys.modules[__name__],a.dataset,a.mode,a.workers,a.verify)
