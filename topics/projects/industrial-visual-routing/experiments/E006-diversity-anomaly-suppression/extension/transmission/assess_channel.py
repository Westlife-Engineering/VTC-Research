"""P13. Pair each transmission policy with its old hard-switch counterpart."""
import argparse
from itertools import product
import sys
import numpy as np

from common6 import DS, require
import replay_channel as study
import decision_assessment as stats

p=study.design
NAME='channel-assess-'


def families():
    arms=p.PATHS[1:]
    pairs=dict(AP192=[(a,'AP192') for a in arms],expert=[(a,'AnomalyDINO672') for a in arms],
               previous=[(a,p.P3) for a in arms],offset=[(a,'ONLY_'+a) for a in arms],
               removed=[('REM_'+a,'AP192') for a in arms])
    pairs['matched']=[(a,p.SEEN[u,'H',t]) for (u,m,t),a in p.SEEN.items() if m!='H']
    pairs['robust']=[(p.SEEN[u,b,t],p.SEEN[u,a,t]) for u,t in product(p.SIGNALS,p.T)
                     for a,b in [('G','J'),('U4','Min4'),('G','U4')]]
    return pairs


def contrasts():
    avg=[]
    for u in p.SIGNALS:
        for m in p.MODES[1:]:
            grid=[t for t in p.T if 1.<=t<=3.]
            items=[(p.SEEN[u,k,t],w/len(grid)) for t in grid for k,w in [(m,1.),('H',-1.)]]
            avg.append((u+'_'+m,items))
    return dict(average=avg)


def predicted(high,low,G):
    """Apply the empirical normal comparison table to the endpoint frequencies in each class."""
    return .5+np.einsum('ij,ij->i',high@G,low)


def summarize(y,ds,cat):
    names,mu,sd,G,se,S=p.endpoints(y)
    for mode,choice in names.items():
        pairs=[(h,l) for j,h in enumerate(choice) for l in choice[:j]]
        yield dict(dataset=ds,category=cat,mode=mode,n=len(y),
                   endpoints='|'.join(p.FORMULA[j] for j in choice),
                   unique=len(set(choice)),min_G=min(G[i,j] for i,j in pairs),
                   G=G[choice[-1],choice[0]],se=se[choice[-1],choice[0]],
                   S=S[choice[-1],choice[0]],mu_lo=mu[choice[0]],mu_hi=mu[choice[-1]],
                   sd_lo=sd[choice[0]],sd_hi=sd[choice[-1]])


def diagnostics(ds,q,x,meta,est):
    from thresholds import NAMES
    rows=[]
    aggregate=[]
    model=[]
    edges=[]
    for cat in sorted(set(t['category'] for t in q)):
        y=study.normal_response(ds,cat)
        edges.extend(summarize(y,ds,cat))
        G=p.endpoints(y)[3]
        ix=np.flatnonzero([t['category']==cat for t in q])
        pos=np.array([bool(q[i]['gold']) for i in ix])
        table=meta['choices'][ix]
        def histogram(mask):
            return np.column_stack([(table[mask]==k).mean(0) for k in p.HOST])
        prediction=predicted(histogram(pos),histogram(~pos),G)
        require((prediction>=-1.e-12).all() and (prediction<=1.+1.e-12).all(),'invalid prediction')
        model.append(prediction)
        rows.extend(dict(dataset=ds,category=cat,arm=a,predicted=prediction[j])
                    for j,a in enumerate(p.PATHS))
    for j,a in enumerate(p.PATHS):
        truth=est['auroc'][0,p.ARMS.index(a)]
        base=np.mean([r[j] for r in model])
        aggregate.append(dict(dataset=ds,arm=a,actual=truth,predicted=base,residual=truth-base))
    surfaces=[]
    for u,m in product(p.SIGNALS,p.MODES):
        ids=[p.ARMS.index(p.SEEN[u,m,t]) for t in p.T]
        for k in NAMES:
            v=est[k][:,ids]
            require(np.isfinite(v).all(),'invalid draw')
            radius=np.quantile(np.ptp(v[1:]-v[0],axis=1),.95)
            surfaces.append(dict(dataset=ds,signal=u,mode=m,metric=k,radius=radius,
                           peak=v[0].max(),low=v[0].min(),first_peak=p.T[v[0].argmax()]))
    return dict(endpoints=edges,prediction=aggregate,model=rows,surfaces=surfaces)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--mode',choices=('run','tables','audit'),default='run')
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    stats.run(sys.modules[__name__],a.dataset,a.mode,a.workers,a.verify)
