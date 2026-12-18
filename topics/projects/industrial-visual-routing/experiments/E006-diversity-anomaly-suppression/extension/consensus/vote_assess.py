"""P18d all paths with fixed capacity, common cutoffs and product-level diagnostics."""
import argparse
from collections import defaultdict
from itertools import product
import sys

import numpy as np

from common6 import DS,require
import vote_replay as study
import decision_assessment as stats

p=study.design
NAME='vote-assess-'
DEV=(('VT0787','VT0258'),('VT0713','VT0092'))


def families():
    a=p.PATHS[1:]
    result=dict(development=[(a,b) for a,baseline in DEV for b in (baseline,p.P3,'AP192','AnomalyDINO672')],
        AP192=[(x,'AP192') for x in a],previous=[(x,p.P3) for x in a],
        expert=[(x,'AnomalyDINO672') for x in a],offset=[(x,'ONLY_'+x) for x in a],
        removed=[('REM_'+x,'AP192') for x in a])
    result['same_levels']=[(p.SEEN[s,k,t],p.SEEN[c,k,t])
                    for s,c,k,t in product(p.MULTI,p.SIGNALS,p.L4,p.T)]
    result['vote_vs_pool']=[(p.SEEN[s,k,t],p.SEEN[c,k,t])
                    for s,c,k,t in product(p.MERGED+p.PIVOT,p.POOLED,p.L4,p.T)]
    result['endpoint']=[(p.SEEN[s,'Min4',t],p.SEEN[s,'U4',t])
                    for s,t in product(p.SIGNALS+p.MULTI,p.T)]
    return result


def contrasts():
    # Equal weight for each grid point, not the integral over a nonuniform numerical grid.
    central=[t for t in p.T if 1<=t<=3]
    terms=[]
    compare=[]
    for s in p.MULTI:
        for k in p.L4:
            base=[(p.SEEN[c,k,t],-1/(len(p.SIGNALS)*len(central)))
                  for c,t in product(p.SIGNALS,central)]
            at=[(p.SEEN[s,k,t],1/len(central)) for t in central]+base
            terms.append((s+'_'+k,at))
            compare.append((s+'_'+k,at+[('ONLY_'+a,-v) for a,v in at]))
    return dict(central=terms,content=compare)


def state(lev,positive,k):
    """Class-conditional histograms, ties, vote ordering and number of populated levels."""
    hist=np.stack([np.bincount(lev[positive==label],minlength=k) for label in (0,1)])
    require(hist.shape==(2,k) and hist.sum()==len(lev) and np.all(hist.sum(1)>0),'missing labels')
    n,y=hist
    joint=np.outer(y,n)/float(y.sum()*n.sum())
    auroc=float(np.tril(joint,-1).sum()+.5*np.trace(joint))
    tp=np.cumsum(y[::-1])
    pops=np.cumsum((n+y)[::-1])
    ap=float(np.dot(y[::-1],tp/np.maximum(1,pops))/y.sum())
    probs=hist.sum(0)/hist.sum()
    use=probs>0
    bits=float(-(probs[use]*np.log2(probs[use])).sum())
    return hist,joint,dict(score_auc=auroc,score_ap=ap,ordering_ties=float(np.trace(joint)),
                           bits=bits,populated=int(use.sum()))


def diagnostics(ds,q,x,meta,est):
    maps=study.prior.prior.maps
    z=maps.fields('test',ds,maps.check())[:,study.INDEX]
    out=defaultdict(list)
    for cat in sorted({row['category'] for row in q}):
        idx=np.flatnonzero([row['category']==cat for row in q])
        y=np.asarray([bool(q[i]['gold']) for i in idx])
        normal=study.normal_response(ds,cat)
        book,mu,_,G,*_=p.prior.endpoints(normal)
        levels=p.levels(z[idx],np.asarray(p.T))
        signal={}
        for (s,k),matrix in levels.items():
            for i,t in enumerate(p.T):
                hist,weights,rec=state(matrix[:,i],y,k)
                signal[s,k,t]=(weights,rec)
                counts={label+str(j):int(row[j]) if j<k else 0 for j in range(4)
                        for label,row in zip(('normal','positive'),hist,strict=True)}
                out['levels'].append(dict(dataset=ds,category=cat,signal=s,threshold=t,levels=k,
                                          **rec,**counts))
        for mode in (*p.L4,*p.L2):
            end=book[mode]
            for b,j in enumerate(end):
                out['book'].append(dict(dataset=ds,category=cat,mode=mode,level=b,
                                        formula=p.FORMULA[j],mu=float(mu[j])))
        for s,mode in p.SCHEMES:
            k=p.prior.BINS[mode]
            end=book[mode]
            win=G[np.ix_(end,end)]
            first=p.PATHS.index(p.SEEN[s,mode,p.T[0]])
            got=meta['choices'][idx,first:first+len(p.T)]
            want=p.HOST[end[levels[s,k]]]
            require(np.array_equal(got,want),'incorrect level or endpoint')
            for t in p.T:
                weights,rec=signal[s,k,t]
                predicted=.5+float((weights*win).sum())
                out['response'].append(dict(dataset=ds,category=cat,arm=p.SEEN[s,mode,t],
                    predicted=predicted,distinct_endpoints=len(set(end)),**rec))
    actual=est['auroc'][0]
    by=defaultdict(list)
    for r in out['response']:
        by[r['arm']].append(r)
    for arm in p.PATHS[1:]:
        values=by[arm]
        means={k:float(np.mean([r[k] for r in values]))
               for k in ('predicted','distinct_endpoints','score_auc','score_ap','ordering_ties','bits','populated')}
        auc=actual[p.ARMS.index(arm)]
        out['prediction'].append(dict(dataset=ds,arm=arm,**means,
                observed=auc,residual=auc-means['predicted'],lost=means['score_auc']-auc))
    require(len(by)==1320 and len(out['levels'])==20*len(p.T)*len({r['category'] for r in q}),
            'incomplete ordinal diagnostics')
    return dict(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--mode',choices=('run','tables','audit'),default='run')
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    stats.run(sys.modules[__name__],a.dataset,a.mode,a.workers,a.verify)
