"""Full P18 evaluation. Separate product response locations from score interactions."""
import argparse
from itertools import product
import sys
import numpy as np
from common6 import ALL,DS,require
import proxy_replay as study
import decision_assessment as stats

p=study.design
NAME='proxy-assess-'


def families():
    arms=p.PATHS[1:]
    pairs=dict(AP192=[(a,'AP192') for a in arms],expert=[(a,'AnomalyDINO672') for a in arms],
               previous=[(a,p.P3) for a in arms],offset=[(a,'ONLY_'+a) for a in arms],
               removed=[('REM_'+a,'AP192') for a in arms])
    for comp in ('G','H','cross'):
        pairs['against_'+comp]=[(a,p.SEEN[s,comp,q if comp=='cross' else 0.,t])
            for (s,k,q,t),a in p.SEEN.items() if k!=comp and (comp!='cross' or q)]
    pairs['orient']=[(p.SEEN[s,'cross',q,t],p.SEEN[s,'reverse',q,t])
                     for s,q,t in product(p.SIGNALS,p.TAIL,p.T)]
    return pairs


def contrasts():
    grid=[t for t in p.T if 1.<=t<=3.]
    trials=[]
    combos=[]
    for s,k,q in p.GROUPS:
        if not q:
            continue
        ref='reverse' if k=='cross' else 'cross'
        for prefix in ('','REM_'):
            terms=[(prefix+p.SEEN[s,m,q,t],sign/len(grid)) for t in grid for m,sign in [(k,1.),(ref,-1.)]]
            trials.append((f'{prefix}{s}_{k}_{q}',terms))
        if k=='cross':
            for t in grid:
                # Two AP192-anchored rules independently optimize their free endpoints.
                # This compares full systems; the free endpoints need not match.
                combos.append((f'{s}_{q}_{t}',[(p.SEEN[s,m,q,t],sign)
                        for m,sign in [('cross',1.),('high_only',-1.),('low_only',-1.)]]+[('AP192',1.)]))
    return dict(central=trials,combined=combos)


def decompose(y,high,values):
    """Exact positive-negative pair mass, AUROC contribution and concordance."""
    denom=int(y.sum())*int((~y).sum())
    require(denom>0,'empty label')
    out={}
    for a,b in product([False,True],repeat=2):
        plus=values[y&(high==a)]
        minus=np.sort(values[~y&(high==b)])
        pairs=len(plus)*len(minus)
        wins=(np.searchsorted(minus,plus,'left').sum()+np.searchsorted(minus,plus,'right').sum())*.5
        name=('h' if a else 'l')+('h' if b else 'l')
        out[name+'_mass']=pairs/denom
        out[name+'_auc']=wins/pairs if pairs else ''
        out[name+'_wins']=wins/denom
    out['auc']=sum(out[k+'_wins'] for k in ('ll','lh','hl','hh'))
    return out


def diagnostics(ds,q,x,meta,est):
    edges=[]
    scores=[]
    exp=[]
    maps=study.prior.prior.maps
    signal=maps.fields('test',ds,maps.check())[:,study.INDEX]
    for cat in sorted({t['category'] for t in q}):
        idx=np.flatnonzero([row['category']==cat for row in q])
        label=np.array([bool(q[i]['gold']) for i in idx])
        y=study.normal_response(ds,cat)
        z=study.normal_features(ds,cat)
        pairs,table=p.fit(y,z,True)
        reduced=np.stack([p.fit(np.delete(y,i,axis=0),np.delete(z,i,axis=0))[0] for i in range(len(y))])
        stable=reduced==pairs
        pred=[]
        global_gap=p.evidence(y)[1]
        for j,(s,k,tail) in enumerate(p.GROUPS):
            require((s,k,tail)==tuple(table[j][m] for m in ('signal','mode','tail')),'reference order')
            edges.append(dict(dataset=ds,category=cat,**table[j],same_after_omit=int(stable[:,j,:].all(1).sum()),
                    stable_low=int(stable[:,j,0].sum()),stable_high=int(stable[:,j,1].sum())))
            arm=p.SEEN[s,k,tail,2.]
            data=signal[idx,p.SIGNALS.index(s)]
            classified=data[:,None]>=np.array(p.T)
            pos=classified[label].mean(0)
            neg=classified[~label].mean(0)
            l,h=pairs[j]
            value=global_gap[h,l]
            pred.extend((.5+(pos-neg)*value).tolist())
            high=classified[:,p.T.index(2.)]
            require(np.array_equal(p.HOST[np.where(high,h,l)],meta['choices'][idx,p.PATHS.index(arm)]),'replay')
            for kind,prefix in [('actual',''),('only','ONLY_'),('removed','REM_')]:
                vals=x[idx,p.ARMS.index(prefix+arm)]
                scores.append(dict(dataset=ds,category=cat,arm=arm,kind=kind,positive_high=int((label&high).sum()),
                          normal_high=int((~label&high).sum()),**decompose(label,high,vals)))
        exp.append(pred)
    predicted=np.mean(exp,axis=0)
    report=[]
    for j,a in enumerate(p.PATHS[1:]):
        k=p.ARMS.index(a)
        auc=est['auroc'][0,k]
        report.append(dict(dataset=ds,arm=a,predicted=predicted[j],actual=auc,excess=auc-predicted[j]))
    from collections import defaultdict
    checks=defaultdict(list)
    for r in scores:
        prefix={'actual':'','removed':'REM_','only':'ONLY_'}[r['kind']]
        checks[prefix+r['arm']].append(r['auc'])
    require(len(checks)==3*len(p.GROUPS) and all(abs(np.mean(v)-est['auroc'][0,p.ARMS.index(a)])<1.e-12
          for a,v in checks.items()),'AUROC decomposition')
    return dict(endpoints=edges,prediction=report,groups=scores)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--mode',choices=('run','tables','audit'),default='run')
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    stats.run(sys.modules[__name__],a.dataset,a.mode,a.workers,a.verify)
