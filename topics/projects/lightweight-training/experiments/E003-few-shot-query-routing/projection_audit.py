"""Check R4 on all dev1 workpieces from GPU scores, independently of CPU recomputation."""
import argparse
from pathlib import Path
import numpy as np

import engine as e
import quality as q
import direction_signal as ds
from run_record import store


def select(scores,k):
    e.check(scores.ndim==1 and np.isfinite(scores).all() and 0<k<=len(scores),'score map')
    return np.sort(np.argsort(-scores, kind='stable')[:k]).tolist()


def check_one(a,b,free,projected,k,indices):
    e.check(a.shape==b.shape==free.shape==projected.shape,'score length')
    chosen=select(free,k)
    e.check(chosen==indices[0] and select(projected,k)==indices[1],'selection not reproducible')
    lo,hi=np.minimum(a,b),np.maximum(a,b)
    target=lo.copy()
    target[chosen]=hi[chosen]
    best=select(target,k)
    n=len(set(chosen)-set(best))
    return dict(exchanges=n, changed=int(n>0), projected_index_drift=int(best!=indices[1]),
                gap=float(np.max(np.abs(target-projected))),outside=int(((free<lo)|(free>hi)).sum()))


def verify(roots, out):
    arms=set()
    for k in (16,64):
        for family in ('wide','r2'):
            arms.update(f'k{k}.'+tag for tag in (family+'_a',family+'_b','r4_'+family,'r4_'+family+'_project'))
    p=q.collect(roots,arms)
    e.check((p.split,p.batch,p.seed,p.reorder)==('dev1',3,42,False),'condition')
    maps=ds.gpu_maps(p,arms)
    totals=[]
    for k in (16,64):
        for family in ('wide','r2'):
            tag=f'k{k}.'
            src=tag+family
            fit=tag+'r4_'+family
            cols=[src+'_a',src+'_b',fit,fit+'_project']
            e.check([p.specs[n]['which'] for n in cols]==['A','B','AB','AB'],'wrong references')
            e.check(len({p.specs[n]['model']['weights']['sha256'] for n in cols})==1,'different adapter')
            data=[]
            for r in p.rows:
                g=r['group_id']
                idx=[p.layout[n][g]['idx'] for n in cols]
                values=[maps[n,g] for n in cols]
                e.check(all(select(v,k)==w for v,w in zip(values,idx,strict=True)), 'GPU raw map drift')
                data.append(dict(stratum=r['visibility'],**check_one(*values,k,idx[2:])))
            for sub in ('all','visible','normal','invisible'):
                part=[r for r in data if sub=='all' or r['stratum']==sub]
                totals.append(dict(k=k,mode=family,stratum=sub,objects=len(part),
                    max_abs_error=max(x['gap'] for x in part),
                    **{key:sum(r[key] for r in part) for key in ('projected_index_drift','changed','exchanges','outside')}))
    e.check(not any(x['projected_index_drift'] for x in totals),'independent GPU projection indices disagree')
    out.mkdir(parents=True,exist_ok=False)
    q.csv_table(out/'projection.csv',totals)
    store(out/'source.json',dict(files={s.name:e.digest(s) for s in map(Path,(__file__,q.__file__,ds.__file__))},
        parents=p.sources, outputs={'projection.csv':e.digest(out/'projection.csv')}))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('roots',type=Path,nargs='+')
    args=cli.parse_args()
    verify(args.roots,args.out)
