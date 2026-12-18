"""Matched evaluation of P9b. Preserve masks, saturation and broad surface uncertainty."""
import argparse
from itertools import product
import sys
import numpy as np

from common6 import DS, require
import replay_elastic as study
import decision_assessment as stats

p=study.design
NAME='elastic-assess-'


def families():
    pairs=dict(primary=[(a,'AP192') for a in p.PRIMARY],AP192=[(a,'AP192') for a in p.PATHS],
               expert=[(a,'AnomalyDINO672') for a in p.PATHS],
               previous=[(a,p.P3) for a in p.PATHS if a!=p.P3],
               offset=[(a,'ONLY_'+a) for a in p.PATHS],removed=[('REM_'+a,'AP192') for a in p.PATHS])
    for a,v in p.DESIGN.items():
        if v['width']>0 and v['c'] in (0.,.5) and v['signal'] in p.REF:
            pairs.setdefault('hard',[]).append((a,p.change(a,width=0.)))
        if v['c']!=0. and v['signal'] in p.REF:
            pairs.setdefault('profile',[]).append((a,p.change(a,c=0.)))
    return pairs


def contrasts():
    effects=[]
    averaged=[]
    for u in p.REF:
        for c in (0.,.5):
            for name,lo,hi in [('transition',0.,2.),('gradual',2.,8.)]:
                terms=[]
                for t in p.T:
                    terms.extend([(p.lookup(u,t,hi,c),1./len(p.T)),(p.lookup(u,t,lo,c),-1./len(p.T))])
                averaged.append((f'{u}_{c:g}_{name}',terms))
        for w,t,c in product((0.,8.),(1.,4.),(0.,.5)):
            terms=[(p.lookup(u,t,w,c),1.),(p.lookup(u,t,2.,c),-1.),
                   (p.lookup(u,2.,w,c),-1.),(p.lookup(u,2.,2.,c),1.)]
            effects.append((f'{u}_{w:g}_{t:g}_{c:g}',terms))
    return dict(average=averaged,interactions=effects)


def axis_sets():
    # Each uncertainty family covers all differences within one full two-dimensional slice.
    for key in p.REF:
        for c in (0.,.5):
            yield key,'threshold_width',c,'',[p.lookup(key,t,w,c) for t,w in product(p.T,p.W)]
        for t,w in product((1.,2.,4.),(0.,2.,8.)):
            yield key,'c',t,w,[p.lookup(key,t,w,c) for c in p.C]


def radii(ds,est):
    for key,axis,u,v,names in axis_sets():
        ix=[p.ARMS.index(a) for a in names]
        for metric,draw in est.items():
            values=draw[:,ix]
            err=values[1:]-values[0]
            valid=np.isfinite(err).all(1)
            require(valid.any() and np.isfinite(values[0]).all(),'no estimates')
            r=np.quantile(np.ptp(err[valid],axis=1),.95)
            yield dict(dataset=ds,signal=key,axis=axis,context=u,other=v,metric=metric,
                       n=len(names),radius=r,joint_valid=int(valid.sum()),peak=values[0].max(),
                       low=values[0].min(),first_peak=names[int(values[0].argmax())])


def diagnostics(ds,q,x,meta,est):
    z=study.maps.fields('test',ds,study.maps.check())
    normal=np.asarray([not t['gold'] for t in q])
    micro=np.asarray([bool(t.get('micro')) for t in q])
    rows=[]
    for j,(a,v) in enumerate(p.DESIGN.items()):
        u=z[:,p.m.PATHS.index(v['signal'])]
        f=p.fraction(u,v['threshold'],v['width'])
        d=dict(dataset=ds,arm=a,distinct=len(np.unique(meta['choices'][:,j])),
               exact_threshold=int((u==v['threshold']).sum()),extreme=int((np.abs(u)>1.e6).sum()))
        for label,mask in (('normal',normal),('defect',~normal),('micro',micro)):
            b=f[mask]
            d.update({label+'_low':int((b==0.).sum()),label+'_high':int((b==1.).sum()),
                      label+'_n':len(b),label+'_mean':float(b.mean())})
        rows.append(d)
    return dict(diagnostics=rows,surfaces=list(radii(ds,est)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--mode',choices=('run','tables','audit'),default='run')
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    stats.run(sys.modules[__name__],a.dataset,a.mode,a.workers,a.verify)
