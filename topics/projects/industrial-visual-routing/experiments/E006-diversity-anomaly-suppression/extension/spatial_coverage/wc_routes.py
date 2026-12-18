"""P19 coverage-family endpoints. All require one actual 192-row readout."""
from itertools import product

import numpy as np

from extension.spatial_coverage import cover

SUPPORT=(6,96,384)
VARIANCES=(.25,3.,24.,192.,3072.,np.inf)
D=('uniform','top96')
A=('ap','signal')
WEIGHT=(1.,16.)
SUPPRESSION=((0.,False),(.25,False),(.25,True),(4.,False),(4.,True))


def design():
    records=[]
    def add(kind,v=3.,k=0,a='ap',lam=0.,beta=0.,local=False):
        label=f'WC{len(records):02d}'
        records.append(dict(arm=label,group=kind,v='inf' if np.isposinf(v) else v,
            weighting='top'+str(k) if k else 'uniform',k=k,rho=.5 if k else 0.,
            anomaly=a,lam=lam,beta=beta,local=local))
    for v in VARIANCES:
        add('spatial',v=v)
    for v,k in product((3.,np.inf),SUPPORT):
        add('demand',v=v,k=k)
    for d,a,w,(b,local) in product(D,A,WEIGHT,SUPPRESSION):
        add('grid',k=0 if d=='uniform' else 96,a=a,lam=w,beta=b,local=local)
    for a,w in product(A,(.0625,4.,256.)):
        add('lambda',a=a,lam=w)
    for a in A:
        add('no_space',v=np.inf,a=a,lam=4.)
    return tuple(records)


DESIGN=design()
ARMS=tuple(d['arm'] for d in DESIGN)
CELLS={(r['weighting'],r['anomaly'],r['lam'],r['beta'],r['local']):r['arm'] for r in DESIGN
       if r['group']=='grid'}
if len(ARMS)!=60 or len(set(ARMS))!=60 or len(CELLS)!=40:
    raise RuntimeError('invalid P19 inventory')


def inventory():
    return dict(arms=[r.copy() for r in DESIGN],demand='signal',levels=576,columns=192,
        signal_layers=[8,16,24],anomaly_scale='FP64 values of original FP32 AP, stable full-image reassignment',
        constant_signal='fall back to AP ordering for weighting and scoring',gain='weighted facility',
        suppression='largest selected anomaly times kernel',readout='independent',
        states=[[b,l] for b,l in SUPPRESSION])


def features(ap,signal):
    if not (isinstance(ap,np.ndarray) and ap.dtype==np.float32 and ap.shape==(576,)
            and np.isfinite(ap).all() and (ap>=0).all()
            and isinstance(signal,np.ndarray) and signal.dtype==np.float64 and signal.shape==(576,)
            and np.isfinite(signal).all()):
        raise ValueError('P19 requires finite AP and three-layer maps with original precision')
    u=np.argsort(-ap,kind='stable')
    fallback=bool(signal.min()==signal.max())
    v=u if fallback else np.argsort(-signal,kind='stable')
    remap=np.empty(576,np.float64)
    remap[v]=ap[u]
    demand={0:np.ones(576)}
    for k in SUPPORT:
        w=np.full(576,.5)
        w[v[:k]]+=288./k
        demand[k]=w
    return dict(ap=ap.astype(np.float64),signal=remap),demand,v,u,fallback


def diagnostic(choice,info,signal_order,ap_order,lam,fallback):
    nzero=int(np.count_nonzero(info['score']==0.))
    positions=np.zeros(576,dtype=np.int16)
    positions[choice]=np.arange(1,193)
    component=info['adjusted_A']*lam
    return dict(signal_fallback=fallback,zero_steps=nzero,
        zero_gain=int(np.count_nonzero(info['D']==0.)),
        positive_C=int(np.count_nonzero(info['C']>0.)),
        clamped=int(np.sum((info['adjusted_A']==0.)&(info['A']>0.))),
        weighted=[float(info['weighted_coverage'][i-1]/576) for i in (32,64,192)],
        coverage=float(info['coverage'].mean()),
        min_coverage=float(info['coverage'].min()),
        gain_steps=[float(info['D'][j-1]) for j in (1,32,64,192)],
        gain_sum=float(info['D'].sum()),anomaly_sum=float(info['A'].sum()),
        anomaly_contribution=float(component.sum()),dominant=int(np.sum(component>info['D'])),
        penalty=float(lam*(info['A']-info['adjusted_A']).sum()),
        candidates=int(info['marginal_evaluations']),fallback=bool(info['dense_fallback']),
        top6=[int(np.sum((positions[signal_order[:6]]>0)&(positions[signal_order[:6]]<=n)))
              for n in (32,64,192)],
        top96=int(np.count_nonzero(positions[signal_order[:96]])),
        ap_selected=int(np.count_nonzero(positions[ap_order[:192]])))


def choose(gram,ap,signal):
    a,w,v,u,fallback=features(ap,signal)
    geom=cover.prepare(gram)
    kernels={}
    orders={}
    data={}
    for r in DESIGN:
        arm=r['arm']
        sigma=float(r['v'])
        if sigma not in kernels:
            kernels[sigma]=geom.kernel(sigma)
        choice,info=kernels[sigma].select(w[r['k']],a[r['anomaly']],lam=r['lam'],beta=r['beta'],
                                          local=r['local'])
        orders[arm]=choice
        data[arm]=diagnostic(choice,info,v,u,r['lam'],fallback)
        if abs(data[arm]['gain_sum']/576-data[arm]['weighted'][-1])>1.e-12:
            raise ValueError('P19 gain consistency')
    return orders,data
