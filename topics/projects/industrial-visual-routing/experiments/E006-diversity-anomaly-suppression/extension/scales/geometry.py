"""Normal-only geometry probes. All output is selection behavior, never an LM score."""
import numpy as np
import torch
import routes

from common6 import require
from features6 import normalize

LAMBDA=(0,.03125,.0625,.125,.25,.5,1,1.5,2,3,4,6,8,12,16,24,32,48,64,96,128,256,512,1024)
BETA=(0,.005,.01,.025,.05,.075,.1,.125,.15,.2,.25,.3,.4,.5,.625,.75,.875,1,1.25,1.5,2,3,4,8)
POW=(.0625,.125,.25,.5,.75,1,1.5,2,3,4,6,8)
COUNT=(1,2,3,4,5,6,7,8,12,16,24,32,64)
MIX=(0.,.0625,.125,.1875,.25,.3125,.375,.4375,.5,.5625,.625,.6875,.75,.8125,.875,.9375,1.)
SLOPE=(0.,.0625,.125,.25,.5,.75,1.,1.25,1.5,1.75,2.)
GAIN=(0.,.125,.25,.5,.75,.875,.9375,1.,1.0625,1.125,1.25,1.5,2.,3.,4.)
NEIGHBORS=(1,2,3,5,8,10,16,24,32,64,128,256,512,1024,2048,4096)
WIDE=(1,5,10,32,128,512,1024,2048,4096)
THIN=(1,5,10)
STEPS=(0,1,8,32,64,96,128,160,191)
BASE=(.25,1,2,4,8,16,64)
CROSSED=(0,.025,.05,.1,.25,.5,1,2)
N=576
K=192
F=np.float32
RANK=tuple(range(N))


def directions(unit,mean,weight):
    residual=unit-weight*mean
    norm=residual.norm(dim=1,keepdim=True)
    z=torch.where(norm<1.e-8,unit,residual/norm.clamp_min(1.e-8))
    return F(1.)-(z@z.T).numpy()


def neighbors(x,bank,wide):
    # The held-out image is removed before forming the similarities.
    sim=(x@bank.T).clamp_(-1.,1.)
    dist=1.-sim
    values,indices=torch.sort(dist,dim=1,stable=True)
    means={k:values[:,:k].mean(dim=1).numpy() for k in NEIGHBORS}
    choices=WIDE if wide else THIN
    total=torch.zeros_like(x)
    residual={}
    for j in range(max(choices)):
        total.add_(bank.index_select(0,indices[:,j]))
        if j+1 in choices:
            center=total/(j+1)
            residual[j+1]=directions(x,center,1.)
            if j==9:
                ten=center
    return means,residual,ten


def initial(dist):
    x=dist.copy()
    np.fill_diagonal(x,np.inf)
    return x.min(0)


def dispersion(v):
    a,b=np.quantile(v,(.25,.75),method='linear')
    return float(b-a)


def switch_interval(d,a,ix):
    # At a fixed prefix solve every linear pairwise constraint for its current winner.
    # Equal maxima are allowed. This is a real-valued local diagnostic, not a claim about FP32 ties.
    d=d.astype(np.float64)
    a=a.astype(np.float64)
    diff=d-d[ix]
    slope=a[ix]-a
    lo=0.
    hi=np.inf
    select=slope>0
    if select.any():
        lo=max(lo,float((diff[select]/slope[select]).max()))
    select=slope<0
    if select.any():
        hi=float((diff[select]/slope[select]).min())
    return lo,hi


def prefix_records(g,d,a,path):
    x,y=np.divmod(np.arange(N),24)
    lower=0.
    upper=np.inf
    selected=np.zeros(N,bool)
    cover=np.zeros(N,F)
    for t,index in enumerate(path):
        inc=~selected
        if t==0:
            div=initial(d)
        elif t==1:
            div=d[path[0]].copy()
        else:
            np.minimum(div,d[path[t-1]],out=div)
        live=np.flatnonzero(inc)
        s=div[inc].astype(np.float64)
        v=a[inc].astype(np.float64)
        j=np.argmax(s+4.*v)
        lo,hi=switch_interval(s,v,j)
        require(lo<=4.+1.e-8 and hi>=4.-1.e-8,'prefix inequality')
        lower=max(lower,lo)
        upper=min(upper,hi)
        if t in STEPS:
            c=cover[inc]
            exposed=c>0
            dv,av=dispersion(s),dispersion(v)
            ratio=dv/av if av>1.e-12 else np.nan
            threshold=v[exposed]/c[exposed]
            stats=dict(step=t,d_iqr=dv,a_iqr=av,equal_lambda=ratio,
                       d_sd=s.std(),a_sd=v.std(),equal_sd=s.std()/max(v.std(),1.e-12),
                       near_coverage=exposed.mean(),lambda_min=lower,lambda_max=upper,
                       logit_free_match=int(live[j]==index))
            for q in (.1,.5,.9):
                stats['clip_'+str(int(100*q))]=float(np.quantile(threshold,q)) if len(threshold) else np.nan
            for b,key in ((.1,'weak'),(.25,'medium'),(1.,'full')):
                stats[key+'_share']=np.minimum(v,b*c).sum()/max(v.sum(),1.e-12)
                stats[key+'_zero']=float(((v>0)&(v<=b*c)).mean())
            yield stats
        selected[index]=True
        mask=(np.abs(x-x[index])<=1)&(np.abs(y-y[index])<=1)&(~selected)
        cover[mask]=np.maximum(cover[mask],a[index]*np.maximum(F(0),g[index,mask]))


def scan(unit,gram,a0,mid,means,resid,center):
    g,d,a=routes._image_scores(gram,a0)
    raw=np.sort(a,kind='stable')
    p=routes._percentile(a)
    high=np.zeros(N,np.uint8)
    high[routes._stable_top(a,K)]=1
    def pick(score=a,lam=4.,**kw):
        return routes._trajectory(g,d,np.ascontiguousarray(score,dtype=F),k=K,lam=lam,**kw)[0]
    def remap(x):
        return routes._rank_scale(x,raw,a)[0]
    baseline=pick()
    an=routes._stable_top(a,K)
    yield 'anchor',0,baseline
    yield 'anchor',1,an
    for lam in LAMBDA:
        yield 'weight',lam,pick(lam=lam)
    for k in NEIGHBORS:
        yield 'A1',k,pick(remap(means[k]))
    r0,r1=routes._ranks_twice(a),routes._ranks_twice(mid)
    for w in MIX:
        m=int(w*16)
        blended=(((16-m)*r0+m*r1).astype(F)/F(32*(N-1)))
        yield 'A3',w,pick(a if w==0 else remap(mid if w==1 else blended))
    for slope in SLOPE:
        yield 'D2',slope,pick(diversity_weight=F(1)+F(slope)*(p-F(.5))) if slope else baseline
    for k,z in resid.items():
        yield 'D1_wide' if len(resid)>3 else 'D1_small',k,pick(residual=z)
    for w in GAIN:
        yield 'D1_scale',w,pick(residual=directions(unit,center,w)) if w else baseline
    for b in BETA:
        yield 'fixed',b,pick(beta=np.full(K,b,F))
        yield 'linear',b,pick(beta=routes._progress('linear_max',b,K))
    for power in POW:
        yield 'shape',power,pick(beta=routes._progress('power_mean025',power,K))
    for count in COUNT:
        yield 'local',count,pick(high=high,local_count=count)
    for lam in BASE:
        if lam!=4:
            for b in CROSSED:
                yield f'fixed_at_{lam}',b,pick(lam=lam,beta=np.full(K,b,F))


def change(a,b):
    return 1.-np.isin(a,b,assume_unique=True).mean()


def collect(entries):
    base=entries['anchor',0]
    anomaly=entries['anchor',1]
    prev={}
    out=[]
    for (name,k),order in entries.items():
        if name=='anchor':
            continue
        require(order.min()>=0 and order.max()<N and len(np.unique(order))==K,'invalid trajectory')
        if name in prev:
            last=prev[name]
            delta=change(order,last)
            flips=np.flatnonzero(order!=last)
            prior=flips[0]+1 if len(flips) else K+1
        else:
            delta,prior=np.nan,np.nan
        prev[name]=order
        out.append(dict(axis=name,value=k,changed_prior=delta,first_change=prior,
            changed_base=change(order,base),changed_top=change(order,anomaly),
            changed32=change(order[:32],base[:32]),changed64=change(order[:64],base[:64])))
    require(all(np.array_equal(entries[k],base) for k in [('weight',4),('A3',0.),('D2',0),
                ('D1_scale',0.),('fixed',0),('linear',0)]),'ST recovery')
    require(np.array_equal(entries['shape',1.],entries['linear',.5]),'equal schedule')
    require(np.array_equal(entries['D1_scale',1.],
            entries['D1_wide' if ('D1_wide',10) in entries else 'D1_small',10]),'D1 recovery')
    return out
