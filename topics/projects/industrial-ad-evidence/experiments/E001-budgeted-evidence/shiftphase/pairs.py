"""D71b. Exact paired events at one common sampled-normal threshold per condition."""
import numpy as np
from scale.score import alerts
from shiftphase.geometry import box

def package(score,neg,half,flag,pt,area):
    assert (score.shape==neg.shape==half.shape==flag.shape)
    return dict(s=score,beats=score[:,None]>score[neg],half=half,flag=flag,pt=pt,area=area)

def pair(a,b,tiny,neg,base):
    # b is the reference for directed changes. Each uses its own scores for the same donor identities.
    f,g=a["flag"],b["flag"]
    x,y=a["half"],b["half"]
    j=x&f
    k=y&g
    w,v=a["beats"],b["beats"]
    pa,pb,pc=alerts(w,14),alerts(v,14),alerts(w&v,14)
    # Realized T16 decisions versus m14 probabilities, all in counts.
    assert np.all(pc<=np.minimum(pa,pb)+1.e-13)
    co=np.array([np.intersect1d(u,v,assume_unique=True).size/2048
                 for u,v in zip(a["area"],b["area"],strict=True)])
    drift=np.linalg.norm(a["pt"]-b["pt"],axis=2)
    out=dict(half=j,flip=j!=k,gain=j&~k,loss=k&~j,micro=tiny&f,micro_flip=(f!=g)&tiny,
             fp=f&neg,fp_flip=(f!=g)&neg,pure=x,pure_flip=x!=y,common_flip=(x!=y)&f&g,
             rank_half=x*pa,rank_flip=x*pa+y*pb-2*(x&y)*pc,
             rank_alert=pa*tiny,rank_alert_flip=(pa+pb-2*pc)*tiny,rank_common_flip=(x!=y)*pc,
             region=co,miss32=(drift[:,0]>32),both_local=(drift<=32).all(1),
             anchor_overlap=(co>=.5),overlap_miss=(co<.5)&(x[tiny]|y[tiny]))
    if base is not None:
        h=base["half"]
        # Agreement of positions by delivered overlap is observable. Agreement of quality is retrospective.
        agree=co>=.5
        out.update(agree_halves=agree&(x&y)[tiny],agree_both_miss=agree&~(x|y)[tiny],
                   agree_with_zero_failure=agree&(x&y&~h)[tiny],agree_but_zero_success=agree&(~x&~y&h)[tiny])
    return {k:v.astype(float) for k,v in out.items()}

def merge(parts):
    return {k:np.mean([v[k] for v in parts],axis=0) for k in parts[0]}

def describe(a,ntiny):
    row={k:v.sum() for k,v in a.items()}
    row.update(region_mean=row["region"]/ntiny,m14=row["rank_alert"]/ntiny,m14_half=row["rank_half"]/ntiny)
    return row

def total(items,group):
    from collections import defaultdict
    bins=defaultdict(list)
    for r in items:
        bins[tuple(r[k] for k in group)].append(r)
    out=[]
    for key,rows in bins.items():
        assert len(rows)==6
        d=dict(zip(group,key,strict=True))
        for k in rows[0]:
            if k in group or k=="product":
                continue
            vals=[r[k] for r in rows]
            d[k]=(np.mean if k in ("m14","m14_half") else np.sum)(vals)
        d["region_mean"]=d["region"]/213
        assert d["tiny"]==213
        out.append(d)
    return out

def coords(pt,side,dy,dx):
    n=side//14*15
    return (np.stack(np.divmod(pt,n),axis=-1)+.5)*1024/n-np.array([dy,dx])*1024/side
