"""D141. Two fixed complete paths, one choice per product or an optimistic image oracle."""
import json
from math import comb

import numpy as np
import product_ceiling as pc


def priorities(a, b, w):
    """Half credit for a tie in one ranking. Replicated identical rows tie in both."""
    a,b,w = map(np.asarray,(a,b,w))
    n = len(a)
    assert a.shape==b.shape==(n,) and w.ndim==2 and w.shape[1]==n
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert w.dtype.kind in "iu" and w.min()>=0 and (w.sum(1)>=2).all()
    # Symmetric matrix in twice-discordance units. Divide by two for each order.
    m = np.abs(np.sign(a[:,None]-a)-np.sign(b[:,None]-b))
    x = w.astype(float)
    total = x.sum(1)
    numer = ((x@m)*x).sum(1)
    assert np.all(numer%2==0)
    return numer/(2*total*(total-1))


def choices(u):
    """Products are already in lexicographic order. True denotes the smaller library."""
    assert u.ndim==2 and np.isfinite(u).all() and np.all((u>=0)&(u<=1))
    result = {}
    for plan,direction in (("unstable",-1),("reverse",1)):
        priority = np.argsort(direction*u,axis=1,kind="stable")[:,:u.shape[1]//2]
        small = np.ones_like(u,dtype=bool)
        np.put_along_axis(small,priority,False,axis=1)
        result[plan] = small
    return result


def passes(a,b,c,den):
    """Exact integer guard, independently for each dataset."""
    x,y,z=a
    return all(100*(r[0]-x)<=2*den[0] and 100*(r[1]-y)<=2*den[1] and
               100*(z-r[2])<=den[2] for r in (b,c))


def decode(mask,n):
    assert 0<=mask<1<<n
    return [(mask>>j)&1 for j in range(n)]


def key(mask):
    return sum(1<<j for j,q in enumerate(mask) if q)


def image_minimum(labels,tiny,r,x,limits):
    """Minimum rich calls. Limits in (tiny TP, all TP, FP) order."""
    y,t,r,x = (np.asarray(v) for v in (labels,tiny,r,x))
    assert all(v.dtype==bool and v.shape==y.shape for v in (y,t,r,x))
    assert y.ndim==1 and not np.any(t&~y)
    ht,ha,fp = (int((x&q).sum()) for q in (t,y,~y))
    dt = max(0,limits[0]-ht)
    da = max(0,limits[1]-ha)
    df = max(0,fp-limits[2])
    # One call can fix both a tiny and an overall miss. It cannot fix a false
    # positive at the same time. Disagreements are independent across images.
    lower = max(dt,da)+df
    active = np.zeros_like(y)
    for mask,k in (((r&~x)&t,dt),((r&~x)&y,da-dt),((~r&x)&~y,df)):
        if k>0:
            candidates=np.flatnonzero(mask & ~active)
            assert len(candidates)>=k
            active[candidates[:k]]=True
    assert int(active.sum())==lower
    z = np.where(active,r,x)
    got = [int((z&q).sum()) for q in (t,y,~y)]
    assert got[0]>=limits[0] and got[1]>=limits[1] and got[2]<=limits[2]
    return dict(r_images=lower,need_tiny=dt,need_all=da,need_fp=df,
                tiny_tp=got[0],tp=got[1],fp=got[2],
                r_only_tiny=int((r&~x&t).sum()),r_only_all=int((r&~x&y).sum()),
                r_fixed_fp=int((~r&x&~y).sum()))


def subset(rows,stop=lambda:None):
    """Every mask, independently summed. Check quality against the D135 enumerator."""
    assert len({q["dataset"] for q in rows})==1
    ds = rows[0]["dataset"]
    n = len(rows)
    assert 0<n<=15 and [r["product"] for r in rows]==sorted({r["product"] for r in rows})
    assert all(v["r_bytes"]>v["x_bytes"]>0 for v in rows)
    ordered = list(dict(sorted(pc._index(rows)[ds].items())).values())
    totals = {k:sum(r[k] for r in ordered) for k in pc.FIELDS}
    ref,_ = pc._enumerate(ordered,totals,stop)
    masks = np.arange(1<<n,dtype=np.int64)
    small = (masks[:,None]>>np.arange(n))&1
    k = n-small.sum(1)
    def total(metric):
        col = lambda prefix: np.array([q[prefix+"_"+metric] for q in rows],np.int64)
        return small@col("x")+(1-small)@col("r")
    h,a,f = [total(m) for m in ("tiny_tp","tp","fp")]
    den = [totals[q] for q in ("tiny","positive","normal")]
    count = lambda arm:[totals[arm+"_"+m] for m in ("tiny_tp","tp","fp")]
    guard = np.array(
        [passes((u,v,w),count("r"),count("p"),den) for u,v,w in zip(h,a,f,strict=True)])
    exact = (h>=h[0])&(a>=a[0])&(f<=f[0])
    local = np.ones(len(k),bool)
    for j,v in enumerate(rows):
        if v["x_tiny_tp"]<v["r_tiny_tp"] or v["x_tp"]<v["r_tp"] or v["x_fp"]>v["r_fp"]:
            local &= small[:,j]==0
    rules = dict(guard=guard,exact=exact,local=local)
    for rule,q in rules.items():
        assert np.array_equal(np.flatnonzero(q),[p.mask for p in ref[rule]])
        for r in ref[rule]:
            assert (h[r.mask],a[r.mask],f[r.mask])==(r.tiny_tp,r.tp,r.fp)
    storage = total("bytes")
    saved = small@np.array([q["normal"]+q["positive"] for q in rows])
    timed = small@np.array([q["timed"] for q in rows])
    names = [r["product"] for r in rows]
    def record(m,policy):
        assert type(m) is int
        lookup = [r["x_transfer"] if use else r["r_transfer"] for r,use in zip(rows,decode(m,n),strict=True)]
        volume = sum(b*(r["positive"]+r["normal"]) for b,r in zip(lookup,rows,strict=True))
        return dict(dataset=ds,rule=policy,mask=m,r_products=int(k[m]),resident=int(storage[m]),
                    reduction=1-float(storage[m]/storage[0]),r_images=int(saved[-1]-saved[m]),
                    r_timed=int(timed[-1]-timed[m]),tiny_tp=int(h[m]),tp=int(a[m]),fp=int(f[m]),
                    guard=bool(guard[m]),mean_transfer=volume/int(saved[-1]),
                    rich=json.dumps([v for j,v in enumerate(names) if not m>>j&1],separators=(",",":")))
    card,needed,plans = [],[],[]
    for rule,valid in rules.items():
        stop()
        ok = np.flatnonzero(valid)
        assert ok.size
        best = min(ok,key=lambda i:(storage[i],-saved[i],-h[i],-a[i],f[i],i))
        plans.append(record(int(best),rule))
        for j in range(n+1):
            fmask=valid&(k==j)
            card.append(dict(dataset=ds,rule=rule,r_products=j,total=comb(n,j),feasible=int(fmask.sum()),
                             min_resident=int(storage[fmask].min()) if fmask.any() else None))
        for i,prod in enumerate(names):
            rich=int((1-small[ok,i]).sum())
            needed.append(dict(dataset=ds,rule=rule,product=prod,feasible=int(ok.size),
                               rich=rich,necessary=rich==len(ok)))
    pool=k==n//2
    assert pool.sum()==comb(n,n//2)
    return plans,card,needed,record,dict(n=int(pool.sum()),passed=int(guard[pool].sum()),
        p95=float(np.percentile((a-f)[pool],95)),scores=(a-f)[pool])
