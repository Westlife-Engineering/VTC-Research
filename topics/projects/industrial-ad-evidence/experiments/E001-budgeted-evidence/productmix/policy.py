"""Only arrays of 16 normal scores and a product-independent speed table.

No evaluation data or per-product tuning. All optimization costs are on the
same hardware group. Each arm has its original, complete decision rule.
"""
import numpy as np


def bounded(x,y):
    return np.clip(.5*(x+y),x-1.5,x+1.5)


def score(raw,idx,arms):
    """Rescale on eligible rows. For the teacher original z scores also work."""
    def fit(a):
        subset=a[idx]
        scale=subset.std(0)
        assert np.all(scale>1.e-9)
        return (a-subset.mean(0))/scale
    z={k:fit(np.asarray(v,dtype=float)).mean(1) for k,v in raw["views"].items()}
    x,y=fit(np.asarray(raw["teacher"],dtype=float)).T
    candidates=[]
    for a in arms:
        if a.endswith(".mean.all"):
            u,v=a.removesuffix(".mean.all").split(".")
            candidates.append(.5*(z[u]+z[v]))
        else:
            candidates.append(z[a])
    return np.column_stack([bounded(x,y),*candidates])


def margin(data,idx):
    return np.maximum(0.,data[idx].max(0)-data)


def risk(raw,arms,idx,cross=True):
    """Disagreement integrated over common positive translations of all views."""
    if cross:
        m=np.stack([margin(score(raw,idx[idx!=i],arms),idx[idx!=i])[i] for i in idx])
    else:
        m=margin(score(raw,idx,arms),idx)[idx]
    return np.abs(m[:,1:]-m[:,0:1]).mean(0)


def choose(loss,prices,cap,mix=True):
    """Enumerate all vertices of the simplex cut by a single cost cap."""
    prices=np.asarray(prices)
    loss=np.asarray(loss)
    assert len(prices)==len(loss) and np.isfinite(prices+loss).all()
    lo=np.flatnonzero(prices<=cap)
    hi=np.flatnonzero(prices>cap)
    assert len(lo)
    choices=[]
    for i in lo:
        choices.append((loss[i],prices[i],i,i,0.))
        if mix and prices[i]<cap:
            for j in hi:
                t=(cap-prices[i])/(prices[j]-prices[i])
                choices.append((loss[i]+t*(loss[j]-loss[i]),cap,i,j,t))
    value,_,i,j,p=min(choices)
    w=np.zeros(len(prices))
    w[i]=1.-p
    w[j]+=p
    assert np.isclose(w.sum(),1.) and (w>=0).all() and w@prices<=cap+1.e-9
    assert np.isclose(w@loss,value)
    return w
