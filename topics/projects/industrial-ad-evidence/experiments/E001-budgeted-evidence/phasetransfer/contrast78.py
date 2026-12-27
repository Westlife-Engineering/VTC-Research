"""D78a. A pair of directions shares a source decision and a workpiece."""
import math
import numpy as np


def groups(key):
    for v in np.unique(key):
        yield key==v


def expectation(key,w,y):
    _,u,c=np.unique(key,return_inverse=True,return_counts=True)
    return float((np.bincount(u,w)/c) @ np.bincount(u,y))


def exact(key,w,y):
    """Counts over all assignments, single source w, y=two signed target gains added."""
    assert w.ndim==1 and w.dtype==bool and y.shape==w.shape
    assert np.all(np.isin(y,[-2,-1,0,1,2]))
    dist=[1]
    combos=1
    varying=choices=0
    for s in groups(key):
        n,k=int(s.sum()),int(w[s].sum())
        if k==0:
            continue
        if k<n and np.ptp(y[s])>0:
            varying+=n
            choices+=k
        dp=[[0]*(4*i+1) for i in range(k+1)]
        dp[0][0]=1
        for t,val in enumerate(y[s].astype(int)+2):
            for i in range(min(t+1,k),0,-1):
                for j,freq in enumerate(dp[i-1]):
                    dp[i][j+val]+=freq
        assert sum(dp[k])==math.comb(n,k)
        combos*=sum(dp[k])
        # Exact unbounded integer convolution, including forced strata.
        dist=np.convolve(np.array(dist,dtype=object),np.array(dp[k],dtype=object)).tolist()
    assert sum(dist)==combos
    offset=2*int(w.sum())
    obs=int(y[w].sum())
    mu=sum((i-offset)*v for i,v in enumerate(dist))/combos
    assert np.isclose(mu,expectation(key,w,y))
    p=sum(dist[offset+obs:])/combos
    nz=[dict(value=(i-offset)/2,count=v,mass=v/combos) for i,v in enumerate(dist) if v]
    return dict(selected=w.sum(),observed=obs/2,expected=mu/2,excess=(obs-mu)/2,p=p,
                combinations=combos,informative=varying,swappable=choices),nz


def holm(p):
    p=np.asarray(p)
    ix=np.argsort(p)
    h=np.zeros_like(p,dtype=float)
    h[ix]=np.minimum(1.,np.maximum.accumulate(p[ix]*np.arange(len(p),0,-1)))
    return h


def draw(g,seed=7801,n=4096):
    rng=np.random.default_rng(seed)
    b=np.zeros((n,len(g)),float)
    for s in groups(g):
        m=s.sum()
        b[:,s]=rng.multinomial(m,np.full(m,1/m),size=n)
    return b


def state(v):
    return v["micro"].astype(int)+2*v["pure"]


def compare(g,x,z,b,a,key):
    """Source default x, alternative z, target default b, alternative a."""
    w=z[key]&~x[key]
    win=a[key]&~b[key]
    lose=b[key]&~a[key]
    y=win.astype(int)-lose
    gain=w&win
    loss=w&lose
    both=a["micro"]&b["micro"]
    iboth=x["micro"]&z["micro"]&both
    stage=4*g+state(x)
    vec=dict(default=b[key],other=a[key],source=w,opportunity=win,risk=lose,common=a[key]&b[key],
             rescue=gain,loss=loss,shared=w&a[key]&b[key],dead=w&~a[key]&~b[key],missed=~w&win,
             net=w*y,regret=win-w*y,g_loc=gain&both,l_loc=loss&both,
             g_single=gain&~both,l_single=loss&~both,
             g_common=gain&iboth,l_common=loss&iboth,selected_common=w&iboth,
             cover_net=w*(a["cover"]-b["cover"]),jcover_net=w*(a["jcover"]-b["jcover"]))
    np.testing.assert_array_equal(vec["source"],gain.astype(int)+loss+vec["dead"]+vec["shared"])
    assert (vec["regret"]>=0).all()
    return vec,dict(random=expectation(g,w,y),stage=expectation(stage,w,y),
                    target=expectation(4*stage+state(b),w,y))


def aggregate(views):
    return {k:np.mean([d[k] for d in views],axis=0) for k in views[0]}
