"""Exact conditional tails for rank sums and joint maxima, plus paired max-stat Monte Carlo."""
from itertools import combinations
from math import comb
import numpy as np
from scipy.stats import rankdata

NAMES=("D336","D672","D896","Q392","Q672")
PAIRS=((0,1),(0,2),(1,2),(3,4))
LABELS=NAMES+tuple(NAMES[b]+"-"+NAMES[a] for a,b in PAIRS)
NMC=49999


def exact(z):
    """Two-sided centered rank-sum permutations, includes ties and observed assignment."""
    n=len(z)
    assert z.sum()==0 and n>=31 and comb(n,16)<2**63
    step=int(abs(z).max())
    if step==0:
        return 1.
    radius=step*16
    count=np.zeros((17,2*radius+1),dtype=np.int64)
    count[0,radius]=1
    for j,h in enumerate(z):
        k=min(16,j+1)
        if h>=0:
            count[1:k+1,h:]+=count[:k,:2*radius+1-h].copy()
        else:
            count[1:k+1,:h]+=count[:k,-h:].copy()
    assert count[16].sum()==comb(n,16)
    bound=abs(z[:16].sum())
    return count[16,abs(np.arange(-radius,radius+1))>=bound].sum()/comb(n,16)


def prefixes(a):
    # At least i alarms means no fit point is in the top i, including ties at i.
    ids=np.argsort(-a)
    return [0]+[sum(1<<int(t) for t in np.flatnonzero(a>=a[idx])) for idx in ids[:len(a)-15]]


def joint(a,b):
    n=len(a)
    assert n==len(b)
    pa,pb=prefixes(a),prefixes(b)
    tails=np.array([[comb(n-(i|j).bit_count(),16) for j in pb] for i in pa],dtype=np.int64)
    pmf=tails[:-1,:-1]-tails[:-1,1:]-tails[1:,:-1]+tails[1:,1:]
    den=comb(n,16)
    assert pmf.shape==(n-15,n-15) and pmf.min()>=0 and pmf.sum()==den
    xa=int((a[16:]>max(a[:16])).sum());xb=int((b[16:]>max(b[:16])).sum())
    x,y=np.indices(pmf.shape)
    for q,v in ((a,x),(b,y)):
        if len(np.unique(q))==n:
            assert int((pmf*v).sum())*17==(n-16)*den
    return dict(dist=pmf.astype(float)/den,n=n-16,assignments=den,fp_a=xa,fp_b=xb,
                p_a_ge=tails[xa,0]/den,p_b_ge=tails[0,xb]/den,
                p_abs_ge=pmf[abs(y-x)>=abs(xb-xa)].sum()/den)


def diagnose(p,phase,left,right,a,b,tails,rank,rng):
    assert a.shape==(16,5) and b.shape[1]==5
    x=np.concatenate((a,b))
    n=len(x);m=n-16
    z=(n+1-2*rankdata(x,axis=0,method="average")).astype(np.int64)
    z=np.column_stack([z]+[z[:,j]-z[:,i] for i,j in PAIRS])
    obs=z[:16].sum(0)/(2*16*m)
    check=b[:,None,:]-a
    assert np.max(abs(obs[:5]+.5-((check>0)+.5*(check==0)).mean((0,1))))<1.e-10
    var=np.square(z).sum(0)*16*m/(n*(n-1)*(2*16*m)**2)
    tags=dict(product=p,phase=phase,left=left,right=right)
    entries=[]
    for i,name in enumerate(LABELS):
        row=dict(**tags,arm=name,centered=obs[i],exact=exact(z[:,i]),sigma=var[i]**.5,
                 n_left=16,n_right=m)
        rank.append(row)
        entries.append(row)
    for i,j in PAIRS:
        tails.append(dict(**tags,first=NAMES[i],second=NAMES[j],**joint(x[:,i],x[:,j])))
    if phase!="main":
        return None
    sim=np.empty((NMC,9))
    for start in range(0,NMC,1024):
        take=min(1024,NMC-start)
        ids=np.argpartition(rng.random((take,n)),15,axis=1)[:,:16]
        sim[start:start+take]=z[ids].sum(1)/(2*16*m)
    return obs,var,sim,entries


def adjust(runs):
    """Per-product family of 54 and product-macro family of 9, both within main D versus T."""
    obs,var,sim=(np.stack([r[j] for r in runs]) for j in range(3))
    scale=np.sqrt(np.maximum(var,1.e-26))
    mx=np.max(np.abs(sim/scale[:,None,:]),axis=(0,2))
    means=sim.mean(0);avg=obs.mean(0)
    std=np.sqrt(var.sum(0))/6
    maxavg=np.max(np.abs(means/np.maximum(std,1.e-13)),axis=1)
    for p,(_,_,_,records) in enumerate(runs):
        for j,row in enumerate(records):
            row["p_max54"]=(1+np.sum(mx>=abs(obs[p,j])/scale[p,j]-1.e-12))/(1+NMC)
    return [dict(arm=key,centered=avg[j],sigma=std[j],
            p_marginal=(1+np.sum(abs(means[:,j])>=abs(avg[j])-1.e-12))/(1+NMC),
            p_max9=(1+np.sum(maxavg>=abs(avg[j])/max(std[j],1.e-13)-1.e-12))/(1+NMC),
            leave_min=((obs[:,j].sum()-obs[:,j])/5).min(),leave_max=((obs[:,j].sum()-obs[:,j])/5).max())
            for j,key in enumerate(LABELS)]


def exact_counts(tails):
    out=[]
    for i,j in PAIRS:
        group=[r for r in tails if r["phase"]=="main" and r["first"]==NAMES[i] and r["second"]==NAMES[j]]
        assert len(group)==6
        a=b=d=np.ones(1)
        for r in group:
            matrix=r["dist"]
            x,y=np.indices(matrix.shape)
            a=np.convolve(a,matrix.sum(1))
            b=np.convolve(b,matrix.sum(0))
            t=np.bincount((y-x+r["n"]).ravel(),weights=matrix.ravel(),minlength=2*r["n"]+1)
            d=np.convolve(d,t)
        v=sum(r["fp_a"] for r in group)
        w=sum(r["fp_b"] for r in group)
        assert abs(d.sum()-1)<1.e-9 and len(d)==463
        out.append(dict(first=NAMES[i],second=NAMES[j],fp_a=v,fp_b=w,
            p_a_le=a[:v+1].sum(),p_a_ge=a[v:].sum(),p_b_le=b[:w+1].sum(),p_b_ge=b[w:].sum(),
            p_abs_ge=d[abs(np.arange(-231,232))>=abs(w-v)].sum()))
    for r in tails:
        del r["dist"]
    return out
