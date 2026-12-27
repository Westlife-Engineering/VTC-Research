"""D75a conditional selection with aligned donor panels and sensitivity to drawing a threshold."""
from math import comb
from itertools import permutations
import numpy as np
import pandas as pd
from common import OUT,expired,parent_file,save
from scorecard import read,parents,table
from selectioncost.panel import EPS,SIZES,aggregate,advantage,choose,partition,weighted
from selectioncost.prepare import P,SHORT

B=4096
SEED=7501


def expected(x,v,m=30,r=2):
    n=x.shape[-1]
    p=np.array([comb(i,r-1)*comb(n-i-1,m-r) for i in range(n)])/comb(n,m)
    assert abs(p.sum()-1)<1.e-12
    order=np.argsort(-x,axis=-1,kind="stable")
    return np.einsum("...ik,i->...k",np.take_along_axis(v,order[...,None],axis=-2),p)


def drawidx(rng,count,n,m=30):
    return np.argpartition(rng.random((count,len(P),n)),m-1,axis=-1)[:,:,:m]


def evaluate(x,v,draws):
    # x: product, arm, donor. Same sorted identities at both endpoints.
    out=[]
    for j in range(len(x)):
        ranks=np.argsort(np.argsort(-x[j],axis=-1,kind="stable"),axis=-1)
        subset=ranks[:,draws[:,j]]
        which=np.take_along_axis(draws[:,j][None],np.argpartition(subset,1,axis=2)[:,:,1:2],axis=2)[:,:,0]
        out.append(v[j,np.arange(x.shape[1])[:,None],which].transpose(1,0,2))
    return np.stack(out,axis=1)


def shapley(x):
    # Dimensions bit 0: support, bit 1: product, bit 2: threshold draw.
    assert len(x)==8
    out=np.zeros((3,*x[0].shape))
    for order in permutations(range(3)):
        prev=0
        for j in order:
            new=prev|(1<<j)
            out[j]+=(x[prev]-x[new])/6
            prev=new
    np.testing.assert_allclose(out.sum(0),x[0]-x[7],atol=1.e-12,rtol=0)
    return out


def splitstats(obs,den,size,guard):
    s,t=partition(len(P),size)
    w=choose(aggregate(obs[0,0],den,s),guard)
    gains=[];fp=[]
    for bits in range(8):
        q=aggregate(obs[bits&1,bits>>2],den,t if bits&2 else s)
        d=advantage(q)
        gains.append(weighted(w,d[...,0]))
        fp.append(weighted(w,d[...,1]))
        if bits==7:
            regret=d[...,0].max(-1)-gains[-1]
            strict=(d[...,0]>EPS)
            success=weighted(w,strict)
    attrib=shapley(gains)
    if size==6:
        assert abs(attrib[1]).max()<1.e-10
    effects=dict(apparent=gains[0],bank=gains[1],product=gains[2],gate=gains[4],bank_gate=gains[5],
                 bank_product=gains[3],product_gate=gains[6],verified=gains[7],regret=regret,
                 fp_apparent=fp[0],fp_verified=fp[7],decay=gains[0]-gains[7],winner_plus=success,
                 via_bank=attrib[0],via_product=attrib[1],via_gate=attrib[2],bench=w[...,0])
    return {k:v.mean(1) for k,v in effects.items()}


def main():
    job=parents()[0]
    with np.load(parent_file(job,"panel.npz")) as z:
        den=z["denominators"]
        full=z["counts"][0]
    scores=[];values=[]
    for p in P:
        with np.load(parent_file(job,p+".npz")) as z:
            scores.append(z["scores"])
            values.append(z["rates"])
    x=np.stack(scores,axis=1)
    v=np.stack(values,axis=1)
    roster=np.arange(64)//8
    for f in range(8):
        assert not np.isfinite(x[f,:,:,roster==f]).any()
        actual=expected(x[f][:,:,roster!=f],v[f][:,:,roster!=f])
        np.testing.assert_allclose(actual,full[f],rtol=0,atol=1.e-10)
    rng=np.random.default_rng(SEED)
    panels=[];errors=[];details=[];stored={}
    for f in range(1,8):
        expired()
        use=(roster!=0)&(roster!=f)
        a=x[[0,f]][:,:,:,use]
        b=v[[0,f]][:,:,:,use]
        assert a.shape==(2,len(P),len(SHORT),48) and np.isfinite(b).all()
        exact=expected(a,b)
        draws=[drawidx(rng,B,48) for _ in range(2)]
        obs=np.stack([[evaluate(aa,bb,j) for j in draws] for aa,bb in zip(a,b)])
        diff=obs.mean((1,2))-exact
        errors.append(float(abs(diff).max()))
        stored[str(f)]=exact
        for key,z in (("full56",full[[0,f]]),("shared48",exact),("one30",None)):
            for n in SIZES:
                for guard in (False,True):
                    args=dict(fold=f,condition=key,size=n,guard=guard)
                    results=splitstats(obs if z is None else np.repeat(z[:,None,None],2,axis=1),den,n,guard)
                    panels.append(dict(**args,**{k:m.mean() for k,m in results.items()}))
                    for k in ("apparent","verified","decay","via_bank","via_product","via_gate"):
                        y=results[k]
                        if len(y)>1:
                            details.append(dict(**args,metric=k,mean=y.mean(),sd=y.std(ddof=1),
                                     se=y.std(ddof=1)/np.sqrt(len(y)),lower=np.quantile(y,.025),upper=np.quantile(y,.975)))
        print(f,errors[-1],flush=True)
    fields=["condition","size","guard"]
    by=pd.DataFrame(panels)
    table("panels.csv",panels)
    table("draws.csv",details)
    avg=by.drop(columns=["fold"]).groupby(fields,sort=False).mean().reset_index()
    avg.to_csv(OUT/"redraw.csv",index=False)
    np.savez_compressed(OUT/"shared.npz",**stored)
    save("summary.json",dict(inputs=parents(),seed=SEED,samples=B,mc_max_count_error=errors,
         conditional="Original reference vs seven. Conditional redraw shares a finite calibration candidate set across methods."))


if __name__=="__main__":
    main()
