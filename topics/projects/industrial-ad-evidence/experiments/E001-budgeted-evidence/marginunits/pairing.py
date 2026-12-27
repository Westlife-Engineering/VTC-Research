"""D56b. Pairing bounds at frozen margins, ties averaged when transferring between support sets."""
from collections import defaultdict
from functools import lru_cache
from math import comb
import numpy as np
import pandas as pd
from common import OUT,expired,save
from marginunits.units import units, PROB
from scorecard import parents,dump_metrics,metric

MC=512
SEED=5602
PLANS=("signed","risk","tiny","maximum")


@lru_cache(maxsize=None)
def binary(n,l,h,k):
    # Number of common successes if h uniformly placed among n, l earlier successes.
    inc=0.
    for common in range(max(0,h+l-n),min(l,h)+1):
        p=comb(l,common)*comb(n-l,h-common)/comb(n,h)
        inc+=p*(min(k,h-common)-max(0,k-n+l-common))
    return inc


def optimum(x,k):
    return np.sort(x,axis=-1)[...,x.shape[-1]-k:].sum(axis=-1)


def compare(lo,hi,u,across,rng):
    delta=hi-lo
    n=len(u); k=int(u.sum())
    rate=k/n
    base=rate*delta.sum()
    pre=np.sort(lo); post=np.sort(hi)
    joint=post-pre; opp=post[::-1]-pre
    oracle=optimum(delta,k)-base
    smallest=optimum(joint,k)-base
    largest=optimum(opp,k)-base
    assert -1.e-10<=smallest<=oracle+1.e-10 and oracle<=largest+1.e-10
    uniform=lo.sum()+base
    avoid=rate*lo.sum()-u@lo
    target=u@hi-rate*hi.sum()
    real=lo.sum()+u@delta
    assert abs(real-uniform-avoid-target)<1.e-10
    independent=(hi[:,None]-lo[None,:])
    if np.all((delta==0)|(abs(delta)==1)) and np.all(np.isin(np.r_[lo,hi],[0,1])):
        shuffle=binary(n,int(lo.sum()),int(hi.sum()),k)-base
        sem=0.
    elif smallest+1.e-12>=largest:
        shuffle=smallest
        sem=0.
    else:
        sample=hi[rng.random((MC,n)).argsort(1)]-lo
        val=optimum(sample,k)-base
        shuffle=val.mean()
        sem=val.var()/MC
    assert smallest-1.e-10<=shuffle<=largest+1.e-10
    # Transfer selection into another support without relabelling groups.
    if k:
        threshold=np.sort(delta)[-k]
        winners=delta>threshold
        same=delta==threshold
        choose=winners+same.astype(float)*(k-winners.sum())/same.sum()
    else:
        choose=np.zeros(n)
    assert abs(choose.sum()-k)<1.e-10 and abs((choose-rate)@delta-oracle)<1.e-10
    diff=across[:,:,1]-across[:,:,0]
    trans=diff@(choose-rate)
    held=diff@(u.astype(float)-rate)
    result=dict(n=n,k=k,active=n if k and k<n else 0,real=real,uniform=uniform,low=lo.sum(),high=hi.sum(),
             gain=real-uniform,avoid=avoid,target=target,oracle=oracle,oracle_min=smallest,oracle_max=largest,
             shuffle=shuffle,mc_var=sem,transfer=trans.mean(),real_transfer=held.mean())
    for name,v in (("actual",delta),("random",independent),("sorted",joint),("opposite",opp)):
        out={"plus":np.maximum(v,0).sum(),"minus":np.maximum(-v,0).sum(),"energy":(v*v).sum()}
        weight=n/v.size
        assert abs(weight*(out["plus"]-out["minus"])-delta.sum())<1.e-9
        for field,value in out.items():
            result[name+"_"+field]=value*weight
    return result,trans,held


def make(acts,col,mx):
    z=np.stack([mx["98"],mx["392"]],1)
    n=len(z)-56
    ends={}
    for loc in ("center","vh"):
        q=np.stack([col[loc]["98"],col[loc]["392"]],1)
        t=q*(z[:n]>0)
        for plan in PLANS:
            b=np.where(acts[plan][n:],z[n:,1],z[n:,0])
            k=(b[None,None,:]>=z[:n,:,None]).sum(2)
            ends[plan,"T_"+loc]=t
            ends[plan,"R_"+loc]=q*PROB[0,k]
    return ends


def main():
    source,model=parents()[:2]
    data=defaultdict(dict)
    for meta,ix,risk,acts,col,mx,_,_ in units(source,model):
        meta=meta.copy()
        fold=meta.pop("fold")
        data[tuple(meta.values())][fold]=ix,risk,acts,col,make(acts,col,mx)
    checks=[];pairs=[];rows=[]
    rng=np.random.default_rng(SEED)
    for (rep,p,side),views in data.items():
        expired()
        for fold,(ix,risk,acts,col,ends) in views.items():
            others=[f for f in sorted(views) if f!=fold]
            assert len(others)==7
            for f in others:
                np.testing.assert_array_equal(ix,views[f][0])
                np.testing.assert_array_equal(col["tiny"],views[f][3]["tiny"])
            n=len(ix)
            order=np.lexsort((ix,-risk))
            thirds=3*np.argsort(order)//n
            for (plan,endpoint),values in ends.items():
                allstates=np.stack([views[f][4][plan,endpoint] for f in others])
                u=acts[plan][:n]
                key=dict(rep=rep,product=p,side=side,fold=fold,plan=plan,endpoint=endpoint)
                for scheme,tags in (("risk",thirds),("risk_class",thirds*2+col["tiny"])):
                    score=0.; total=np.zeros((7,2))
                    for tag in np.unique(tags):
                        g=tags==tag
                        row,trans,held=compare(values[g,0],values[g,1],u[g],allstates[:,g,:],rng)
                        rows.append(dict(**key,scheme=scheme,bin=int(tag),tiny=col["tiny"][g].sum(),**row))
                        total[:,0]+=trans
                        total[:,1]+=held
                        score+=row["real"]
                    for f,(oracle,actual) in zip(others,total):
                        pairs.append(dict(**key,scheme=scheme,target_fold=f,transfer=oracle,real_transfer=actual))
                    assert abs(score-np.where(u,values[:,1],values[:,0]).sum())<1.e-9
                    checks.append(dict(**key,scheme=scheme,score=score))
    f=pd.DataFrame(rows)
    f.to_csv(OUT/"strata.csv",index=False)
    keys=["rep","plan","endpoint","scheme"]
    g=f.drop(columns=["product","side","bin"]).groupby(keys+["fold"],as_index=False).sum()
    assert (g.n==506).all() and (g.k==169).all() and (g.tiny==213).all()
    g.to_csv(OUT/"folds.csv",index=False)
    s=g.groupby(keys).mean().drop(columns="fold")
    for field in ("gain","oracle","transfer","real_transfer","target","avoid"):
        s[field+"_wins"]=g.groupby(keys)[field].apply(lambda a:(a>1.e-9).sum())
        s[field+"_other"]=g[g.fold>0].groupby(keys)[field].mean()
    s["mc_se"]=(s.mc_var/8)**.5
    s=s.reset_index()
    s.to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"pairs.csv",index=False)
    diff=s[s.scheme=="risk"].real.to_numpy()-s[s.scheme=="risk_class"].real.to_numpy()
    assert abs(diff).max()<1.e-9
    dump_metrics([metric("DINO56b","six-dev",".".join(str(r[c]) for c in keys),"within_gain",r["gain"],
                         "items","summary.csv") for r in s.to_dict("records")])
    save("summary.json",dict(inputs=parents(),strata=len(f),checks=len(checks),seed=SEED,draws=MC,
                             method="Exact binary random oracle, Monte Carlo for fractional payoffs only."))


if __name__=="__main__":
    main()
