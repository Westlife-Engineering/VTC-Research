"""DINO37g. Choose a detail budget with the common B3 prefix only."""
from collections import defaultdict
from functools import lru_cache
from math import comb
import numpy as np
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from evidence.verify import groups
from reexpand.propose import NAMES
from reexpand.stage import Route
from scale.score import alerts
from scorecard import parents,read,table,metric,dump_metrics,roc_weights
from subpatch.stratify import signed_law


def options():
    # Each pair starts from the same B3 decisions. "late" expands just after B12.
    def a(stop,k,rep="phase",end=11):
        return Route(784,stop,3,end,k,rep)
    return {
        "phase11":(a(11,98),a(11,392)),
        "mean11":(a(11,98,"mean"),a(11,392,"mean")),
        "mean12":(a(12,98,"mean"),a(12,392,"mean")),
        "phase12":(a(12,98),a(12,392)),
        "cross11":(a(11,98),a(11,392,"mean")),
        "cross12":(a(12,98),a(12,392,"mean")),
        "late":(a(12,98,end=12),a(12,392,end=12)),
        "lateMean":(a(12,98,end=12),a(12,392,"mean",12)),
        "depth":(a(12,98,end=12),a(11,392,"mean")),
        "restored":(a(12,98,end=12),a(12,392,"mean")),
        "full11":(a(11,98),Route(784,11)),
        "full12":(a(12,98,end=12),Route(784,12)),
    }


def signals(x):
    assert x.ndim==2 and x.shape[1]==784 and np.isfinite(x).all()
    order=np.argsort(-x,axis=1,kind="stable")
    z=np.take_along_axis(x,order,axis=1).astype(float)
    y,a=np.divmod(order[:,:8],28)
    distance=(y-y[:,:1])**2+(a-a[:,:1])**2
    # A 3x3 exclusion is used for the second, non-adjacent peak.
    u,v=np.divmod(order,28)
    valid=np.maximum(abs(u-u[:,:1]),abs(v-v[:,:1]))>1
    other=valid.argmax(1)
    i=np.arange(len(z))
    background=z[:,391]
    high=z[:,0]
    limit=.5*(high+background)
    return dict(max=high,mean=z.mean(1),gap=high-z[:,1],contrast=high-background,
        area=(z>limit[:,None]).sum(1),wide=z[:,97]-background,
        concentration=(high-z[:,7])/np.maximum(high-background,1.e-6),
        spread=distance[:,1:].mean(1),separation=distance[:,1],
        clear=high-z[i,other],tail=z[:,7]-z[:,31])


def gates(fields,dev,ids):
    size=len(ids)
    assert dev.start==16 and dev.stop<=size
    n=dev.stop-16
    plans={}
    for v in (False,True):
        plans["fixed."+str(int(v))]=(np.full(size,v),None)
    hashes=np.array([sha(("DINO37g/"+v).encode()) for v in ids[dev]])
    for key,raw in fields.items():
        for sign in (1,-1):
            label=key+("High" if sign>0 else "Low")
            x=raw*sign
            rank=np.lexsort((hashes,-x[dev]))
            thresholds=np.sort(x[:16])
            for q in (4,8,12):
                take=np.zeros(size,bool)
                take[16+rank[:n*q//16]]=True
                plans[f"quota.{label}.{q}"]=(take,None)
                boundary=thresholds[-q]
                plans[f"online.{label}.{q}"]=(x>boundary,float(boundary))
    return plans


def choose(n,k):
    return comb(n,k) if 0<=k<=n else 0


@lru_cache(None)
def joint_weights(n,m,c):
    # Conditional on whether a focal positive was routed to b (c=1), sum
    # unconditionally over all choose(n,k) assignments, including the focal.
    return np.array([[choose(n-1-m,k-c-b)/comb(n,k) for b in range(m+1)] for k in range(n+1)])


def exact_m(n,negative,positive,m=14):
    """Expected per-positive probability for uniform k assignments, all k.

    For each focal prediction and each negative accumulate valid m-subsets
    with b assigned to the second route. Scores are fixed independently of
    the assignment. Ties with controls fail. The focal is not a negative.
    """
    assert negative.shape[1]==positive.shape[1]==2 and n>=len(negative)+len(positive) and m<=len(negative)
    out=np.empty((n+1,len(positive),2))
    for c in (0,1):
        ok=positive[:,c,None,None]>negative[None,:,:]
        poly=np.zeros((len(positive),m+1,m+1))
        poly[:,0,0]=1.
        for j in range(len(negative)):
            old=poly[:,:-1,:].copy()
            poly[:,1:]+=old*ok[:,j,0,None,None]
            poly[:,1:,1:]+=old[:,:,:-1]*ok[:,j,1,None,None]
        out[:,:,c]=joint_weights(n,m,c)@(poly[:,m,:].T/comb(len(negative),m))
    assert (out>=0).all() and (out.sum(2)<=1+1.e-10).all()
    for k,c in ((0,0),(n,1)):
        np.testing.assert_allclose(out[k].sum(1),alerts(positive[:,c,None]>negative[:,c],m))
    return out


def labels(rows):
    return np.asarray([r["label"] for r in rows],bool),np.asarray([r["tiny"] for r in rows],bool)


def evaluate(rows,pair,margins,quality,plans):
    n=len(rows)
    pos,tiny=labels(rows)
    assert np.all(~tiny|pos)
    m=exact_m(n,margins[~pos],margins[tiny])
    ret={}
    f=margins>0
    raw=dict(micro=tiny[:,None]*f,fp=(~pos[:,None])*f,tp=pos[:,None]*f,
             hit=f*quality[:,:,0],half=f*quality[:,:,1],cover=f*quality[:,:,2],
             pure=quality[:,:,1],all_half=f*quality[:,:,3],ends=f*quality[:,:,7])
    base={key:val[:,0].sum() for key,val in raw.items()}
    diffs={key:val[:,1].astype(float)-val[:,0] for key,val in raw.items()}
    pmfs={}
    for key,(all_take,cut) in plans.items():
        take=all_take[16:16+n]
        k=int(take.sum())
        arm=np.arange(n),take.astype(int)
        score=margins[arm]
        y=quality[arm]
        mass=alerts(score[tiny,None]>score[~pos],14)
        roc=roc_weights(score,np.flatnonzero(~pos))[tiny]
        prob=m[k]
        weight=.5 if not n else k/n
        r=dict(selected=k,n=n,normal_selected=take[~pos].sum(),tiny_selected=take[tiny].sum(),
               selected_fit=all_take[:16].sum(),cut=cut,positions=sum(
                    route.depth_cost*sz for route,sz in zip(pair,(n-k,k),strict=True)),
               pairs=sum(route.attention_cost*sz for route,sz in zip(pair,(n-k,k),strict=True)))
        for prefix,b in (("m14",mass),("roc05",roc)):
            r[prefix]=b.mean()
            r[prefix+"_half"]=(b*y[tiny,1]).mean()
            r[prefix+"_cover"]=(b*y[tiny,2]).mean()
        r["random_m14"]=prob.sum(1).mean()
        r["random_m14_half"]=(prob*quality[tiny,:,1]).sum(1).mean()
        r["random_m14_cover"]=(prob*quality[tiny,:,2]).sum(1).mean()
        for a,delta in diffs.items():
            r[a]=base[a]+delta[take].sum()
            r["random_"+a]=base[a]+weight*delta.sum()
            if a in ("half","fp","micro"):
                r[a+"_up"]=(delta[take]>0).sum()
                r[a+"_down"]=(delta[take]<0).sum()
                high=sorted(delta,reverse=a!="fp")[:k]
                r["best_"+a]=base[a]+sum(high)
        if k not in pmfs:
            pmfs[k]=signed_law(diffs["half"],k)
        ret[key]=(r,pmfs[k],base["half"])
    return ret


def margin(s):
    t=s[:16]
    return (s-t.max())/t.std()


def assemble(p,early,source):
    rows,h,_,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    assert read(source,p+".json")["ids"]==ids
    assert read(early,p+".json")["ids"]==[r["id"] for r in refs]+ids
    x=np.load(parent_file(early,p+".npy"))[8:,NAMES.index("aligned")]
    sel=slice(16,len(rows))
    fields=signals(x)
    plans=gates(fields,sel,ids)
    save(p+".json",dict(ids=ids,policies=list(plans)))
    np.savez_compressed(OUT/(p+".npz"),**fields,take=np.stack([q[0] for q in plans.values()]))
    routes={r.name for pair in options().values() for r in pair}
    with np.load(parent_file(source,p+".npz")) as f:
        score={k:margin(f[k+".s"])[sel] for k in routes}
        quality={k:f[k+".quality"][:,1,1,:] for k in routes}
    out={}
    for key,pair in options().items():
        expired()
        xy=np.stack([score[r.name] for r in pair],1)
        q=np.stack([quality[r.name] for r in pair],1)
        out[key]=evaluate(rows[sel],pair,xy,q,plans)
    print(p,len(rows)-16,len(out),len(plans),flush=True)
    return out


def aggregate(data):
    by=[];macro=[]
    for k in data[P[0]]:
        for policy in data[P[0]][k]:
            label=k+"."+policy
            items=[data[p][k][policy] for p in P]
            d=[s[0] for s in items]
            by.extend([dict(product=p,arm=label,**row) for p,row in zip(P,d,strict=True)])
            a=dict(arm=label,pair=k,policy=policy,mode=policy.split(".")[0])
            for name in d[0]:
                if name=="cut":
                    continue
                vals=np.array([r[name] for r in d])
                a[name]=vals.mean() if name.startswith(("roc","m14","random_m14")) else vals.sum()
                if name in ("positions","pairs"):
                    a[name]/=sum(r["n"] for r in d)
            for u in ("half","micro","fp","m14","m14_half","m14_cover","pure","all_half","cover"):
                delta=np.array([r[u]-r["random_"+u] for r in d])
                a["gain_"+u]=a[u]-a["random_"+u]
                if u in ("half","m14_half"):
                    a["positive_"+u]=(delta>1.e-9).sum()
                    a["worst5_"+u]=(delta.sum()-delta.max())/(5 if u.startswith("m14") else 1)
            law=np.array([1.])
            for _,pmf,_ in items:
                law=np.convolve(law,pmf)
            scale=np.arange(len(law))-a["selected"]+sum(s[2] for s in items)
            assert np.isclose(law.sum(),1) and np.isclose(scale@law,a["random_half"])
            a["half_q05"],a["half_q95"]=scale[np.searchsorted(law.cumsum(),[.05,.95])]
            a["equal_or_better"]=law[scale>=a["half"]].sum()
            macro.append(a)
    return by,macro


def main():
    source,early=parents()[:2]
    assert read(early)["depth"]==3 and read(early)["names"]==list(NAMES)
    by,macro=aggregate({p:assemble(p,early,source) for p in P})
    table("by.csv",by)
    table("macro.csv",macro)
    for mode in ("online","quota","fixed"):
        table(mode+".csv",[r for r in macro if r["mode"]==mode])
    dump_metrics([metric("DINO37g","six-dev",r["arm"],"m14_half",r["m14_half"],"ratio","macro.csv")
                  for r in macro if r["mode"]=="fixed"])
    save("summary.json",dict(source=source,early=early,arms=len(macro),products=P,
          pairs={k:[r.name for r in v] for k,v in options().items()},
          alert="Each route uses strict score > its T16 maximum. Ranking by (score - max) / population sd of T16.",
          quota="All development items per product. Floor q/16, hash ties. Retrospective.",
          online="Strictly exceed the q-th largest signed prefix statistic in T16. Does not consume unseen outcomes.",
          random="Exactly uniform k of n for each product including normal and all positive items. Shared assignment affects m14 normals.",
          limits="Per-target best uses label and both outcomes separately. No feasible joint claim. No latency from proxy work."))


if __name__=="__main__":
    main()
