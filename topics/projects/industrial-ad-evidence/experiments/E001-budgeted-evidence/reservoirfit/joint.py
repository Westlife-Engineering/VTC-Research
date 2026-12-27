"""DINO29e5. Symmetric rank products and normalized sum controls."""
from collections import defaultdict
import csv
import numpy as np
from common import expired,save,sha,parent_file
from contrast.score import P
from scorecard import parents,read,table,dump_metrics,metric
from reservoirfit.compare import assets,fields,probabilities,describe
from reservoirfit.rank import direct,product_rank,standardized,verify

CUTOFFS=(2,3)
N=64


def indicators(a,y,tiny,call,early,ref,ambiguity,low):
    return dict(micro=(a&tiny).sum(-1),fp=(a&~y).sum(-1),tp=(a&y).sum(-1),
          gain=(a&~ref&tiny).sum(-1),lost=(~a&ref&tiny).sum(-1),
          rescued=(a&~low&tiny).sum(-1),discarded=(~a&low&tiny).sum(-1),
          calls=call.sum(-1),normal_calls=(call&~y).sum(-1),tiny_calls=(call&tiny).sum(-1),
          early_pos=early.sum(-1),early_micro=(early&tiny).sum(-1),tie_excluded=ambiguity.sum(-1),
          tie_tiny=(ambiguity&tiny).sum(-1),tie_fp=(ambiguity&~y).sum(-1))


def one(raw,y,tiny):
    assert raw.shape[1]==N+len(y)
    # Ordering: B48, T16, then queries.
    fit=raw[:,:N,:][:,:,[0,2]]
    test=raw[:,N:,:][:,:,[0,2]]
    z=product_rank(fit,test)
    for j in range(0,len(raw),16):
        for i in (0,len(y)-1):
            assert direct(np.concatenate([fit[j],test[j,i:i+1]]))[-1]==z["product"][j,i]
    compiled=defaultdict(list)
    for j in range(0,len(raw),32):
        part=standardized(fit[j:j+32],test[j:j+32])
        for k,v in part.items():
            compiled[k].append(v)
    z.update({k:np.concatenate(v) for k,v in compiled.items()})
    baselines=fields(raw,48)
    for k in CUTOFFS:
        zero=np.zeros_like(z["product"],bool)
        for name in ("low","high","product","zmean","zclip"):
            flags=z[name]<=k
            early=zero
            amb=zero
            calls=~zero if name.startswith("z") else zero
            if name=="product":
                calls=(z["best"]<=k)&(k<z["worst"])
                early=z["worst"]<=k
                amb=(z["strict"]<=k)&(k<z["product"])
                assert np.array_equal(early|(calls&flags),flags)
            out=indicators(flags,y,tiny,calls,early,z["high"]<=k,amb,z["low"]<=k)
            yield (k,name),0.,{key:v[:,None] for key,v in out.items()}
        # One product-level coin per split makes these thresholds have expected rank k/65.
        floor,remainder=divmod(49*k,65)
        for name,s in baselines.items():
            if name=="588":
                continue
            thresholds=np.sort(s[:,:48])[:,[-floor,-floor-1],None]
            flags=s[:,None,N:]>thresholds
            calls=np.full(flags.shape,name=="mean")
            early=np.zeros_like(flags)
            if name=="bound":
                x=baselines["280"][:,None,N:]
                calls=(x-1.5<=thresholds)&(thresholds<x+1.5)
                early=x-1.5>thresholds
                assert np.array_equal(early|(calls&flags),flags)
            out=indicators(flags,y,tiny,calls,early,(z["high"]<=k)[:,None],
                           np.zeros_like(flags),(z["low"]<=k)[:,None])
            yield (k,"split_"+name),remainder/65,out


def reduce(key,part,den,local):
    cutoff,arm=key
    q=part[0][0]
    assert all(item[0]==q for item in part)
    ix,w=probabilities(q)
    data={name:np.stack([a[name][:,ix[:,i]] for i,(_,a) in enumerate(part)],2)
          for name in part[0][1]}
    r=dict(arm=arm,k=cutoff,prob=q)
    for name,d in data.items():
        describe(r,name,d.sum(2),w)
    for key,v in den.items():
        value=data[key]/v[None,None,:]
        describe(r,key+"_macro",value.mean(2),w)
    fp=data["fp"]
    micro=data["micro"]
    describe(r,"worst_fp",(fp/den["fp"]).max(2),w)
    describe(r,"worst_recall",(micro/den["micro"]).min(2),w)
    def avg(a):
        return (a[1:]@w).mean()
    r["all5"]=avg((fp/den["fp"]<=.05).all(2))
    r["all10"]=avg((fp/den["fp"]<=.10).all(2))
    r["fp11"]=avg(fp.sum(2)<=11)
    for count in (140,150,160):
        r["fp11_micro"+str(count)]=avg((fp.sum(2)<=11)&(micro.sum(2)>=count))
    j=P.index("tape")
    r["tape2_33"]=avg((fp[:,:,j]<=2)&(micro[:,:,j]>=33))
    for i,p in enumerate(P):
        o=dict(product=p,arm=arm,k=cutoff,neg=den["fp"][i],pos=den["tp"][i],tiny=den["micro"][i])
        for name,d in data.items():
            describe(o,name,d[:,:,i],w)
        o["fpr_5"]=avg(fp[:,:,i]<=.05*den["fp"][i])
        local.append(o)
    return r


def main():
    checked=verify()
    prior,pool,first,last,control=parents()[:5]
    assert read(prior)["pool"]==pool and sha(parent_file(pool,"pool.jsonl").read_bytes())==read(pool)["sha256"]
    assert read(control)["jobs"]==[first,last]
    bins=defaultdict(list)
    denom=[]
    for p in P:
        expired()
        x,y,tiny=assets(p,prior,[first,last])
        denom.append(dict(micro=tiny.sum(),tp=y.sum(),fp=(~y).sum()))
        for key,q,part in one(x[16],y,tiny):
            bins[key].append((q,part))
    den={k:np.array([a[k] for a in denom]) for k in denom[0]}
    assert (den["micro"].sum(),den["tp"].sum(),den["fp"].sum())==(213,275,231)
    by=[]
    total=[reduce(key,v,den,by) for key,v in bins.items()]
    for k in CUTOFFS:
        row={a["arm"]:a for a in total if a["k"]==k}
        for v in row.values():
            assert np.isclose(v["micro"]-row["high"]["micro"],v["gain"]-v["lost"])
            assert np.isclose(v["micro"]-row["low"]["micro"],v["rescued"]-v["discarded"])
    table("ranks.csv",total);table("ranks_by.csv",by)
    table("products.csv",[r for r in by if r["arm"] in ("high","product","split_bound")])
    dump_metrics([metric("DINO29e5","six-dev",r["arm"]+"."+str(r["k"]),"micro",r["micro"],"count","ranks.csv") for r in total])
    save("summary.json",dict(jobs=[first,last],prior=prior,cutoffs=CUTOFFS,base=control,checks=checked,
        controls="low/high ranks; zmean and zclip jointly normalized, 65 symmetric scores including query.",
        split="T16 normalize, B48 k/65 via product-specific adjacent cutoffs, conservative on ties.",
        early="Only product and split_bound can short-circuit. Others always read one or two views.",
        reference="gain/lost vs high, rescued/discarded vs low. Ties shown only for rank product.",
        guarantee="No deployment error-control claims under source changes. Development only."))


if __name__=="__main__":
    main()
