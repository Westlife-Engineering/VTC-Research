"""DINO29e4b. Paired fixed-budget splits. One cutoff coin per product."""
from itertools import product
import csv
import numpy as np
from common import expired,save,parent_file,sha
from contrast.score import P
from scorecard import parents,read,table,metric,dump_metrics
from reservoirfit.allocate import STAGES,VIEWS,SEED

REPEAT=256
ARMS=("280","588","784","mean","bound")
POLICIES=("self","common16","max","near","random")
PAIRS=(("280","mean"),("784","mean"),("mean","bound"),("784","bound"))


def assets(p,prior,blocks):
    with np.load(parent_file(prior,p+".npz")) as a:
        y=a["positive"]
        tiny=a["tiny"]
    data={m:[] for m in STAGES}
    seed=np.random.SeedSequence(SEED).spawn(len(P))[P.index(p)]
    order=np.random.default_rng(seed).random((REPEAT,64)).argsort(axis=1,kind="stable")
    assert len(np.unique(order,axis=0))==REPEAT
    for block,(start,count) in zip(blocks,[(0,64),(64,192)],strict=True):
        b=read(block)
        assert (b["start"],b["count"],b["prior"])==(start,count,prior)
        with np.load(parent_file(block,p+".npz")) as x:
            assert np.array_equal(x["order"][1:],order[start:start+count])
            for m in STAGES:
                values=x[str(m)]
                assert values.shape==(count+1,80-m+len(y),len(VIEWS))
                if start:
                    assert np.array_equal(values[0],data[m][0][0])
                    values=values[1:]
                data[m].append(values)
    return {m:np.concatenate(v) for m,v in data.items()},y,tiny


def rank(n,policy):
    if policy=="random":
        j,r=divmod(n+1,17)
        return j,r/17
    if policy=="near":
        return round((n+1)/17),0.
    return 1,0.


def probabilities(p):
    ids=np.array(list(product((0,1),repeat=len(P))),int) if p else np.zeros((1,len(P)),int)
    q=np.prod(np.where(ids,p,1.-p),axis=1)
    np.testing.assert_allclose(q@ids,p,atol=1e-12)
    assert np.isclose(q.sum(),1.)
    return ids,q


def fields(raw,n):
    norm=raw[:,n:n+16]
    z=(raw-norm.mean(1,keepdims=True))/norm.std(1,keepdims=True)
    assert np.isfinite(z).all()
    x,g,h=np.moveaxis(z,2,0)
    v=.5*(x+h)
    return dict(zip(ARMS,(x,g,h,v,np.clip(v,x-1.5,x+1.5)),strict=True))


def cuts(z,n,rule):
    if rule=="self":
        source=z[:,n:n+16]
    elif rule=="common16":
        source=z[:,n-16:n]
    else:
        source=z[:,:n]
    k,p=rank(n,rule)
    x=np.sort(source,axis=1)
    return x[:,[-k,-k-1]] if p else x[:,[-k]]


def panel(f,n,rule,y,tiny):
    t={k:cuts(z,n,rule)[:,:,None] for k,z in f.items()}
    s={k:z[:,None,n+16:] for k,z in f.items()}
    alert={k:s[k]>t[k] for k in ARMS}
    out={}; diffs={}
    first=s["280"]
    for k,a in alert.items():
        call=(first-1.5<=t[k])&(t[k]<first+1.5) if k=="bound" else np.full(a.shape,k=="mean")
        if k=="bound":
            assert np.array_equal(np.where(call,a,first>t[k]),a)
        out[k]=dict(micro=(a&tiny).sum(-1),tp=(a&y).sum(-1),fp=(a&~y).sum(-1),
                    calls=call.sum(-1),negative_calls=(call&~y).sum(-1),
                    ties=(s[k]==t[k]).sum(-1),cut=t[k][...,0])
    for a,b in PAIRS:
        z={}
        for name,mask in (("micro",tiny),("fp",~y),("tp",y)):
            u,v=alert[a],alert[b]
            gain=(~u&v&mask).sum(-1)
            loss=(u&~v&mask).sum(-1)
            own=out[b][name]-out[a][name]
            assert np.array_equal(gain-loss,own)
            # Other methods' cutoffs are diagnostic hybrids on standardized scales.
            cross=((s[b]>t[a])&mask).sum(-1)-((s[a]>t[b])&mask).sum(-1)
            z[name]=own
            z[name+"_up"]=gain;z[name+"_down"]=loss
            z[name+"_score"]=.5*(own+cross);z[name+"_cut"]=.5*(own-cross)
        diffs[a,b]=z
    return out,diffs


def describe(r,key,val,w):
    u=np.asarray(val)
    assert u.shape==(REPEAT+1,len(w))
    r[key+"_original"]=u[0]@w
    a=u[1:]
    mu=(a@w).mean()
    r[key]=mu
    r[key+"_sd"]=np.sqrt((((a-mu)**2)@w).mean())
    r[key+"_split_sd"]=(a@w).std()
    order=np.argsort(a.ravel(),kind="stable")
    mass=np.broadcast_to(w,a.shape).ravel()[order]/REPEAT
    vals=a.ravel()[order]
    r[key+"_lo"],r[key+"_hi"]=vals[np.searchsorted(mass.cumsum(),[.05,.95])]


def combine(panels,ix):
    return {k:np.stack([p[k][:,ix[:,i]] for i,p in enumerate(panels)],2) for k in panels[0]}


def reduce(panel_data,base,ix,w,denom,local):
    data=combine(panel_data,ix)
    r=base.copy()
    for name,arr in data.items():
        if name=="cut":
            continue
        describe(r,name,arr.sum(2),w)
    for name in ("micro","fp","tp"):
        frac=data[name]/denom[name][None,None,:]
        describe(r,name+"_macro",frac.mean(2),w)
        r[name+"_rate"]=r[name]/denom[name].sum()
    def chance(event):
        return (event[1:].astype(float)@w).mean()
    f=data["fp"];m=data["micro"]
    r["all5"]=chance((f/denom["fp"]<=.05).all(2))
    r["fp11_micro160"]=chance((f.sum(2)<=11)&(m.sum(2)>=160))
    r["fp16_micro160"]=chance((f.sum(2)<=16)&(m.sum(2)>=160))
    r["tape2_33"]=chance((f[:,:,P.index("tape")]<=2)&(m[:,:,P.index("tape")]>=33))
    describe(r,"max_fpr",(f/denom["fp"]).max(2),w)
    describe(r,"worst_micro",(m/denom["micro"]).min(2),w)
    for i,p in enumerate(P):
        o=dict(**base,product=p,neg=denom["fp"][i],positive=denom["tp"][i],tiny=denom["micro"][i])
        for name,x in data.items():
            describe(o,name,x[:,:,i],w)
        local.append(o)
    return r


def contrast(panels,base,ix,w,local):
    data=combine(panels,ix)
    r=base.copy()
    for name,a in data.items():
        x=a.sum(2)
        if "_" not in name:
            describe(r,name,x,w)
        else:
            r[name]=(x[1:]@w).mean()
            r[name+"_original"]=x[0]@w
    gain=data["micro"][1:].sum(2)
    delta=data["fp"][1:].sum(2)
    r["more_micro"]=((gain>0)@w).mean()
    r["more_micro_no_more_fp"]=(((gain>0)&(delta<=0))@w).mean()
    r["less_micro_no_less_fp"]=(((gain<0)&(delta>=0))@w).mean()
    for i,p in enumerate(P):
        o=dict(**base,product=p)
        for name,v in data.items():
            o[name]=(v[1:,:,i]@w).mean()
            o[name+"_original"]=v[0,:,i]@w
        local.append(o)
    return r


def main():
    prior,pool,first,last,control=parents()[:5]
    assert read(prior)["pool"]==pool and sha(parent_file(pool,"pool.jsonl").read_bytes())==read(pool)["sha256"]
    assets_by=[assets(p,prior,[first,last]) for p in P]
    den=dict(micro=np.array([t.sum() for _,_,t in assets_by]),tp=np.array([y.sum() for _,y,_ in assets_by]),
             fp=np.array([(~y).sum() for _,y,_ in assets_by]))
    assert (den["micro"].sum(),den["tp"].sum(),den["fp"].sum())==(213,275,231)
    all_rows=[];effects=[]; products=[]; pair_products=[]
    with parent_file(control,"exact.csv").open() as f:
        ref={r["arm"]:r for r in csv.DictReader(f) if r["n"]=="56" and r["k"]=="3"}
    for m in STAGES:
        expired()
        n=64-m
        work=[(fields(v[m],n),y,t) for v,y,t in assets_by]
        for rule in POLICIES:
            k,p=rank(n,rule)
            ix,w=probabilities(p)
            keys=dict(m=m,n=n,policy=rule,k=k,mix=p)
            part=[panel(f,n,rule,y,t) for f,y,t in work]
            for arm in ARMS:
                r=reduce([v[0][arm] for v in part],dict(**keys,arm=arm),ix,w,den,products)
                if m==8 and rule in ("near","self"):
                    q=ref[dict(zip(ARMS,("280b12","588b12f","784b12f","mean","bound"),strict=True))[arm]]
                    for name in ("micro","tp","fp","calls","calls_neg"):
                        key="negative_calls" if name=="calls_neg" else name
                        assert r[key+"_original"]==float(q[name+("_old" if rule=="self" else "")])
                all_rows.append(r)
            for a,b in PAIRS:
                effects.append(contrast([v[1][a,b] for v in part],dict(**keys,start=a,end=b),ix,w,pair_products))
    for name,rows in (("summary",all_rows),("effects",effects),("products",products),("paired_products",pair_products)):
        table(name+".csv",rows)
    table("main.csv",[r for r in all_rows if r["arm"] in ("bound","784")])
    table("gap.csv",[r for r in effects if r["start"]=="784" and r["end"]=="bound"])
    dump_metrics([metric("DINO29e4","six-dev",str(r["m"])+"."+r["arm"],"expected_micro",r["micro"],
        "count","summary.csv") for r in all_rows if r["policy"]=="random"])
    save("summary.json",dict(jobs=[first,last],prior=prior,control=control,seed=SEED,n=REPEAT,
       policies="self uses T16, common16 uses last 16, max/near/random use all n. Mix is probability of kth+1 largest.",
       raw="Original order separate, never pooled. Independent products, same permutations and coin across arms within product.",
       uncertainty="sd and tails over split and product-level coins, split_sd over conditional means. Exact enumeration per split.",
       action="Full binary score at actual cutoff. Only bound may skip high. One-stage controls never make a second call.",
       decomposition="end minus start. Average two paths replacing score and threshold in alternate order. Hybrids are diagnostic."))


if __name__=="__main__":
    main()
