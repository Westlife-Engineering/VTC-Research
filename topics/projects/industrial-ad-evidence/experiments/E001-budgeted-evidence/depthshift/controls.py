"""D41c. Cross the rule with shape and matched allocation. No model refitting."""
import csv
import numpy as np
from common import expired,save,parent_file
from contrast.score import P
from depthshift.score import trials
from depthshift.policy import outcomes,domains,LEVEL
from evidence.verify import groups
from reservoir.guard import scores,targets
from reviewpath.cpu import Review
from scorecard import parents,read,table
from validationcost.quota import rank
from validationcost.law import ranklaw
from validationcost.compare import aggregate

OPTIONS=("far11","display11","union11")
SHAPES=("normal","low_circle","high_circle","circle","low_axis")
FAMILIES=("8x0","8x1","8x2","8x3","8x4","8x5","8x6","8x7","32x0","32x1")


def inputs(d,original,p,k,truth,engine,cache):
    n=len(d["y"])
    with np.load(parent_file(original,p+".npz")) as f:
        low=f[f"lo.{k}.z"][16:16+n,:,4]
        np.testing.assert_allclose(d["x"][:n],low.mean(1),rtol=0,atol=1.e-10)
        gap=abs(low[:,0]-low[:,1])
        raw=f[f"lo.{k}.ix"][16:16+n]
    dy,dx=np.divmod(raw,20)
    primary=(dy[:,0]-dy[:,1])**2+(dx[:,0]-dx[:,1])**2
    np.testing.assert_array_equal(primary*1024**2>(20*100)**2,d["far"][:n])
    site=d["sites"][:,0]
    y,x=np.divmod(site,300)
    display=(y[:,0]-y[:,1])**2+(x[:,0]-x[:,1])**2
    np.testing.assert_array_equal(display*1024**2*np.pi>4096*300**2,d["display"][:n])
    pixel={}
    for j,side,arm in ((0,300,"low"),(3,840,"high")):
        for shape in ("circle","axis"):
            score=np.zeros((n,2))
            for i,m in truth.items():
                if not d["tiny"][i]:
                    continue
                pair=d["sites"][i,j]
                key=(i,side,*pair,shape)
                if key not in cache:
                    values=engine(pair,side,shape,2048)
                    cache[key]=scores(values,m,True)[1,1:3]
                score[i]=cache[key]
            pixel[arm+"_"+shape]=score
        pixel[arm]=d["values"][:,j,1,1:3]
        choose=np.where(d["dist"][:,j,None]>np.sqrt(4096/np.pi),pixel[arm+"_axis"],pixel[arm+"_circle"])
        np.testing.assert_array_equal(pixel[arm],choose)
    return gap,primary,display,pixel


def group_rank(v):
    return (v[None,:]<v[:,None]).sum(1)+(v[None,:]==v[:,None]).sum(1)*.5


def bin_quota(cells,take):
    if not len(cells):
        return np.zeros(0)
    selected=np.bincount(cells,weights=take.astype(float))
    return selected[cells]/np.bincount(cells)[cells]


def summary(d,rule,items):
    gap,primary,display,pixel=items
    n=len(gap)
    base=outcomes(d,"mix",rule)
    src,mass,_,fields,*_=base["record"]
    m=domains(d)
    cutoff,w=ranklaw(src,*LEVEL[rule])
    np.testing.assert_array_equal(mass,w)
    alternatives=[]
    for low,high in (("low","high"),("low_circle","high"),("low","high_circle"),
                     ("low_circle","high_circle"),("low_axis","high")):
        alternatives.append((pixel[low][:,0],pixel[high][:,0]-pixel[low][:,0]))
    drift=pixel["high"][:,1]-pixel["low"][:,1]
    normal=d["values"][:,0,1,1]
    out={}
    for j in np.flatnonzero(mass):
        eligible=base["early"][j]
        x=d["x"][:n][eligible]
        margin=x-cutoff[j]-1.5
        t=int(eligible.sum())
        pos=np.flatnonzero(eligible)
        sub=gap[pos]
        far=m["far"][pos]
        axis=m["display"][pos]
        bins=(margin<=1).astype(int)*2+(sub<=1)
        tests=[]
        for name in OPTIONS:
            take=m[name[:-2]][pos]
            k=int(take.sum())
            assign={"selected":take,"balanced":bin_quota(bins,take),
                    "far_balanced":bin_quota(2*bins+far,take),"display_balanced":bin_quota(2*bins+axis,take),
                    "random":np.full(t,k/max(t,1))}
            tests.append((name,assign,SHAPES))
        for den in (4,2):
            k=t//den
            a=primary[pos];b=display[pos]
            assign={"far":rank(a,k),"display":rank(b,k),"sum_rank":rank(group_rank(a)+group_rank(b),k),
                    "margin":rank(-margin,k),"small_gap":rank(-sub,k),"random":np.full(t,k/max(t,1))}
            tests.append(("quarter" if den==4 else "half",assign,("normal",)))
        for mode,allocation,styles in tests:
            for use,take in allocation.items():
                assert np.isclose(take.sum(),next(iter(allocation.values())).sum())
                for h,name in enumerate(styles):
                    if h and use not in ("selected","random"):
                        continue
                    low,delta=alternatives[h]
                    k=mode,use,name
                    if k not in out:
                        out[k]=np.zeros(9)
                    take=take.astype(float)
                    effect=take@delta[pos]
                    full=delta[pos].sum()
                    first=fields["half"][j]+(low[pos]-normal[pos]).sum()
                    out[k]+=mass[j]*np.array([take.sum(),effect,take@(delta[pos]>0),take@(delta[pos]<0),full,
                        first,first+effect,take@d["tiny"][pos],take@drift[pos]])
    return {k:dict(zip(("paid","effect","up","down","full","base","half","tiny","coverage_delta"),v,strict=True))
               for k,v in out.items()}


def main():
    proj,a,b=parents()[:3]
    cfg=read(proj)
    views=read(cfg["projection"])["sources"][0]
    original=read(read(views)["source"])["source"]
    engine=Review()
    actual={}
    for run in (a,b):
        with parent_file(run,"matched_by.csv").open() as f:
            for r in csv.DictReader(f):
                actual[r["product"],r["block"],r["rule"],r["arm"]]=r
    by=[];stats={}
    for p in P:
        dev=groups(p)[0][16:]
        truth=targets(dev)
        cache={}
        for k in FAMILIES:
            expired()
            d=trials(proj,p,k)
            u=inputs(d,original,p,k,truth,engine,cache)
            for rule in ("T","R30"):
                result=summary(d,rule,u)
                for (mode,policy,shape),record in result.items():
                    if mode in OPTIONS and shape=="normal" and policy in ("selected","random"):
                        old=actual[p,k,rule,mode]
                        field="obs" if policy=="selected" else "random"
                        assert abs(record["effect"]-float(old[field]))<1.e-10
                    ref="random" if mode in OPTIONS else "random"
                    record["vs_random"]=record["half"]-result[mode,ref,shape]["half"]
                    record["macro_gain"]=record["vs_random"]/d["tiny"].sum()
                    stats.setdefault((k,rule,mode,policy,shape),[]).append(record)
                    by.append(dict(product=p,block=k,rule=rule,arm=mode,policy=policy,shape=shape,**record))
        print(p,len(by),flush=True)
    full=[]
    for (k,rule,mode,policy,shape),rows in stats.items():
        full.append(dict(block=k,rule=rule,arm=mode,policy=policy,shape=shape,**aggregate(rows)))
    ranges=[]
    for r in full:
        if r["block"]!="8x0":
            continue
        key={k:r[k] for k in ("rule","arm","policy","shape")}
        z=[v for v in full if v["block"].startswith("8x") and all(v[k]==x for k,x in key.items())]
        assert len(z)==8
        x=np.array([v["vs_random"] for v in z])
        ranges.append(dict(**key,original=x[0],avg=x.mean(),other=x[1:].mean(),lo=x.min(),hi=x.max(),
                         positive=(x>1.e-8).sum(),mean_paid=np.mean([v["paid"] for v in z]),
                         mean_effect=np.mean([v["effect"] for v in z]),mean_half=np.mean([v["half"] for v in z])))
    table("by_product.csv",by)
    table("full.csv",full)
    table("ranges.csv",ranges)
    save("summary.json",dict(source=proj,original=original,n=len(full),prior=[a,b]))

if __name__=="__main__":
    main()
