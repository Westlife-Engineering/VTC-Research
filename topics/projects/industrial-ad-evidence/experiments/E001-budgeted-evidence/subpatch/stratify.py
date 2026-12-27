"""DINO26d1. Conditional equal-count reassignment of location-only upgrades."""
from collections import defaultdict
from math import comb
import numpy as np
from common import expired,save,parent_file
from contrast.score import P
from evidence.verify import groups
from scorecard import parents,read,table
from subpatch.fixed import BUDGET
from subpatch.prioritize import OUTPUTS,LOW,VIEW

MAIN="far__100.0"
POLICIES=(MAIN,"far__200.0","high_gap25","far25","weak25","near")
STRATA=("product","tiny","area","margin","area_margin")


def signed_law(changes,k):
    """Total signed changes for k uniform draws without replacement."""
    changes=np.asarray(changes)
    n=len(changes)
    assert 0<=k<=n and np.isin(changes,[-1,0,1]).all()
    plus,minus=(int(np.sum(changes==v)) for v in (1,-1))
    zero=n-plus-minus
    pmf=np.zeros(2*k+1)
    for a in range(min(plus,k)+1):
        for b in range(min(minus,k-a)+1):
            c=k-a-b
            if c<=zero:
                pmf[k+a-b]+=comb(plus,a)*comb(minus,b)*comb(zero,c)/comb(n,k)
    assert np.isclose(pmf.sum(),1)
    assert np.isclose(pmf@np.arange(-k,k+1),changes.sum()*k/max(n,1))
    return pmf


def units(job,p):
    rows,h,g,_=groups(p)
    source=read(job)["job"]
    fixed=read(source)["fixed"]
    cfg=read(job,p+".json")
    assert cfg["ids"]==[v["id"] for v in rows+h]
    with np.load(parent_file(job,p+".npz")) as f:
        dev=f["dev"]
        early=f["early"][0]
        scores={k:f[k] for k in ("far","high_gap")}
        threshold=f["threshold"][0]
        selected={k:f["actions"][cfg["strategies"].index(k),0] for k in POLICIES if k!="near"}
    selected["near"]=early&~selected[MAIN]
    with np.load(parent_file(fixed,p+".npz")) as f:
        s=f["mean.score"]
        x=f[LOW+".score"]
        tiny=f["tiny"]
        size=f["sizes"]
    assert np.array_equal(early,x[dev]-1.5>threshold)
    assert np.array_equal(selected[MAIN],early&(scores["far"][dev]>100.))
    assert np.all(s[dev][early]>threshold)
    with np.load(parent_file(source,p+".areas.npz")) as f:
        area={a:f[a] for a in f.files if a.startswith((VIEW+".",LOW+"."))}
    assert np.array_equal(tiny,g["pos"][g["tiny"][g["pos"]]])
    records=[]
    for i in np.flatnonzero(early):
        j=dev[i]
        v=rows[j]
        kind="tiny" if v["tiny"] else "large" if v["label"] else "normal"
        label=int(np.searchsorted([128,512,1024],v["mask_pixels"])) if kind=="tiny" else 4
        group=int(np.searchsorted([1.,2.,4.],x[j]-1.5-threshold))
        item=dict(product=p,id=v["id"],kind=kind,area=label,margin=group,
            size=v["mask_pixels"],sep=scores["far"][j],gap=scores["high_gap"][j],head=x[j],
            **{u:int(a[i]) for u,a in selected.items()})
        if kind=="tiny":
            t=np.flatnonzero(tiny==j).item()
            assert size[t]==v["mask_pixels"]
            for method in OUTPUTS:
                for ix,b in enumerate(BUDGET):
                    name=method+"."+str(b)
                    for view,tag in ((LOW,"left"),(VIEW,"right")):
                        item[name+"."+tag]=int(area[view+"."+method][t,ix])
        records.append(item)
    return records


def condition(records,take,strata):
    groups=defaultdict(list)
    for i,r in enumerate(records):
        key=[r["product"]]
        if strata!="product":
            key.append(r["kind"]=="tiny")
        if "area" in strata:
            key.append(r["area"])
        if "margin" in strata:
            key.append(r["margin"])
        groups[tuple(key)].append(i)
    rate=np.zeros(len(records))
    for ids in groups.values():
        rate[ids]=take[ids].mean()
    assert np.isclose(rate.sum(),take.sum())
    return list(groups.values()),rate


def study(records,method,budget,policy):
    take=np.array([r[policy] for r in records],bool)
    tiny=np.array([r["kind"]=="tiny" for r in records])
    name=method+"."+str(budget)
    def get(tag):
        return np.array([r.get(name+"."+tag,0)/max(1,r["size"]) for r in records])
    u,v=get("left"),get("right")
    half=(v>=.5).astype(int)-(u>=.5).astype(int)
    hit=(v>0).astype(int)-(u>0).astype(int)
    gap=v-u
    results=[]
    for strata in STRATA:
        blocks,rate=condition(records,take,strata)
        law=np.ones(1)
        for ids in blocks:
            law=np.convolve(law,signed_law(half[ids],int(take[ids].sum())))
        ix=np.arange(len(law))-take.sum()
        assert np.isclose(law.sum(),1.) and np.isclose(law@ix,rate@half)
        d=dict(arm=name+"."+policy,method=method,area=budget,policy=policy,condition=strata,
              n=len(take),eligible_tiny=tiny.sum(),extra=take.sum(),chosen_tiny=take[tiny].sum(),
              expected_tiny=rate[tiny].sum(),swappable=((rate>0)&(rate<1)&tiny).sum(),
              up=((half==1)&take).sum(),down=((half==-1)&take).sum(),half=take@half,
              null_half=rate@half,excess_half=(take-rate)@half,tail=law[ix>=take@half].sum(),
              hit=take@hit,null_hit=rate@hit,excess_hit=(take-rate)@hit,
              mass=take@gap,null_mass=rate@gap,excess_mass=(take-rate)@gap,
              all_half=half.sum(),all_hit=hit.sum(),all_mass=gap.sum())
        results.append(d)
    return results


def profile(records):
    out=[]
    for p in ("all",*P):
        for group in ("all","tiny","large","normal","0","1","2","3"):
            for use in (True,False):
                items=[r for r in records if (p=="all" or p==r["product"]) and use==bool(r[MAIN])
                       and group in ("all",r["kind"],str(r["area"]))]
                d=dict(product=p,kind=group,wide=int(use),n=len(items))
                if items:
                    d.update(median_sep=np.median([r["sep"] for r in items]),high_gap=sum(r["gap"]>0 for r in items))
                if items and any(r["kind"]=="tiny" for r in items):
                    z=study(items,"VH",2048,MAIN if use else "near")[0]
                    d.update(tiny=z["eligible_tiny"],up=z["up"],down=z["down"],hit=z["hit"],half=z["half"],mass=z["mass"])
                out.append(d)
    return out


def main():
    job=parents()[0]
    records=[r for p in P for r in units(job,p)]
    assert len(records)==168
    stats=[]
    for policy in POLICIES:
        expired()
        for method in OUTPUTS:
            for b in BUDGET:
                stats+=study(records,method,b,policy)
    table("macro.csv",stats)
    table("profile.csv",profile(records))
    table("all.csv",records)
    table("primary.csv",[d for d in stats if d["policy"]==MAIN])
    save("summary.json",dict(job=job,actions=len(records),groups=STRATA,policies=POLICIES,
        area_strata="1..128,129..512,513..1024,1025..2621 pixels among early tiny only",
        margin="x-1.5-t binned at 1,2,4. Every stratum includes product and, except product alone, tiny flag.",
        tail="Exact conditional probability of equal or larger net half-coverage change, reassigning same count in each stratum. Exploratory after selection.",
        scope="All rows already certain alarms. Measures are changes relative to no additional calls on these items."))


if __name__=="__main__":
    main()
