"""DINO52c. Pair forward/reversed schedules and average by workpiece before resampling."""
import csv
import numpy as np
from common import parent_file,expired,save
from contrast.score import P
from evidence.verify import groups
from reexpand.allocation import labels
from reexpand.robust import chances
from reexpand.sensitivity import avg,FIX,load
from reexpand.split_score import comparisons
from scorecard import parents,read,table,metric,dump_metrics

KEYS=("contrast","arm","ref")
HEADING=FIX+("pairs","R30_circle_half","R30_half512","R30c_fp")
MARGINS=("half","micro","fp","pure","m14_half","R30c_half2048")
BOOT=4096


def unpack(job,level):
    rows=[]
    with parent_file(job,level+".csv").open() as f:
        for v in csv.DictReader(f):
            rows.append({k:(x if k in (*KEYS,"product") else int(x) if k=="fold" else float(x)) for k,x in v.items()})
    return rows


def draw(rng,dev):
    pos,tiny=labels(dev)
    out=np.zeros((BOOT,len(dev)),np.int16)
    for valid in (tiny,pos&~tiny,~pos):
        n=int(valid.sum())
        if n:
            out[:,valid]=rng.multinomial(n,np.full(n,1/n),size=BOOT)
    return out


def product(rng,p,jobs,lookup,plans):
    rows,h,g,_=groups(p)
    dev=rows[16:]
    pos,tiny=labels(dev)
    n=len(dev)
    changes=np.zeros((n,len(plans),4))
    for fold,job in enumerate(jobs):
        expired()
        assert read(job,p+".json")["ids"]==[r["id"] for r in rows+h]
        with np.load(parent_file(job,p+".npz")) as f:
            values={}
            for plan in {r for _,a,b in plans for r in (a,b)}:
                s=f[plan.arm+".s"]
                q=f[plan.arm+".q"][:,1,1]
                prob=chances(s[16:16+n],s[-56:],30,2)
                values[plan]=np.column_stack((q*prob,tiny*prob,(~pos)*prob,q))
            for j,(kind,a,b) in enumerate(plans):
                delta=values[a]-values[b]
                row=lookup[kind,a.arm,b.arm,p,fold]
                np.testing.assert_allclose(delta.sum(0),[row[k] for k in ("half","micro","fp","pure")],atol=1.e-10)
                changes[:,j]+=delta/8
    return draw(rng,dev),changes


def boot(jobs,products,rows,plans=None,seed=5203):
    plans=list(comparisons()) if plans is None else list(plans)
    rng=np.random.default_rng(seed)
    lookup={(v["contrast"],v["arm"],v["ref"],v["product"],v["fold"]):v for v in products}
    assert len(lookup)==len(products)==len(plans)*48
    work=[product(rng,p,jobs,lookup,plans) for p in P]
    counts=np.concatenate([v[0] for v in work],axis=1)
    changes=np.concatenate([v[1] for v in work])
    assert changes.shape==(506,len(plans),4)
    sims=(counts@changes.reshape(506,-1)).reshape(BOOT,len(plans),4)
    byproduct=np.stack([v[1].sum(0) for v in work])
    by={(r["contrast"],r["arm"],r["ref"]):r for r in rows if r["scope"]=="all"}
    out=[]
    for j,(kind,a,b) in enumerate(plans):
        d=dict(by[kind,a.arm,b.arm])
        for i,k in enumerate(("half","micro","fp","pure")):
            x=byproduct[:,j,i]
            assert np.isclose(x.sum(),d[k])
            d[k+"_lo"],d[k+"_hi"]=np.quantile(sims[:,j,i],[.025,.975])
            d[k+"_positive_p"]=(x>1.e-9).sum()
            d[k+"_min_loo"]=x.sum()-x.max()
        out.append(d)
    return out


def main():
    jobs=parents()[:8]
    assert [read(j)["fold"] for j in jobs]==list(range(8))
    by=[v for j in jobs for v in load(j,HEADING)]
    macro=avg(by,HEADING,extremes=("R30_half2048","R30_fp"))
    allpairs=[v for j in jobs for v in unpack(j,"paired")]
    items=[v for j in jobs for v in unpack(j,"products")]
    fields=[k for k in allpairs[0] if k not in (*KEYS,"fold")]
    subset=avg(allpairs,fields,KEYS,extremes=MARGINS)
    paired=boot(jobs,items,subset)
    per=avg(items,[k for k in fields if k in items[0]],(*KEYS,"product"),extremes=("half",))
    mainset=[v for v in macro if v["scope"]=="all"]
    table("all.csv",mainset)
    table("macro.csv",macro)
    table("by.csv",by)
    table("paired.csv",paired)
    table("others.csv",[v for v in subset if v["scope"]=="others"])
    table("products.csv",per)
    table("reversed.csv",[v for v in paired if v["contrast"]=="early-late"])
    table("single.csv",[v for v in paired if v["contrast"]=="single"])
    save("summary.json",dict(inputs=jobs,arms=len(mainset),pairs=len(paired),seed=5203,boots=BOOT,
        semantics="Fixed eight support groups and their 56 donors. Average 8 effects within each workpiece before product x label bootstrap.",
        design="Single original B3→11. Nested and disjoint split after B7; early-late reversals match positions and attention."))
    dump_metrics([metric("DINO52c","six-dev",r["arm"],"R30_half",r["R30_half2048"],"items","all.csv") for r in mainset])


if __name__=="__main__":
    main()
