"""T03g. Cross-check the recorded first scores and compare paired dynamic requests."""
import numpy as np
from common import PRODUCTS,metrics,product_rows,parent_file,read_jsonl,save
from scorecard import parents,read,roc_weights,table


def targets():
    lookup={}
    population={}
    for product in PRODUCTS:
        groups=product_rows(product)
        rows=groups["fit"]+groups["dev"]
        population[product]=rows
        for row in rows:
            assert row["id"] not in lookup
            lookup[row["id"]]=row
    return population,lookup


def join_quality(runs,population):
    truth={}
    native={}
    for run in runs:
        s=read(run)
        for group in s["results"]:
            product,side=group.split("-")
            data=read(run,group+".json")
            rows=population[product]
            for mode,source in [("native","native"),(s["alternative"],"packed")]:
                q=data[source]
                assert q["ids"]==[r["id"] for r in rows]
                for method,vec in q["values"].items():
                    arm=method+"@"+side
                    triggers=q["switches"].get(method,[None]*len(rows))
                    if source=="native":
                        assert native.setdefault((product,arm),vec)==vec
                    for i,y,h in zip(q["ids"],vec,triggers,strict=True):
                        assert truth.setdefault((mode,arm,i),(y,h))==(y,h)
    return truth,native


def pairs(arms):
    for dynamic in arms:
        op,side=dynamic.split("@")
        if op=="cascade":
            for name in ["b16","b20","b24"]:
                yield dynamic,name+"@"+side
        if op=="gate":
            for name in ["full","u72","u192"]:
                if name+"@"+side in arms:
                    yield dynamic,name+"@"+side


def latency(run,query,prior,truth,lookup):
    s=read(run)
    tag=read(run,"config.json")["tag"]
    assert s["queried"]==query
    checked=overlap=0
    stats=[]
    for mode in s["modes"]:
        prefix=mode+"/"
        plan=read(run,prefix+"plan.json")
        data=read_jsonl(parent_file(run,prefix+"latency.jsonl"))
        occ=read(run,prefix+"occupancy.json")["samples"]
        assert occ and all(not r["foreign"] and r["state"].split(",")[0]==s["uuid"] for r in occ)
        arms=plan["arms"]
        assert plan["query_ids"]==query and plan["warmup"]==10 and plan["batch"]==1
        assert [(x["phase"],x["arm"],x["id"]) for x in data]==[
            (phase,a,i) for phase in ["warmup","forward","reverse"]
            for a in (arms[::-1] if phase=="reverse" else arms)
            for i in (query[:10] if phase=="warmup" else query[::-1] if phase=="reverse" else query)]
        for x in data:
            a,i=x["arm"],x["id"]
            row=lookup[i]
            assert row["role"]=="dev" and row["product"]==x["product"]
            target="native" if mode=="mixed" else mode
            assert (x["score"],x.get("high"))==truth[target,a,i]
            op,size=a.split("@")
            n=(int(size)//28)**2
            k=n if op=="full" else (192 if x["high"] else 72) if op=="gate" else int(op[1:]) if op.startswith("u") else 0
            assert x["side"]==int(size) and x["n"]==n and x["k"]==k and x["ratio"]==k/n
            if k:
                assert x["length"]==k+37 and x["lm_depth"]==36
            if op=="cascade":
                assert x["vision_depth"]==(24 if x["high"] else 16)
                assert x["lookups"]==(2 if x["high"] else 1)
            if target=="native" and (i,a) in prior:
                assert all(x.get(t)==prior[i,a].get(t) for t in ("score","high","risk","k","length"))
                overlap+=1
            checked+=1
        records={(x["arm"],x["id"],x["phase"]):x for x in data if x["phase"]!="warmup"}
        for dynamic,base in pairs(arms):
            high=np.array([records[dynamic,i,"forward"]["high"] for i in query],bool)
            diff=np.array([[records[dynamic,i,t]["ms"]-records[base,i,t]["ms"]
                            for t in ["forward","reverse"]] for i in query])
            d=diff.mean(1)
            low_ms=float(d[~high].mean()); high_ms=float(d[high].mean())
            pivot=-low_ms/(high_ms-low_ms) if low_ms*high_ms<0 else None
            stats.append(dict(run=tag,mode=mode,dynamic=dynamic,base=base,high=int(high.sum()),
                              n=len(query),slower=int((d>0).sum()),mean_ms=float(d.mean()),
                              forward=float(diff[:,0].mean()),reverse=float(diff[:,1].mean()),
                              low_ms=low_ms,high_ms=high_ms,break_even=pivot))
    return checked,overlap,stats


def gains(native,population):
    results=[]
    for p,rows in population.items():
        dev=rows[16:]
        y=np.array([r["label"] for r in dev],bool)
        m=np.array([r["tiny"] for r in dev],bool)
        arms=[a for prod,a in native if prod==p]
        targets=list(pairs(arms))+[(a,"full@392") for a in arms]
        for arm,base in targets:
            z=np.asarray(native[p,arm]); b=np.asarray(native[p,base])
            _,alert=metrics(b[16:],y,m,b[:16])
            r,_=metrics(z[16:],y,m,z[:16],alert)
            w=roc_weights(z[16:],~y)
            results.append(dict(product=p,arm=arm,base=base,roc05_micro=float(w[m].mean()),
                                roc05_all=float(w[y].mean()),**r))
    return results


def main():
    t01,t02,a,b,c,*timed=parents()
    population,lookup=targets()
    truth,native=join_quality([a,b,c],population)
    checks=matched=0
    stats=[]
    first=read(t01,"plan.json")["query_ids"]
    second=read(t02,"plan.json")["query_ids"][:16]
    assert len(first)==len(second)==16 and not set(first)&set(second)
    for run in timed:
        tag=read(run,"config.json")["tag"]
        replicate=tag.startswith("T03i")
        t=t02 if replicate else t01
        old={(x["id"],x["arm"]):x for x in read_jsonl(parent_file(t,"latency.jsonl")) if x["phase"]=="forward"}
        n,m,data=latency(run,second if replicate else first,old,truth,lookup)
        stats.extend(data)
        checks+=n
        matched+=m
    table("deltas.csv",stats)
    table("gains.csv",gains(native,population))
    save("summary.json",dict(checks=checks,matched_T01_T02=matched,queries=32,cohort=86,paired=len(stats)))


if __name__=="__main__":
    main()
