"""DINO29f5. Average contrasts over libraries without multiplying the sample count."""
import csv
import numpy as np
from common import parent_file,save
from contrast.score import P
from reservoir.guard import BLOCKS,RULES,MODES,BUDGET
from scorecard import parents,read,table,metric,dump_metrics

GROUPS={"original":("8x0",),"other8":BLOCKS[1:8],"n32":("32x0",),"n64":("64x0",)}
SCORES=("calls","half","hit","all_half","two_hit","two_half","ends_hit","ends_half","m14_half","m14_cover")


def gather(runs,level):
    out={}
    for run in runs:
        d=read(run)
        with parent_file(run,level+".csv").open() as f:
            for r in csv.DictReader(f):
                t=int(r["last"])
                b=r["block"]
                assert t==d["last"] and b in d["blocks"]
                key=(t,b,r["mode"],r["shape"],int(r["budget"]),r.get("product","six"))
                assert key not in out
                out[key]={k:float(v) for k,v in r.items() if k not in ("product","arm","last","block","mode","shape","budget") and v!=""}
    assert len(out)==2*len(BLOCKS)*len(MODES)*len(RULES)*len(BUDGET)*(len(P) if level=="by" else 1)
    return out


def combine(all_rows,by):
    pooled=[];contrasts=[]
    for gr,blocks in GROUPS.items():
        for high in (588,784):
            for budget in BUDGET:
                for shape in RULES:
                    for mode in MODES:
                        arm=f"{high}.{gr}.{mode}.{shape}.{budget}"
                        common=dict(arm=arm,last=high,group=gr,blocks=len(blocks),mode=mode,shape=shape,budget=budget)
                        def values(m,s):
                            return [all_rows[high,b,m,s,budget,"six"] for b in blocks]
                        data=values(mode,shape)
                        pooled.append(dict(**common,**{k:np.mean([v[k] for v in data]) for k in data[0]}))
                        for compare,(m,s) in {"shape":(mode,"circle"),"mode":("mix",shape)}.items():
                            if (m,s)==(mode,shape):
                                continue
                            delta=dict(**common,contrast=compare)
                            ref=values(m,s)
                            for field in SCORES:
                                z=np.array([v[field]-u[field] for v,u in zip(data,ref,strict=True)])
                                delta[field]=z.mean()
                                if field in ("m14_half","m14_cover","half","ends_hit"):
                                    delta[field+"_min"]=z.min()
                                    delta[field+"_max"]=z.max()
                                    delta[field+"_positive"]=(z>1.e-10).sum()
                                if field in ("m14_half","m14_cover"):
                                    t=np.array([[by[high,b,mode,shape,budget,p][field]-by[high,b,m,s,budget,p][field]
                                                 for p in P] for b in blocks])
                                    np.testing.assert_allclose(t.mean(1),z,atol=1.e-12)
                                    u=t.mean(0)
                                    delta[field+"_products"]=(u>1.e-10).sum()
                                    delta[field+"_loo_low"]=(u.sum()-u.max())/(len(P)-1)
                                    delta[field+"_loo_high"]=(u.sum()-u.min())/(len(P)-1)
                            contrasts.append(delta)
    return pooled,contrasts


def main():
    runs=parents()[:8]
    pool,diff=combine(gather(runs,"macro"),gather(runs,"by"))
    selected=("mix","guardWide","farWide","wide","positive","fixed")
    main=[r for r in pool if r["mode"] in selected and r["shape"] in ("circle","inverse","axis") and r["budget"]==2048]
    detail=[r for r in diff if r["mode"] in selected and r["shape"] in ("inverse","axis","high") and r["budget"]==2048]
    small=[r for r in diff if r["mode"] in selected and r["shape"] in ("inverse","axis","high") and r["budget"]==512]
    for k,v in (("pool",pool),("contrasts",diff),("main",main),("detail",detail),("small",small)):
        table(k+".csv",v)
    dump_metrics([metric("DINO29f5","six-dev",r["arm"],"m14_half",r["m14_half"],"ratio","main.csv")
                  for r in main if r["shape"]=="inverse"])
    save("summary.json",dict(source=runs,groups=GROUPS,areas=BUDGET,rules=RULES,
        note="Mode contrast vs mix under same shape. Shape contrast vs circle under same mode. LOO after averaging library contrasts.",
        limits="Shared development queries, fit and fixed allocation. All multi-block numbers including tail probabilities are simple averages."))


if __name__=="__main__":
    main()
