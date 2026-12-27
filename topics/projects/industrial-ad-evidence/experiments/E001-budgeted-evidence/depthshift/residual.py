"""D41c. Pair within the same block, global threshold law, product quota and geometry."""
import csv
import numpy as np
from collections import defaultdict
from common import parent_file,save
from scorecard import table,parents,read
from depthshift.controls import FAMILIES,OPTIONS,SHAPES
from contrast.score import P


def comparisons():
    for name in OPTIONS:
        controls=["balanced"]
        if name!="far11": controls.append("far_balanced")
        if name!="display11": controls.append("display_balanced")
        for alt in controls:
            yield name,"normal","selected",alt
        for shape in SHAPES:
            yield name,shape,"selected","random"
    for name in ("quarter","half"):
        for alt in ("far","sum_rank","small_gap","margin","random"):
            yield name,"normal","display",alt


def main():
    job=parents()[0]
    with parent_file(job,"by_product.csv").open() as f:
        src={(r["product"],r["block"],r["rule"],r["arm"],r["shape"],r["policy"]):r for r in csv.DictReader(f)}
    data=[];ranges=[];products=[]
    for rule in ("T","R30"):
        for arm,shape,test,baseline in comparisons():
            key=dict(rule=rule,arm=arm,shape=shape,test=test,baseline=baseline)
            group=[]
            for k in FAMILIES:
                values=[]
                for p in P:
                    a,b=[src[p,k,rule,arm,shape,u] for u in (test,baseline)]
                    assert abs(float(a["paid"])-float(b["paid"]))<1.e-10
                    assert abs(float(a["base"])-float(b["base"]))<1.e-10
                    row=dict(**key,block=k,product=p,paid=float(a["paid"]))
                    for field in ("half","up","down","coverage_delta","tiny","macro_gain"):
                        row[field]=float(a[field])-float(b[field])
                    assert abs(row["up"]-row["down"]-row["half"])<1.e-10
                    values.append(row)
                    products.append(row)
                v=np.array([r["half"] for r in values])
                x=dict(**key,block=k,paid=sum(r["paid"] for r in values),delta=v.sum(),
                     positive=(v>1.e-8).sum(),negative=(v<-1.e-8).sum(),omit_one_min=v.sum()-v.max(),
                     omit_one_max=v.sum()-v.min(),macro=np.mean([r["macro_gain"] for r in values]),
                     coverage_delta=sum(r["coverage_delta"] for r in values))
                group.append(x);data.append(x)
            q=np.array([r["delta"] for r in group[:8]])
            ranges.append(dict(**key,first=q[0],avg=q.mean(),other7=q[1:].mean(),min=q.min(),max=q.max(),
                          positive=(q>1.e-8).sum(),negative=(q<-1.e-8).sum(),
                          worst_leave_one=min(r["omit_one_min"] for r in group[:8]),
                          small32=group[8]["delta"],other32=group[9]["delta"]))
    table("contrast.csv",data)
    table("contrast_by.csv",products)
    table("limits.csv",ranges)
    save("summary.json",dict(source=job,prior=read(job)["source"],n=len(data)))

if __name__=="__main__":
    main()
