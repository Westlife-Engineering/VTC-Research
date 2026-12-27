"""D01 uses only normal support images and the exact R00 per-reference distances."""
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
from control import R,get,sha,put,digest
from runio import rows,grouped
from refs import coverage,plan,subset
from study import info


def diagnose(job):
    cfg=job["config"]
    assert cfg["samples"]==["support"]
    parent,_,_,_=info("R00a1")
    verified=get(parent/"review.json")["details"]
    assert verified["banks"]==sha(parent/"products.json")
    products=get(parent/"products.json")
    assert (R/"bank/certified.json").read_bytes()==(R/"runs"/verified["cpu"]/"review.json").read_bytes()
    variants=defaultdict(list);plan_out={};table=[];scenarios=[]
    for name,lines in grouped(rows(["support"])).items():
        folder=R/"bank"/name
        v=products[name]
        assert sha(folder/"verified.json")==v["stamp"] and sha(folder/"normal.npy")==v["normal"]
        assert [s["id"] for s in lines]==[s["id"] for s in get(folder/"verified.json")["refs"]]
        path=folder/"loo_pairs.npy"
        assert sha(path)==v["files"]["loo_pairs.npy"]["sha"]
        pairs=np.load(path,allow_pickle=False)
        original=np.load(folder/"normal.npy",allow_pickle=False)[:,0]
        assert np.array_equal(original,pairs.min(1))
        n=len(lines);ds=lines[0]["dataset"]
        orders={}
        for version in cfg["methods"]:
            start=time.monotonic()
            order=plan(pairs,[s["id"] for s in lines],version,cfg["seed"])
            elapsed=time.monotonic()-start
            orders[version]=dict(order=order.tolist(),seconds=elapsed)
            prev=set()
            for budget in cfg["counts"]:
                k=min(budget,n)
                indices,loo=subset(pairs,order,k)
                assert prev<=set(indices) and loo.shape==(k,576)
                prev=set(indices)
                rep=coverage(pairs,order,k)
                assert indices.tolist()==rep["indices"]
                if k==n:
                    assert np.array_equal(loo,original)
                info1=rep["all"]
                unique=np.array(rep["by_reference"]["unique_best_cells"])
                gap=np.array(rep["by_query"]["second_excess"])
                assert gap.min()>=0
                row=dict(dataset=ds,product=lines[0]["product"],method=version,cap=budget,k=k,
                         images=n,cells=576*n,unchanged=576*n-info1["missed_cells"],
                         mean_excess=info1["mean_excess"],mean_second_excess=info1["mean_second_excess"],
                         max_second_excess=float(gap.max()),no_unique=int((unique==0).sum()),
                         unique_min=int(unique.min()),unique_max=int(unique.max()),raw_bytes=k*576*3584*2)
                variants[ds,version,budget].append(row)
                table.append(row)
                scenarios.append(dict(product=name,method=version,cap=budget,**rep))
        plan_out[name]=dict(ordered_id_hash=digest([s["id"] for s in lines]),n=n,methods=orders)
    summary=[]
    for (ds,method,budget),rr in sorted(variants.items()):
        def total(k):
            return sum(q[k] for q in rr)
        def avg(k):
            return sum(q[k]*q["images"] for q in rr)/total("images")
        worst=max(rr,key=lambda q:q["max_second_excess"])
        summary.append(dict(dataset=ds,method=method,cap=budget,images=total("images"),selected=total("k"),
                            no_unique=total("no_unique"),cells=total("cells"),
                            unchanged_pct=100*total("unchanged")/total("cells"),
                            mean_excess=avg("mean_excess"),mean_second_excess=avg("mean_second_excess"),
                            worst=worst["product"],max_second_excess=worst["max_second_excess"],
                            raw_bytes=total("raw_bytes")))
    return dict(orders=plan_out,diagnostics=scenarios),summary,table


def main():
    path=Path(sys.argv[1]); job=get(path)
    out=path.parent/"out";out.mkdir()
    plan_out,summary,table=diagnose(job)
    put(out/"summary.json",summary)
    put(out/"orders.json",plan_out["orders"])
    put(out/"diagnostics.json",plan_out["diagnostics"])
    for filename,data in [("products.csv",table),("coverage.csv",summary)]:
        with (out/filename).open("x",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader();writer.writerows(data)
    assert len(table)==216 and len(summary)==16
    print(len(plan_out["orders"]),"products",sum(row["no_unique"] for row in table if row["cap"]==32
                                               and row["method"]=="random"),"without unique coverage")


if __name__=="__main__":
    main()
