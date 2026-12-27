"""ME03. Match rendered counterfactuals and audit controls across replayed studies."""
import csv
from collections import defaultdict

import numpy as np

from common import expired, parent_file, read_jsonl, save
from scorecard import dump_metrics, metric, parents, read, table

REPEATS = {"MB04":("full","both","neither"),"MB04b":("full","both")}


def aggregate(rid):
    with parent_file(rid,"tasks.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["product"]=="all"]


def inspect(rid,group):
    result = {}
    checks = []
    for raw in read(rid)["inputs"]:
        expired()
        x = read(raw)
        model = x["model"]
        m = x["checks"]
        assert any(i["native"] for i in m)
        checks.append(dict(panel=group,model=model,subset="".join(map(str,x["names"])),n=len(m),
                           native=sum(i["native"] for i in m),top=sum(i["top_match"] for i in m),
                           max_candidate=max(i["pair_error"] for i in m),max_vocab=max(i["max"] for i in m)))
        for a in read_jsonl(parent_file(raw,"predictions.jsonl")):
            key = model,a["id"],a["size"],a["c"],a["s"]
            assert key not in result
            result[key] = a
    return result,checks


def main():
    names = ["MB02","ME02","MB04","MB04b"]
    runs = dict(zip(names,parents()[:4],strict=True))
    indexed = {}
    checks = []
    for name,rid in runs.items():
        indexed[name],m = inspect(rid,name)
        checks.extend(m)
    mb,me = indexed["MB02"],indexed["ME02"]
    assert len(mb)==192 and len(me)==96
    assert {k[0] for k in mb}=={"3B","7B"}
    for (model,*rest),d in mb.items():
        u = me[("LLaVA7",*rest)]
        # "clean" records native projected features here. Only the source RGB
        # digest from the pre-processor input should agree across architectures.
        assert all(d[k]==u[k] for k in ("id","group","size","product","xy","c","s","rgb"))
    for panel in (mb,me):
        clean = defaultdict(set)
        for (model,i,*_),row in panel.items():
            clean[model,i].add(row["clean"])
        assert all(len(v)==1 for v in clean.values())
    counts = defaultdict(int)
    for name,arms in REPEATS.items():
        assert len(indexed[name])==96
        for k,d in indexed[name].items():
            b = mb[k]
            assert d["size"]=="small" and d["rgb"]==b["rgb"]
            for arm in arms:
                assert d["arms"][arm]==b["arms"][arm],(k,arm)
                counts[name] += 1
    out = aggregate(runs["MB02"])+aggregate(runs["ME02"])
    assert len(out)==3*2*12*3
    table("checks.csv",checks)
    table("tasks.csv",out)
    merged = {(r["model"],r["size"],r["task"],r["arm"]):r for r in out}
    values,metrics = [],[]
    for key,r in merged.items():
        model,size,task,arm = key
        f = merged[model,size,task,"full"]
        b = merged[model,size,task,"both"]
        assert float(f["margin"])>0 and float(b["margin"])>0 and int(r["n"])==12
        z = float(r["margin"])
        row = dict(model=model,size=size,task=task,arm=arm,n=12,margin=z,
                   vs_full=z/float(f["margin"]),vs_both=z/float(b["margin"]),
                   strict=int(round(192*float(r["acc"]))),win=int(round(192*float(r["gain"]))),
                   loss=int(round(192*float(r["loss"]))),first=int(round(192*float(r["top"]))))
        assert row["strict"]==round(float(f["acc"])*192)+row["win"]-row["loss"]
        values.append(row)
        if arm in ("only_local","only_outside","swap_order","swap_xy","swap_content"):
            metrics.append(metric("edits.relative."+task,"trainfit",model+"."+size+"."+arm,"vs_both",
                                  row["vs_both"],"ratio","relative.csv"))
    table("relative.csv",values)
    save("summary.json",dict(inputs=runs,renders=len(me),same_rgb=len(mb),repeated=dict(counts)))
    dump_metrics(metrics)


if __name__=="__main__":
    main()
