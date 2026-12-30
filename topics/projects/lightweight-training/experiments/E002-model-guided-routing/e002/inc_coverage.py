"""G7–9. Exact crossing of recovered mask coverage with native outcomes.

Coverage is used only after generation. Positive and negative transitions
share a denominator. Also keep individual case locators for future review.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import csv
from statistics import mean
from .config import digest
from .inc_score import load
from .inc_parent import emit
from .runlog import write_json

SUFFIX={"R1":"","R2":".r2"}
MODES={"g16":"g16","g24":"g24","global16":"global16","global24":"global24",
       "local16":"k24","local24":"late24"}


def difference(pair,arm,support,first,other):
    assert other["product"]==first["product"] and other["camera"]==first["camera"]
    v=dict(pair_id=pair,arm=arm,support=support,product=other["product"],camera=other["camera"],
           code=other["code"],area=other["bin"],original=float(first["coverage"]),new=float(other["coverage"]))
    v.update(gain=v["new"]-v["original"],cross_up=int(v["original"]<.1 and v["new"]>=.5),
             cross_down=int(v["original"]>=.5 and v["new"]<.1))
    for col in ("V_binary","N_binary","V_type","V_location","V_joint","type_rank1","location_rank1","v","n","D"):
        a,b=first[col],other[col]
        assert bool(a)==bool(b)
        fun=float if len(col)==1 else int
        v["before_"+col]=fun(a) if a else None
        v["after_"+col]=fun(b) if b else None
    return v


def summarize(group,rs):
    y=dict(arm=group[0],support=group[1],subset=group[2],n=len(rs),
           original=mean(r["original"] for r in rs),new=mean(r["new"] for r in rs))
    for col in ("V_binary","N_binary","V_type","V_location","V_joint","type_rank1","location_rank1"):
        diff=[(r["before_"+col],r["after_"+col]) for r in rs if r["before_"+col] is not None]
        y[col+"_n"]=len(diff)
        y[col+"_before"]=sum(a for a,b in diff)
        y[col+"_after"]=sum(b for a,b in diff)
        y[col+"_gain"]=sum(a<b for a,b in diff)
        y[col+"_loss"]=sum(a>b for a,b in diff)
    return y


def evaluate(root,out):
    assert not out.exists()
    native,sel=[root/"summary"/name for name in ("global","reverse")]
    audit=load(native/"audit.json")
    marker=load(sel/"audit.json")
    assert digest(native/"cases.csv")==audit["sha"]["cases.csv"]
    assert digest(sel/"cases.csv")==marker["outputs"]["cases.csv"] and marker["manifest"]==audit["manifest"]
    index={}
    with (sel/"cases.csv").open() as f:
        for z in csv.DictReader(f):
            if z["arm"] in MODES:
                k=(MODES[z["arm"]]+".avg64",z["support"],z["pair_id"])
                assert k not in index
                index[k]=z
    by={}
    raw={}
    with (native/"cases.csv").open() as f:
        for r in csv.DictReader(f):
            name=r["arm"]
            k=(name.removesuffix(".r2"), "R2" if name.endswith(".r2") else "R1",r["pair_id"])
            if k in index:
                assert k not in by and abs(float(index[k]["coverage"])-float(r["coverage"]))<1e-10
                by[k]=r
    assert set(by)==set(index) and len(by)==4320
    for f,p in audit["shards"].items():
        assert digest(f)==p["sha256"]
        with Path(f).open() as src:
            for z in map(json.loads,src):
                k=z["arm"],z["support"],z["pair_id"]
                if k not in index:
                    continue
                role=z["role"][0]
                assert sorted(json.loads(index[k][role+"_cells"]))==z["selection"]["query_cells"]
                idx=k,role,z["kind"]
                assert idx not in raw
                raw[idx]=dict(path=f,key=z["key"],text=z["answer"]["text"])
    assert len(raw)==2128*len(MODES)*2
    cases=[]
    groups=defaultdict(list)
    locators=[]
    for k,r in by.items():
        a,s,pid=k
        if not a.startswith("g"):
            continue
        ref="k24.avg64" if "16." in a else "late24.avg64"
        current=difference(pid,a,s,by[ref,s,pid],r)
        assert current["cross_up"]==int(index[k]["rescue"]) and current["cross_down"]==int(index[k]["loss"])
        cases.append(current)
        subsets=["all",r["bin"],"QS" if r["code"]=="QS" else "non_QS"]
        for flag in ("cross_up","cross_down"):
            if current[flag]:
                subsets.append(flag)
                if r["code"]=="QS":
                    subsets.append("QS_"+flag)
                assert not (current["cross_up"] and current["cross_down"])
                for method in (ref,a):
                    row=(method,s,pid)
                    for role in ("v","n"):
                        for kind in ("binary","type","location"):
                            if (row,role,kind) not in raw:
                                assert role=="v" and kind=="location" and not r["V_location"]
                                continue
                            locators.append(dict(pair_id=pid,arm=a,support=s,step=flag,method=method,side=role,
                                                 kind=kind,**raw[row,role,kind]))
        for b in subsets:
            groups[a,s,b].append(current)
    out.mkdir(parents=True)
    emit(out/"main.csv",[summarize(k,v) for k,v in groups.items()])
    emit(out/"cases.csv",cases)
    emit(out/"locators.csv",locators)
    write_json(out/"audit.json",dict(module=digest(__file__),answers=len(raw),manifest=audit["manifest"],
        sources={str(p):digest(p) for p in (sel/"audit.json",native/"audit.json")},
        sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(raw),len(locators))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    evaluate(**vars(p.parse_args()))
