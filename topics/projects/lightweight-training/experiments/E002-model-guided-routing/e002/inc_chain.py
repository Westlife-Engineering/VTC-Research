"""Audit what happens to *actual* menu answers among alerts selected by a score.

An anomaly satisfies a conjunctive endpoint only when the gate fires AND its
untouched generation is correct on the corresponding question(s). The gate is
estimated without those answers. No forced choice or inferred labels used.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import csv
from pathlib import Path

from .config import digest
from .inc_fuse import FEATURE
from .inc_parent import emit
from .inc_score import load
from .runlog import write_json


def readrows(f,files):
    proof=f.with_name("audit.json")
    for p in (f,proof):
        files[str(p)]=digest(p)
    assert load(proof)["sha"][f.name]==files[str(f)]
    with f.open() as src:
        yield from csv.DictReader(src)


def native_answers(paths,arms,files):
    by=defaultdict(dict)
    for file in paths:
        for r in readrows(file,files):
            if r["arm"].removesuffix(".r2") not in arms or not r.get("v"):
                continue
            if not r.get("V_type") or not r.get("N_location"):
                continue
            k=(r["arm"],r["pair_id"])
            for f in ("product","bin","code","camera","v","n","V_binary_pred","N_binary_pred",
                      "V_type","V_location","V_joint","N_type","N_location","N_joint",
                      "V_type_pred","V_location_pred","type_rank1","location_rank1","coverage"):
                assert by[k].setdefault(f,r[f])==r[f], (f,k)
    return by


def selected(value,gates):
    y=int(value) if value!="" else None
    return [z*y if y is not None else None for z in gates]


def summarize(group,rs):
    sample={k:group[i] for i,k in enumerate(("policy","support","arm","target","subset"))}
    metrics=("alarm","fp","type","location","joint","N_both","rank_type","rank_location","raw_yes")
    for metric in metrics:
        valid=[r for r in rs if r["m_"+metric] is not None]
        m=[r["m_"+metric] for r in valid]
        z=[r["z_"+metric] for r in valid]
        gain=sum(a<b for a,b in zip(m,z))
        loss=sum(a>b for a,b in zip(m,z))
        assert sum(z)-sum(m)==gain-loss
        yield dict(sample,metric=metric,n=len(valid),m=sum(m),z=sum(z),saved=gain,lost=loss,
                   net=gain-loss,mean_net=(gain-loss)/len(valid) if valid else None)


def analyze(fuse,native,arms,out):
    assert not out.exists()
    files={}
    raw=native_answers(native,arms,files)
    seen=defaultdict(dict)
    skipped=Counter()
    for r in readrows(fuse/"cases.csv",files):
        a=r["arm"]
        if a not in arms or r["method"] not in ("m","z") or r["feature"]!=FEATURE:
            continue
        key=tuple(r[f] for f in ("policy","support","arm","pair_id"))
        assert r["method"] not in seen[key]
        seen[key][r["method"]]=r
    records=[]
    for (policy,sup,arm,pid),twins in sorted(seen.items()):
        m,z=(twins[k] for k in ("m","z"))
        k=arm+(".r2" if sup=="R2" else ""),pid
        if m["status"]!="ok" or z["status"]!="ok" or k not in raw:
            skipped["|".join((policy,sup,arm,m["status"],z["status"],"no_native" if k not in raw else "ok"))]+=1
            continue
        x=raw[k]
        assert all(float(x[t])==float(m[t])==float(z["margin_"+t]) for t in ("v","n"))
        assert all(x[t]==m[t]==z[t] for t in ("product","bin","code","camera"))
        for target in ("10","5"):
            data=dict(policy=policy,support=sup,arm=arm,pair_id=pid,batch=m["batch"],target=target,
                      **{f:x[f] for f in ("product","camera","bin","code","coverage","V_binary_pred",
                                          "N_binary_pred","V_type_pred","V_location_pred")})
            yes=[int(v["hit"+target]) for v in (m,z)]
            fp=[int(v["fp"+target]) for v in (m,z)]
            entries=dict(alarm=yes,fp=fp,raw_yes=selected(x["V_binary_pred"]=="Yes",yes),
                         type=selected(x["V_type"],yes),location=selected(x["V_location"],yes),
                         joint=selected(x["V_joint"],yes),N_both=selected(x["N_joint"],[1-t for t in fp]),
                         rank_type=selected(x["type_rank1"],yes),rank_location=selected(x["location_rank1"],yes))
            data["switch"]={-1:"lost",0:"kept" if yes[0] else "missed",1:"added"}[yes[1]-yes[0]]
            for col,vals in entries.items():
                data["m_"+col],data["z_"+col]=vals
            records.append(data)
    assert records
    groups=defaultdict(list)
    for r in records:
        for subset in ("all",r["switch"],"product-"+r["product"],r["bin"],"batch-"+r["batch"],"code-"+r["code"]):
            groups[(r["policy"],r["support"],r["arm"],r["target"],subset)].append(r)
    summary=[y for key,values in groups.items() for y in summarize(key,values)]
    out.mkdir(parents=True)
    emit(out/"cases.csv",records)
    emit(out/"main.csv",[x for x in summary if x["subset"]=="all"])
    emit(out/"strata.csv",[x for x in summary if x["subset"]!="all"])
    write_json(out/"audit.json",dict(method="alarm AND native generation correct, role V, explicitly excluding unavailable questions. "
        "N_both counts no false alarm AND both native menus answered no visible defect. rank_* uses a strict top among concrete scores. "
        "All anomaly-conditioned normal slices are matched-pair diagnostics only.",module=digest(__file__),
        inputs=files,skipped=skipped,records=len(records),sha={f.name:digest(f) for f in out.glob("*.csv")}))
    print(len(records),len(summary),dict(skipped))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fuse",type=Path,required=True)
    p.add_argument("--native",type=Path,nargs="+",required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    analyze(**vars(p.parse_args()))
