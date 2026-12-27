"""Publish only compact, source-derived summaries from registered CPU runs."""
from __future__ import annotations
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from control import E,R,sha,get
from study import path_for,INDEX
from paired import LIMIT,METRICS,REPS


def render(value):
    if value is None:
        return ""
    if isinstance(value,bool):
        return int(value)
    if isinstance(value,float):
        assert math.isfinite(value)
        return format(value,".7g")
    if isinstance(value,list):
        return "|".join(map(str,value))
    assert not isinstance(value,dict)
    return value


def project(row,keys):
    return {k:row[k] for k in keys}


def ci(row,metrics):
    return {k+"_"+part:row[k][part] for k in metrics for part in ["point","lo","hi","valid"]}


def expose(row,section,metrics):
    return {k+"_"+name:val for k in metrics for name,val in row[section][k].items()}


def output(folder,name,records):
    records=list(records)
    if not records:
        return
    keys=list(dict.fromkeys(k for r in records for k in r))
    target=folder/(name+".csv")
    with target.open("w",newline="") as f:
        writer=csv.DictWriter(f,keys,lineterminator="\n")
        writer.writeheader()
        for r in records:
            writer.writerow({k:render(v) for k,v in r.items()})


PAIR=["dataset","candidate","reference"]


def pair_rows(s):
    for r in s["pairs"]:
        extra={}
        if r["dataset"]!="equal":
            extra=dict(**expose(r,"transitions",LIMIT),**expose(r,"guard",LIMIT),
                       **{"fixed_"+k:v for k,v in ci(r["fixed_threshold"],LIMIT).items()})
        yield dict(**project(r,PAIR),**ci(r,METRICS),**extra)


def classes(detail):
    grouped=defaultdict(list)
    for r in detail["leave_product"]:
        grouped[tuple(r[k] for k in PAIR)].append(r)
    for key,items in grouped.items():
        row=dict(zip(PAIR,key))
        for metric in LIMIT:
            ok=[r for r in items if r[metric] is not None]
            if not ok:
                continue
            worst=min if metric!="fpr" else max
            low=worst(ok,key=lambda r:r[metric])
            row[metric+"_min"]=min(r[metric] for r in ok)
            row[metric+"_max"]=max(r[metric] for r in ok)
            row[metric+"_worst_without"]=low["removed"]
        yield row


def paired(folder,s,d,*,split="A"):
    assert split in ("A","B") and s["split"]==split and s["resamples"]==REPS
    output(folder,"quality",(dict(**project(r,["dataset","arm"]),**ci(r,METRICS),
            **{m+"_n":r["denominator"][m] for m in METRICS},
            **{m+"_hits":r["numerator"][m] for m in METRICS if m!="macro_auroc"}) for r in s["quality"]))
    output(folder,"pairs",pair_rows(s))
    output(folder,"drop_product",classes(d))
    output(folder,"effects",(dict(**project(r,["dataset","factorial","effect"]),**ci(r,METRICS)) for r in s["effects"]))
    output(folder,"time",(dict(**project(r,["dataset","arm","images","groups","observations",
            "peak_bytes","transfer_peak_bytes","transfer_mean_bytes","resident_bytes","p95_tail_groups"]),**ci(r,["p50","p95"])) for r in s["timing"]))
    output(folder,"ratios",(dict(**project(r,PAIR),**ci(r,["p50","p95"]),
        **{"flips_"+k:v for k,v in r["delete_unstable"].items()}) for r in s["ratios"]))


def compare_real(s,q):
    rows={tuple(r[k] for k in PAIR):r for r in q["pairs"] if r["dataset"]!="equal"}
    n=0
    for r in s["comparisons"]:
        if r["variant"]!="real":
            continue
        row=rows[tuple(r[k] for k in PAIR)]
        fixed=r["threshold"]=="fixed_parent"
        for m in LIMIT:
            expected=(row["fixed_threshold"] if fixed else row)[m]
            for key in ("point","lo","hi","valid"):
                assert abs(expected[key]-r[m][key])<1e-10 or expected[key]==r[m][key]
            if not fixed:
                changes=r["transitions"][m]
                assert row["transitions"][m]==dict(n=changes["images"],rescued=changes["rescued"],lost=changes["lost"])
            n+=1
    assert n==36
    return n


def exports(tag):
    src=path_for(tag,"out/summary.json")
    summary=get(src)
    folder=E/"results"/tag
    folder.mkdir(exist_ok=True)
    receipt=get(INDEX/(tag+".json"))
    record=get(E/"results/runs"/(receipt["run_id"]+".json"))
    kind=record["kind"]
    assert record["acceptance"]["summary"]["sha256"]==sha(src)
    checks=dict(source=receipt["run_id"],sha256=sha(src),receipt=receipt["receipt"])
    if kind=="score-only" and "quality" in summary:
        p=path_for(tag,"out/details.json")
        checks["details"]=sha(p)
        paired(folder,summary,get(p))
    elif "comparisons" in summary:
        other=path_for("S01","out/summary.json")
        checks.update(real_contrasts_verified=compare_real(summary,get(other)),paired_sha=sha(other))
        output(folder,"offsets",(dict(**project(r,[*PAIR,"threshold","variant"]),**ci(r,LIMIT),
                    **{"gap_"+k:v for k,v in ci(r["gap_to_real"],LIMIT).items()},
                    **expose(r,"transitions",LIMIT)) for r in summary["comparisons"]))
        output(folder,"switches",(dict(**project(r,PAIR),endpoint=m,n=r[m]["n"],change=u,**r[m][u])
               for r in summary["switches"] for m in LIMIT for u in ("actions","branches") if u in r[m]))
    elif "changes" in summary and "parent_matches" in summary:
        assert set(summary["parent_matches"].values())=={summary["images"]}
        output(folder,"paths",(dict(**project(r,["dataset","role","parent","arm"]),endpoint=endpoint,**v)
               for r in summary["changes"] for endpoint,v in {"whole":{k:r[k] for k in r if k in ("images","groups")
                  or k.endswith("_changes") or k.endswith("_changed_groups")},**r["endpoints"]}.items()))
    else:
        raise ValueError(tag)
    checks["tables"]={p.name:sha(p) for p in sorted(folder.glob("*.csv"))}
    with (folder/"source.json").open("w") as f:
        json.dump(checks,f,indent=2,sort_keys=True)
        f.write("\n")
    print(tag,checks["source"],len(checks["tables"]),"tables")


if __name__=="__main__":
    for name in sys.argv[1:]:
        exports(name)
