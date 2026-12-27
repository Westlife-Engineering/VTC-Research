"""D132. Link two observed elastic timings to their same-pass endpoint requests."""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import sys

from control import get, lock, put, sha
from designs import write
from mask_effects import flags
import mixture_stats as ms
import paired as p
import study as st


PARENTS=["TA07","STA07","DTA07e"]
# The implementation tag, request identity, ordering and instrumentation can differ.
# Keep all scientific inputs, model outputs, action, clock units and branch metadata.
SEPARATE={"arm","ms","start_ns","end_ns","before","after","request","peak_bytes","reserved_bytes"}


def config(name="D132"):
    return dict(name=name,kind="analysis",program="mixture_study.py",decision="records/D132.md",
                parents=PARENTS,pred=[],timing=["TA07"],samples=["latency_A"],
                code=["mixture_stats.py","test_mixture_stats.py","test_mixture_study.py",
                      "clock_effects.py","timing_sensitivity.py","paired.py","mask_effects.py",
                      "mask_plan.py","cadence.py","health.py","reference_tables.py","review_tables.py"],
                seed=p.SEED,resamples=p.REPS,arms=list(ms.ARMS),reserve_bytes=100_000_000,
                outputs=["summary.json",*(key+".csv" for key in ms.TABLES)])


def link(data):
    counts={a:0 for a in ms.DYNAMIC}
    def evidence(r):
        return {k:v for k,v in r.items() if k not in SEPARATE}
    for i,pairs in data.items():
        for j in (0,1):
            gate=pairs[j,ms.LONG]["branch"]
            assert gate in ("H","L") and pairs[0,ms.LONG]["branch"]==gate
            for branch,a in zip(("H","L"),ms.DYNAMIC,strict=True):
                b=ms.SHORT if gate==branch else ms.LONG
                r=pairs[j,a]
                assert (r["arm"],r["id"],r["pass_id"],r["branch"],r["k"])==(a,i,j,gate,72 if gate==branch else 192)
                assert r["request"]!=pairs[j,b]["request"] and pairs[j,b]["arm"]==b
                assert evidence(r)==evidence(pairs[j,b]),(i,j,a,b)
                counts[a]+=1
    return counts


def read_csv(tag,file):
    with st.path_for(tag,"out/"+file+".csv").open() as stream:
        return list(csv.DictReader(stream))


def close(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-12),(x,y)


def reconcile(tables,quality):
    original={(r["dataset"],r["candidate"],r["reference"]):r for r in quality["ratios"]}
    cost={(r["dataset"],r["arm"],r["gate"]):r for r in read_csv("STA07","cost") if r["pool"]=="latency_A"}
    events={(r["dataset"],r["candidate"],r["reference"],r["filter"]):r for r in read_csv("DTA07e","pairs")}
    seen=set()
    for row in tables["cost"]:
        d,g,a,b,k=(row[key] for key in ("dataset","branch","candidate","reference","filter"))
        key=d,g,a,b,k
        assert key not in seen
        seen.add(key)
        if b=="splice":
            continue
        assert b==ms.LONG
        if k=="all":
            r=cost[d,a,g if g!="*" else "all"]
            for name,v in (("observations",1),("n_short",2),("n_long",2),("n_H",2),("n_L",2)):
                field={"n_short":"k72","n_long":"k192","n_H":"high","n_L":"low"}.get(name,name)
                assert row[name]==v*int(r[field])
            close(row["mean_delta_point"],r["paired_mean_ms"])
            close(row["matched_p50_point"],r["paired_median_ms"])
            for q in ("p50","p95"):
                close(row["ratio_"+q+"_point"],r[q+"_ratio"])
                if g=="*":
                    for h,value in original[d,a,b][q].items():
                        close(row["ratio_"+q+"_"+h],value)
        if g=="*":
            previous=events[d,a,b,k]
            for q in ("p50","p95"):
                close(row["ratio_"+q+"_point"],previous["ratio_"+q+"_point"])
            for name in ("observations","images","groups","forward","reverse"):
                assert int(previous[name])==row[name]
    want={(d,g,a,b,"all") for d,g in (("MVTec","*"),("VisA","*"),("mixed","*"),("mixed","H"),("mixed","L"))
          for a in ms.DYNAMIC for b in (ms.LONG,"splice")}
    want.update(("mixed","*",a,ms.LONG,k) for a in ms.DYNAMIC for k in ("pass_clean","image_clean"))
    assert seen==want
    return len(seen)


def main(path):
    state=get(path)
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert state["config"]==config(state["name"]) and (p.SEED,p.REPS)==(42,2000)
    assert tuple(ms.DYNAMIC)==("b109_H_short","b109_L_short")
    path_ids=st.manifest("latency_A")
    parents={}
    for j,name in enumerate(PARENTS):
        root,f,receipt,paths=st.info(name)
        assert state["parents"][j]==root.name and state["receipts"][name]==receipt["receipt"]
        assert f["samples"]["latency_A"]==state["samples"]["latency_A"]==sha(path_ids)
        if name=="TA07":
            assert len(paths)==1 and Path(paths[0]).name=="timings.jsonl"
            files=paths
        else:
            assert f["receipts"]["TA07"]==state["receipts"]["TA07"]
            assert state["code"]["paired.py"]==f["code"]["paired.py"]
        parents[name]=f
    event=parents["DTA07e"]
    for k in ("clock_effects.py","timing_sensitivity.py"):
        assert event["code"][k]==state["code"][k]
    official=get(st.path_for("STA07","out/summary.json"))
    audit=get(st.path_for("DTA07e","out/summary.json"))
    assert official["split"]=="A" and audit["tag"]=="TA07" and audit["health"]["status"]=="accepted"
    assert audit["source"]==state["parents"][0] and audit["quality_matches"]==3600
    assert official["design"]["timed_arms"]==audit["design"]["timed_arms"]==parents["TA07"]["config"]["arms"]
    ids={r["id"]:r for r in p.records([path_ids])}
    rows,arms,data=p.timing_data(ids,official["design"],path_ids,files)
    assert len(arms)==18 and len(rows)==len(ids)==200 and set(ms.ARMS)<=set(arms)
    tied=link(data)
    warnings=flags(read_csv("DTA07e","events"),data)
    assert len(warnings)==audit["warned_requests"]
    st.check_stop()
    tables=ms.evaluate(rows,data,warnings,st.check_stop)
    checks=reconcile(tables,official)
    assert set(tables)==set(ms.TABLES)
    out=path.parent/"out"
    out.mkdir()
    for key,table in tables.items():
        assert table
        with (out/(key+".csv")).open("x",newline="") as stream:
            writer=csv.DictWriter(stream,list(dict.fromkeys(c for row in table for c in row)),lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    put(out/"summary.json",dict(samples=state["samples"],parents=state["receipts"],seed=p.SEED,resamples=p.REPS,
        matched=tied,comparisons=checks,events=len(warnings),input_sha=sha(files[0]),
        tables={k:len(v) for k,v in tables.items()}),new=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        write("D132",config())
    elif sys.argv[1]=="export":
        from reference_tables import Export
        from review_tables import subset
        with lock("timing",shared=True):
            name=sys.argv[2]
            ex=Export(name)
            ex.source(name,"summary.json")
            for key in ms.TABLES:
                subset(ex,name,key)
            ex.end()
    else:
        main(Path(sys.argv[1]))
