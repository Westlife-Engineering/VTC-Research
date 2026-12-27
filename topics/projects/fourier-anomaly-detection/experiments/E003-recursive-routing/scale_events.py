"""D131. Apply the existing paired event rules to the four independent scale rosters."""
from __future__ import annotations
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np

import paired as p
from paired import check
from timing_schedule import SIZES,sequence,choose_scale
import timing_sensitivity as events

SOURCE=["TA00","TA02","TA04","TA06"]
OUTPUT=("overview","arms","pairs","warnings","events")


def config(name="D131"):
    return dict(name=name,kind="analysis",program="scale_events.py",decision="records/D131.md",
        parents=SOURCE,pred=[],timing=SOURCE,samples=["latency_warm","scale"],reps=2000,seed=42,
        controls=list(SIZES),mask=events.MASK,filters=list(events.MODES),reserve_bytes=100_000_000,
        code=["paired.py","time_followup.py","clock_effects.py","cadence.py","timing_sensitivity.py",
              "timing_schedule.py","health.py","test_timing_sensitivity.py","test_scale_events.py",
              "reference_tables.py","tables.py","records/TA00.md","TIMING_SENSITIVITY.md"],
        outputs=["summary.json",*(s+".csv" for s in OUTPUT)])


def summarize(rows,arms,data,pairs):
    timed,ratios=[],[]
    for ds,part,w in events.pools(rows):
        q={}
        for a in arms:
            ms=np.array([data[r["id"]][j,a]["ms"] for r in part for j in (0,1)])
            q[a]=p.quantiles(ms,w)
            for k,n in (("p50",50),("p95",95)):
                check(abs(q[a][k][0]-np.percentile(ms,n))<1e-9,"quantile")
            timed.append(dict(dataset=ds,arm=a,images=len(part),groups=len(w)-p.BASE,observations=len(ms),
                              **{k:p.interval(v) for k,v in q[a].items()}))
        for a,b in pairs:
            ratios.append(dict(dataset=ds,candidate=a,reference=b,**{k:p.interval(x/q[b][k]) for k,x in q[a].items()}))
    return dict(design=dict(arms=arms,pairs=pairs),timing=timed,ratios=ratios)


def run(tag,st,state,out):
    from time_followup import measured
    root,c,summary,raw=measured(tag)
    f=st.get(root/"frozen.json")
    work=root/"attempt-001/shard-00"
    done=st.get(work/"done.json")
    setup=st.get(work/"setup.json")
    check(state["receipts"][tag]==st.sha(root/"review.json") and c["pool"]=="scale" and
          c["samples"]==state["config"]["samples"] and c["health_policy"]==events.POLICY,"timing plan")
    check(all(f["code"][k]==state["code"][k] for k in ("health.py","cadence.py","timing_schedule.py")),"policy")
    check(f["samples"]==state["samples"] and Path(raw)==work/"timings.jsonl","role")
    for k in ("setup.json","health.jsonl","health.json","warm.jsonl","timings.jsonl"):
        check(st.sha(work/k)==done["files"][str(work/k)]["sha256"],"original upload")
    warm,batch=(list(p.records([st.manifest(k)])) for k in c["samples"])
    items={r["id"]:r for r in warm+batch}
    arms=c["arms"]
    plan=[(j,i,a) for j,i,cycle in sequence(arms,warm,batch,"scale") for a in cycle]
    check(st.digest(plan)==setup["plan"]==done["plan"] and len(items)==62,"paired schedule")
    readings=list(p.records([work/"health.jsonl"]))
    h=events.health.verify(readings,setup["uuid"],setup["pid"],expected_requests=len(plan),policy=events.POLICY)
    check(h==summary["health"] and h["status"]=="accepted" and events.cadence.verify(readings,c)==summary["cadence"],"events")
    measured_rows=list(p.records([raw]))
    allrows=list(p.records([work/"warm.jsonl"]))+measured_rows
    flags,alarms=events.flags(allrows,readings,plan,items,setup["uuid"],setup["pid"])
    check(len(alarms)==h["flags"] and len(measured_rows)==104*len(arms) and len(allrows)==len(plan),"roster")
    data,times=defaultdict(dict),defaultdict(list)
    for r in measured_rows:
        check(r["role"]=="scale" and r["pass_id"] in (0,1),"measurement split")
        data[r["id"]][r["pass_id"],r["arm"]]=r
        times[r["arm"]].append(r["ms"])
    choice=choose_scale(times,c["targets"])
    check(choice==summary["scale"] and len(data)==52 and all(len(v)==2*len(arms) for v in data.values()),"scale drift")
    pairs=[[a,b] for b in c["targets"] for a in SIZES]
    check(len(pairs)==3*len(choice) and not (set(choice)&set(SIZES)),"targets")
    rows=sorted(batch,key=lambda r:r["id"])
    baseline=summarize(rows,arms,data,pairs)
    contrasts,warning,details=events.analyze(rows,data,flags,baseline,st.check_stop)
    for a in arms:
        details.extend(events.arm_rows("warm",[r["id"] for r in warm],a,flags,warm=True))
    for r in contrasts:
        target=choice[r["reference"]]
        chosen=r["candidate"]==target["chosen"]
        gap=abs(r["ratio_p50_point"]-1)
        r.update(chosen=chosen,match=gap<=.05+1e-12)
        if r["dataset"]=="mixed" and r["filter"]=="all" and chosen:
            check(math.isclose(target["ratio"],r["ratio_p50_point"],abs_tol=1e-12)
                  and r["match"]==target["matched"],"mismatched scale decision")
    for key,values in (("arms",details),("pairs",contrasts),("warnings",warning),("events",alarms)):
        out[key].extend(dict(tag=tag,**r) for r in values)
    out["overview"].append(dict(tag=tag,run=root.name,device=h["uuid"],mask=events.MASK,arms=len(arms),
        images=len(rows),groups=len({r["group_id"] for r in rows}),measurements=len(measured_rows),warm=done["warm"],
        flag_readings=h["flags"],flagged=sum(r["flag"] for (_,j,_),r in flags.items() if j>=0),
        warm_flagged=sum(r["flag"] for (_,j,_),r in flags.items() if j<0),thermal_delta=h["thermal_delta"]))
    return baseline


def main(file):
    import study as st
    state=st.get(file)
    check(config(state["name"])==state["config"] and (p.SEED,p.REPS)==(42,2000),"design")
    out={k:[] for k in OUTPUT}
    stats={tag:run(tag,st,state,out) for tag in SOURCE}
    root=file.parent/"out"
    root.mkdir()
    for key,records in out.items():
        events.save(root/(key+".csv"),records)
    p.write(root/"summary.json",dict(split="scale",seed=42,reps=2000,samples=state["samples"],
            parents=state["receipts"],timing=stats,counts={k:len(v) for k,v in out.items()}))


def export(tag="D131"):
    from reference_tables import Export
    ex=Export(tag)
    meta=ex.source(tag,"summary.json")
    check(meta["split"]=="scale" and list(meta["timing"])==SOURCE,"pool")
    for k in OUTPUT:
        data=ex.source(tag,k+".csv")
        check(len(data)==meta["counts"][k],"length")
        if k=="events":
            data=[{a:b for a,b in v.items() if a!="id"} for v in data]
        if k=="arms":
            data=[v for v in data if v["condition"]=="all" and v["direction"] in ("warm","both")]
        if k=="warnings":
            data=[v for v in data if v["dataset"]=="mixed" and v["direction"]=="both" and
                  v["side"] in ("candidate_only","reference_only","both") and int(v["observations"])]
        if k=="pairs":
            data=[v for v in data if v["chosen"]=="True" and v["dataset"]=="mixed"]
        ex.add(k,data)
    ex.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        from control import lock
        with lock("timing",shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))
