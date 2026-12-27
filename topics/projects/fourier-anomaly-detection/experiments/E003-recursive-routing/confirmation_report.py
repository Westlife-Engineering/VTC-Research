"""One result for the frozen CB01 system. No candidate selection and no calibration on B."""
from __future__ import annotations

from collections import Counter,defaultdict
from pathlib import Path
import sys

from control import E,R,put,get,sha,digest
from study import path_for,select_paths,info,check_stop
from runio import rows
from verify_run import readlines,state_for
from confirmation_gate import check,verified_rows,sequence,MARK,FREEZE
from confirmation_score import compute
from confirmation_stats import assess
from confirmation_verify import match_timing
from qualification import structure
import timing_sensitivity as te
import paired


def registered_decision(out,summary,params):
    """Use the same JSON-native scalars as A, including Boolean CI failures."""
    paired.write(out/"summary.json",summary)
    return assess(get(out/"summary.json"),**params)


def predictions(cfg,originals,clock):
    """No outcome or routed decision from A serves as a calibration score."""
    cal={r["id"]:r for r in originals}
    assert len(cal)==len(originals)==9840
    seen=set()
    first={(r["id"],r["arm"]):r for r in clock if r["pass_id"]==0}
    assert len(first)*2==len(clock)
    for path in select_paths(["CB01q"],scope=cfg):
        check_stop()
        for r in readlines(path):
            k=r["id"],r["arm"]
            assert r["role"]=="B" and k not in seen
            if k in first:
                match_timing(first.pop(k),r)
            seen.add(k)
            yield r
    assert not first
    sources=cfg["comparison"]
    assert len(seen)==1506*len(sources)
    for tag in sorted(set(sources.values())):
        _,f,_=state_for(tag)
        assert f["samples"]["calibration"]==get(FREEZE)["calibration_hash"]
        for path in select_paths([tag]):
            check_stop()
            for r in readlines(path):
                if r["role"]!="calibration" or sources.get(r["arm"])!=tag:
                    continue
                k=r["id"],r["arm"]
                assert k not in seen and cal[k[0]]["sha256"]==r["sha256"] and not cal[k[0]]["label"]
                assert r["score"]==r["yes"]-r["no"] and r["hit"] is r["defect"] is None
                seen.add(k)
                yield r
    assert len(seen)==(1506+9840)*len(sources)


def sensitive(source,clock_rows,warm,clock,baseline,out,*,scope):
    root,f,s,files=info(source,scope=scope)
    cfg=f["config"]
    work=root/"attempt-001/shard-00"
    assert cfg["health_policy"]==te.POLICY and cfg["pool"]=="latency_B"
    assert not (root/"interference.jsonl").exists() and files==[str(work/"timings.jsonl")]
    run=get(root/"summary.json")
    assert sha(root/"summary.json")==get(root/"review.json")["details"]["time_summary"]
    setup,done=get(work/"setup.json"),get(work/"done.json")
    for key in ("setup.json","timings.jsonl","warm.jsonl","health.jsonl","health.json"):
        file=work/key
        assert sha(file)==done["files"][str(file)]["sha256"]
    arms=cfg["arms"]
    assert arms==baseline["design"]["arms"]==done["arms"]
    assert run["quality_matches"]==run["paired"]==200*len(arms)
    plan=[(j,i,a) for j,i,cycle in sequence(arms,warm,clock_rows,"latency_B") for a in cycle]
    assert setup["plan"]==done["plan"]==digest(plan) and done["images"]==200
    records=[*readlines(work/"warm.jsonl"),*clock]
    readings=list(readlines(work/"health.jsonl"))
    health=te.health.verify(readings,setup["uuid"],setup["pid"],expected_requests=len(plan),policy=te.POLICY)
    assert health==run["health"]==get(work/"health.json") and health["status"]=="accepted"
    assert te.cadence.verify(readings,cfg)==run["cadence"]
    items={s["id"]:s for s in warm+clock_rows}
    notes,events=te.flags(records,readings,plan,items,setup["uuid"],setup["pid"])
    assert len(events)==health["flags"]
    data=defaultdict(dict)
    for r in clock:
        data[r["id"]][r["pass_id"],r["arm"]]=r
    samples=sorted(clock_rows,key=lambda s:s["id"])
    result,warnings,details=te.analyze(samples,data,notes,baseline,check_stop)
    for a in arms:
        details.extend(te.arm_rows("warm",[s["id"] for s in warm],a,notes,warm=True))
    te.save(out/"pairs.csv",result)
    te.save(out/"warnings.csv",warnings)
    te.save(out/"arms.csv",details)
    te.save(out/"events.csv",events,te.EVENTS)
    put(out/"health.json",dict(health=health,scale=run["scale"],tag=source,source=root.name,
        mask=te.MASK,filters=te.MODES,quality_matches=run["quality_matches"],scope=setup["scopes"],
        warned_requests=sum(t["flag"] for (_,j,_),t in notes.items() if j>=0),
        warned_warm=sum(t["flag"] for (_,j,_),t in notes.items() if j<0),
        event_counts=dict(Counter(e["edge"] for e in events))),new=True)
    return run


def main(path):
    state=get(path)
    cfg=state["config"]
    seal=check(cfg)
    assert (cfg["seed"],cfg["resamples"])==(42,2000)
    assert state["code"]["confirmation_score.py"]==sha(E/"confirmation_score.py")
    design=get(E/cfg["design"])
    assert seal["design"]==design
    tag=cfg["development"]
    assert cfg["entry"]==seal["entry"] and seal["development"]==tag
    b=verified_rows("B",cfg)
    clock_rows=verified_rows("latency_B",cfg)
    cal,warm=rows(["calibration"]),rows(["latency_warm"])
    assert seal["calibration_hash"]==state["samples"]["calibration"]
    assert not {r["group_id"] for r in cal+warm}&{s["group_id"] for s in b}
    panel={s["id"]:s for s in b}
    assert all(panel[r["id"]]==r for r in clock_rows)
    event,=cfg["timing"]
    clock_file,=select_paths([event],"timings.jsonl",scope=cfg)
    clock=list(readlines(clock_file))
    assert len(clock)==400*len(design["arms"])
    out=path.parent/"out"
    out.mkdir()
    with (out/"cases.jsonl").open("x") as examples:
        s,d=compute("B",design,b,cal,predictions(cfg,cal,clock),clock_rows,clock,examples)
    check_stop()
    assert s["split"]=="B" and len(d["products"])==27 and len(s["quality"])==2*len(design["arms"])
    old=get(path_for("S"+tag,"out/details.json"))
    cuts={(x["dataset"],x["product"]):x["thresholds"] for x in old["products"]}
    for x in d["products"]:
        assert all(cuts[x["dataset"],x["product"]][a]==t for a,t in x["thresholds"].items())
    actual=sensitive(event,clock_rows,warm,clock,s,out,scope=cfg)
    params=cfg["entry"]
    candidate=seal["candidate"]
    assert actual["scale"][candidate]["frozen"]==seal["scale"]
    proof=params["structure"]
    assert structure(candidate,params["parent"],next(iter(proof["removed"]),""),s)==proof
    decision=registered_decision(out,s,params)
    assert decision["resize_matched"]==actual["scale"][candidate]["matched"]
    assert decision["candidate"]==candidate and decision["status"] in ("failed","confirmed","unconfirmed")
    paired.write(out/"details.json",d)
    put(out/"decision.json",decision,new=True)
    put(out/"audit.json",dict(opened=sha(MARK),freeze=sha(FREEZE),samples=state["samples"],
        parents=state["parents"],receipts=state["receipts"],code=state["code"],split="B",
        locked_thresholds=len(cuts)*len(design["arms"]),timed_requests=len(clock),
        outputs={k:sha(out/k) for k in cfg["outputs"] if k!="audit.json"}),new=True)
    assert check(cfg)==seal


def _terminal_tables(tag):
    """Allow only the registered aggregates. Drop image identifiers from events on read."""
    import csv
    from confirmation_gate import closed_report
    from reference_tables import Export
    root,files=closed_report(tag)
    allowed={"summary.json","details.json","health.json","arms.csv","pairs.csv",
             "warnings.csv","events.csv","decision.json"}
    class Reports(Export):
        def source(self,phase,key):
            if phase!=tag or key not in allowed:
                raise PermissionError("not a terminal report table")
            path=root/"out"/key
            stamp=files["out/"+key]["sha256"]
            assert sha(path)==stamp
            self.sources[tag+"/"+key]=dict(source=root.name,sha256=stamp)
            if key.endswith(".json"):
                return get(path)
            with path.open() as f:
                rows=csv.DictReader(f)
                if key=="events.csv":
                    return [{k:r[k] for k in ("edge","request","arm","pass_id","utc","temperature",
                                               "sm","power_mw","masked","ms")} for r in rows]
                return list(rows)
    return Reports(tag)


def export(tag):
    from review_tables import subset
    import tables
    ex=_terminal_tables(tag)
    summary=ex.source(tag,"summary.json")
    assert summary["split"]=="B"
    tables.paired(ex.base,summary,ex.source(tag,"details.json"),split="B")
    for k in ("quality","pairs","drop_product","time","ratios"):
        ex.tables[k+".csv"]=sha(ex.base/(k+".csv"))
    meta=ex.source(tag,"health.json")
    h=meta["health"]
    ex.add("health",[dict(source=meta["source"],device=h["uuid"],mask=meta["mask"],
        flagged=meta["warned_requests"],warm_flagged=meta["warned_warm"],flag_readings=h["flags"],
        thermal_delta=h["thermal_delta"],quality_matches=meta["quality_matches"])])
    subset(ex,tag,"arms",lambda r:r["direction"] in ("both","warm") and r["condition"]=="all")
    subset(ex,tag,"pairs",lambda r:r["dataset"]=="mixed",rename="sensitivity")
    subset(ex,tag,"warnings",lambda r:r["direction"]=="both" and r["dataset"]=="mixed")
    events=ex.source(tag,"events.csv")
    if events and len(events)<=160:
        ex.add("boundaries",events)
    decision=ex.source(tag,"decision.json")
    assert decision["split"]=="B"
    put(ex.base/"decision.json",decision)
    ex.tables["decision.json"]=sha(ex.base/"decision.json")
    assert ex.tables["decision.json"]==ex.sources[tag+"/decision.json"]["sha256"]
    ex.end()
    print(decision["candidate"],decision["status"],decision["point_pass"],decision["conservative_pass"])


if __name__=="__main__":
    if sys.argv[1]=="export":
        from control import lock
        with lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))
