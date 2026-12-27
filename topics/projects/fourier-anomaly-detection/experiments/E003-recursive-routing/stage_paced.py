"""Uniform gaps only after exhausting continuous device eligibility. No selection from failed timings."""
from __future__ import annotations
import sys
from control import E,R,get,sha
from configure import setup,timer
from designs import paired,FULL,M,P,AP
from study import path_for
from timing_devices import qualify
from timing_schedule import SIZES,edge
from time_followup import measured
from stage_timing import PATHS,PROGS,TARGETS,ready,structure,sources,devices
from verify_run import state_for
from cadence import IDLE_NS

DOC="records/TC00.md"
HISTORY=("T00","T00a","T00b","T01","T01a","T01b","T01c","T01d")
ALL=["ag",M,*TARGETS]
EXTRA=[*PATHS,"stage_paced.py","test_paced.py","stage_b01.py","configure.py","designs.py",
       "records/T00.md","records/T01.md","records/T02.md","timing_preflight.py",
       "timing_retry.py","test_timing_retry.py"]
BASIS="provenance/loaded-health-pre-T00a.jsonl"


def clean_history():
    assets=[BASIS,"logs/paths-clock-01.log","logs/cadence-01.log","logs/switch-08.log","logs/paced-01.log","logs/hardware-retry-01.log"]
    report=qualify(R/BASIS)
    assert report["run"]==state_for("R04")[0].name
    blocked=set()
    for tag in HISTORY:
        root,f,st=state_for(tag)
        cfg=f["config"]
        assert cfg["stage"]=="latency" and "idle_before_ns" not in cfg
        assert st["status"]=="failed" and get(E/f"results/runs/{root.name}.json")["status"]=="failed"
        folder=root/"attempt-001/shard-00"
        h=get(folder/"health.json")
        from timing_retry import hardware,readlines
        from timing_schedule import POOLS
        expected=len(cfg["arms"])*(cfg["warmup"]+cfg["passes"]*POOLS[cfg["pool"]])
        hardware(h,list(readlines(folder/"health.jsonl")),expected)
        assert h["flags"] and h["status"]=="rejected" and h["uuid"] not in blocked
        assert h["uuid"]==get(folder/"launch.json")["card"]["uuid"]
        assert not get(folder/"error.json")["oom"]
        blocked.add(h["uuid"])
        assets.extend(str((folder/name).relative_to(R)) for name in ("error.json","health.json","health.jsonl"))
    assert blocked==set(report["priority"])
    return report["priority"],assets


def preflight():
    result=path_for("H02","out/summary.json")
    h=get(result)
    assert h["simulated_schema_only"] and h["images"]==12221 and h["counts"]=={a:12221 for a in TARGETS}
    return [str(p.relative_to(R)) for p in (result,result.parent.parent/"receipt.json")]


def tc00():
    priority,assets=clean_history()
    quality,tags=sources([FULL,*ALL])
    ready(quality)
    assert not set(tags)&set(HISTORY)
    arms=[FULL,"resize532","resize616",*ALL]
    assert len(set(arms))==len(arms)==15
    timer("TC00",tags,arms,DOC,targets=ALL,quality=quality,extensions=PROGS,extra=EXTRA,
          device_priority=priority,idle_before_ns=IDLE_NS,retry_parent=HISTORY[-1],
          assets=[*assets,*preflight()])


def selected(tag):
    _,cfg,obj,_=measured(tag)
    assert cfg["pool"]=="scale" and cfg["idle_before_ns"]==IDLE_NS
    assert cfg["targets"]==ALL and cfg["name"].startswith("TC00")
    assert obj["cadence"]["requests"]==1710 and obj["cadence"]["lower_gap_ns"]>=IDLE_NS
    assert set(obj["scale"])==set(ALL)
    return obj["scale"]


def missing(tag):
    refs=selected(tag)
    assert {r["chosen"] for r in refs.values()}<=set(SIZES)
    _,known,state=state_for("V00")
    assert state["status"]=="verified" and known["config"]["arms"]==["resize616"]
    remain={r["chosen"] for r in refs.values()}-{FULL,"resize616"}
    if not remain:
        print("No new resize prediction needed.")
        return
    assert remain=={"resize532"}
    src=state_for(tag)[0]/"summary.json"
    for name,prior,role in (("V02s",None,"smoke"),("V02v","V02s","regression"),("V02","V02v",None)):
        setup(name,[tag]+([prior] if prior else []),["resize532"],decision=DOC,round_id="TC00",stage="resize",
              extra=["timing_schedule.py","study.py","stage_paced.py"],assets=[str(src.relative_to(R))],
              k=0,samples=[role] if role else None,audit=role is not None,workers=6 if name=="V02s" else 8,
              scale_parent=tag,scale_targets=sorted(refs),scale_selection=refs,repeat_parent=prior,
              direct_sizes={"resize532":edge("resize532")})
    paired("SV02",["R01","V02"],DOC,[("resize532",b) for b in (FULL,P,M,"ag","A192")])


def design(refs):
    assert set(refs)==set(ALL)
    assert {v["chosen"] for v in refs.values()}<=set(SIZES)
    arms,pairs,facts=structure({a:refs[a] for a in TARGETS})
    resize=sorted({v["chosen"] for v in refs.values()}-{FULL})
    arms.extend(a for a in resize if a not in arms)
    pairs.extend((a,b) for a in arms for b in (FULL,P,M) if a!=b)
    pairs.extend(("ag",b) for b in arms if b!="ag")
    pairs.extend((a,b) for b in resize for a in (P,M,AP,"A192",*TARGETS))
    pairs=list(dict.fromkeys(pairs))
    assert len(arms)==len(set(arms))==19+len(resize)
    assert all((a,refs[a]["chosen"]) in pairs for a in ALL)
    return arms,pairs,facts


def tc03(tag):
    refs=selected(tag)
    arms,pairs,facts=design(refs)
    quality,tags=sources(arms)
    ready(quality)
    _,assets=clean_history()
    timer("TC03",tags+[tag],arms,DOC,pool="latency_A",quality=quality,extensions=PROGS,
          scales={a:tag for a in refs},idle_before_ns=IDLE_NS,**devices(tag),
          extra=EXTRA,assets=[*assets,*preflight()])
    paired("STC03",tags,DOC,pairs,facts,arms=arms,timing=("TC03",arms),amount=3_000_000_000)


if __name__=="__main__":
    {"TC00":tc00,"V02":missing,"TC03":tc03}[sys.argv[1]](*sys.argv[2:])
