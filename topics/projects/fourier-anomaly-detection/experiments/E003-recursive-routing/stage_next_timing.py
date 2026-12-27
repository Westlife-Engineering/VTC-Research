"""New paired measurements, retaining the previous accepted whole-request evidence."""
from __future__ import annotations

import sys

from configure import setup, timer
from control import R,get
from designs import FULL, P, M, AP, paired, write
from stage_b01 import scales
import stage_timing as first
import timing_path_more as ext
from study import path_for
from timing_schedule import SIZES
from verify_run import state_for


DOC = "records/TA02.md"
POLICY = "paired-events-v1"
# R30 is the deletion contrast needed to distinguish dropping layer 16 from changing the route.
A, B, C, D, F, G, H, I = TARGETS = [
    "r69_mad", "r34_p_111", "r39_typical_pkb", "u31_device",
    "r50_no16_ub", "r35_j_local", "r39_typical_no_mean", "r30_no16_pkb_ub"]
CONTROLS = [FULL, P, M, AP, "A192", "uniform", "ag", "u20_device"]
DIRECT = ["u09_full","e17_p_no_mean","c18_p_j"]
PROGRAMS = {**ext.PROGS, **first.PROGS}
CODE = [*first.PATHS,*ext.CODE,"configure.py","designs.py","stage_b01.py","stage_next_timing.py",
        "test_next_timing.py","test_timing_policy.py","records/TA00.md","records/TA03-screen.md"]


def preflight():
    for name,full in (("H04v",False),("H04",True)):
        write(name,ext.config(name,DOC,TARGETS,full))


def audit():
    paths = []
    for tag,n in (("H04v",72),("H04",12221)):
        file = path_for(tag,"out/summary.json")
        item = get(file)
        assert item["simulated_schema_only"] and item["images"]==n
        assert item["counts"]==dict.fromkeys(TARGETS,n)
        paths.extend([str(file.relative_to(R)),str((file.parent.parent/"receipt.json").relative_to(R))])
    return paths


def options(arms):
    _,f,s = state_for("TA01")
    assert s["status"]=="verified"
    prev = f["config"]
    assert prev["health_policy"]==POLICY and not prev.get("rejected_devices")
    assert len(set(prev["device_priority"]))==8
    return dict(device_priority=prev["device_priority"],health_policy=POLICY,extra=CODE,
                assets=[*audit(),"logs/time-next-01.log"],
                extensions={a:PROGRAMS[a] for a in arms if a in PROGRAMS})


def scale():
    sources,tags = ext.sources([FULL,*TARGETS])
    first.ready(sources)
    arms = [FULL,"resize532","resize616",*TARGETS]
    timer("TA02",[*tags,"TA01"],arms,DOC,targets=TARGETS,quality=sources,**options(arms))


def selected(tag):
    root,f,st = state_for(tag)
    cfg = f["config"]
    assert cfg["health_policy"]==POLICY and cfg["targets"]==TARGETS and not cfg.get("idle_before_ns")
    assert cfg["pool"]=="scale" and st["status"]=="verified"
    refs = scales(tag)
    assert set(refs)==set(TARGETS) and {r["chosen"] for r in refs.values()}<=set(SIZES)
    return root,refs


def missing(tag="TA02"):
    root,refs=selected(tag)
    need={r["chosen"] for r in refs.values()}-{FULL,"resize616"}
    if not need:
        print("All selected resolutions have direct quality evidence.")
        return
    assert need=={"resize532"}
    src=root/"summary.json"
    for name,prior,role in (("V02s",None,"smoke"),("V02v","V02s","regression"),("V02","V02v",None)):
        setup(name,[tag]+([prior] if prior else []),["resize532"],decision=DOC,round_id="TA02",
              stage="resize",extra=["timing_schedule.py","study.py","stage_next_timing.py"],
              assets=[str(src.relative_to(R))], k=0,samples=[role] if role else None,audit=role is not None,
              workers=6 if name=="V02s" else 8,scale_parent=tag,scale_targets=sorted(refs),
              scale_selection=refs,repeat_parent=prior,direct_sizes={"resize532":532})
    paired("SV02",["R01","V02"],DOC,[("resize532",b) for b in (FULL,P,M,"ag","A192")])


def design(refs):
    assert set(refs)==set(TARGETS)
    neighbors=sorted({r["chosen"] for r in refs.values()}-{FULL})
    arms=[z for side in zip(TARGETS,CONTROLS,strict=True) for z in side]+DIRECT+neighbors
    assert len(set(arms))==len(arms)
    pairs=[(a,b) for a in arms for b in (FULL,P,M) if a!=b]
    pairs.extend((a,b) for a in TARGETS for b in CONTROLS+DIRECT+neighbors)
    pairs.extend([(A,C),(A,H),(H,C),(G,B),(F,B),(F,I),(I,"u09_full"),(B,"u09_full")])
    # Layer 16 present/absent x distributed branch present/absent, in identical LF/UB background.
    facts={"tap16_side":[I,"u09_full",F,B]}
    return arms,list(dict.fromkeys(pairs)),facts


def timed(tag="TA02"):
    _,refs = selected(tag)
    arms,pairs,facts = design(refs)
    quality,tags = ext.sources(arms)
    first.ready(quality)
    timer("TA03",tags+[tag],arms,DOC,pool="latency_A",quality=quality,
          scales={a:tag for a in refs},**options(arms))
    paired("STA03",tags,DOC,pairs,facts,arms=arms,timing=("TA03",arms),amount=3_000_000_000)


if __name__=="__main__":
    {"H04":preflight,"TA02":scale,"V02":missing,"TA03":timed}[sys.argv[1]](*sys.argv[2:])
