"""Pre-declared R94 same-card, fully interleaved timing and qualification."""
from __future__ import annotations

import sys

from configure import setup, timer
from launch import FROZEN
from control import R, get
from designs import paired, FULL, P, M, AP
from overlap_verify import ARMS, PARENT
from stage_b01 import scales
import stage_next_timing as previous
import stage_timing as first
import timing_path_more as earlier
from verify_run import state_for

DOC="records/TA04.md"
CONTROLS=[FULL,P,M,AP,"A192","uniform","ag"]
CODE=[*first.PATHS,*earlier.CODE,"configure.py","designs.py","stage_b01.py","stage_next_timing.py",
      "stage_overlap_timing.py","test_stage_overlap.py","test_timing_policy.py","records/TA00.md",
      "records/R94.md","timing_path_overlap.py"]
EXT=dict.fromkeys(ARMS,"overlap_path")
EXT[PARENT]=earlier.PROGS[PARENT]


def sources(arms,quality):
    q={a:(quality if a in ARMS else earlier.direct(a)) for a in arms}
    return q,list(dict.fromkeys(q.values()))


def options(quality):
    # This exact writer allows the pinned A-only -> explicit split exporter
    # transition. The inherited online paths and their assets remain identical.
    from control import E, sha
    assert sha(E/"configure.py")=="66807997975f681b6c6d3bfbcee79916d7ab1a9b44c85c8c724a9a8e6a48a85d"
    root,cfg,s=state_for(quality)
    z=get(root/"review.json")["details"]
    assert cfg["config"]["stage"]=="overlap" and s["status"]=="verified"
    assert z["images"]==12_221 and z["parent_matches"]==z["primary_forwards"]==4*12_221
    assert z["online_matches"]==0 and z["repeated"]==4*72
    assert cfg["config"]["arms"]==ARMS
    _,prec,prev=state_for("TA03")
    assert prev["status"]=="verified"
    p=prec["config"]
    assert p["health_policy"]==previous.POLICY and not p.get("rejected_devices")
    assert len(set(p["device_priority"]))==8
    return dict(device_priority=p["device_priority"],health_policy=previous.POLICY,
                extra=CODE,extensions=EXT,assets=[str((root/"review.json").relative_to(R))])


def scale(quality="R94"):
    q,tags=sources([FULL,PARENT,*ARMS],quality)
    first.ready(q)
    arms=[FULL,*ARMS[:1],"resize532",ARMS[1],"resize616",ARMS[2],PARENT,ARMS[3]]
    timer("TA04",[*tags,"TA03"],arms,DOC,targets=ARMS,quality=q,**options(quality))


def missing(tag="TA04"):
    root,f,st=state_for(tag)
    assert st["status"]=="verified" and f["config"]["pool"]=="scale" and f["config"]["targets"]==ARMS
    refs=scales(tag)
    assert set(refs)==set(ARMS)
    latest={p["chosen"] for p in refs.values()}
    assert latest<={FULL,"resize532","resize616"}
    for tag0,res in (("V00","resize616"),("V02","resize532")):
        if res in latest and (FROZEN/(tag0+".json")).exists():
            _,job,state=state_for(tag0)
            assert state["status"]=="verified" and job["config"]["arms"]==[res]
            assert job["config"]["samples"]==["A","calibration"] and not job["config"]["audit"]
            latest.remove(res)
    need=latest-{FULL}
    if not need:
        print("All selected resolutions have direct quality evidence.")
        return
    assert need=={"resize532"}
    src=root/"summary.json"
    for name,prior,role in (("V02s",None,"smoke"),("V02v","V02s","regression"),("V02","V02v",None)):
        setup(name,[tag]+([prior] if prior else []),["resize532"],decision=DOC,round_id="TA04",
              stage="resize",extra=["timing_schedule.py","study.py","stage_overlap_timing.py"],
              assets=[str(src.relative_to(R))],k=0,samples=[role] if role else None,audit=role is not None,
              workers=6 if name=="V02s" else 8,scale_parent=tag,scale_targets=sorted(refs),
              scale_selection=refs,repeat_parent=prior,direct_sizes={"resize532":532})
    paired("SV02",["R01","V02"],DOC,[("resize532",b) for b in (FULL,P,M,"ag","A192")])


def structure(refs):
    assert set(refs)==set(ARMS) and all(v["chosen"] in (FULL,"resize532","resize616") for v in refs.values())
    neighbors=sorted({v["chosen"] for v in refs.values()}-{FULL})
    arms=[ARMS[0],FULL,ARMS[1],P,ARMS[2],M,ARMS[3],AP,PARENT,"A192","uniform","ag",*neighbors]
    assert set(arms)==set([*ARMS,*CONTROLS,PARENT,*neighbors]) and len(arms)==len(set(arms))
    pairs=[(a,b) for a in arms for b in [FULL,P,M] if a!=b]
    pairs+=[(a,b) for a in ARMS for b in [PARENT,*CONTROLS,*neighbors]]
    pairs+=[(a,ARMS[0]) for a in ARMS[1:]]
    pairs+=[(ARMS[3],ARMS[1]),(ARMS[3],ARMS[2]),(ARMS[1],ARMS[2])]
    return arms,list(dict.fromkeys(pairs))


def timed(tag="TA04"):
    _,f,s=state_for(tag)
    cfg=f["config"]
    assert s["status"]=="verified" and cfg["pool"]=="scale" and cfg["targets"]==ARMS
    assert cfg["health_policy"]==previous.POLICY
    quality=cfg["quality"][ARMS[0]]
    arms,pairs=structure(scales(tag))
    q,tags=sources(arms,quality)
    first.ready(q)
    timer("TA05",[*tags,tag],arms,DOC,pool="latency_A",quality=q,
          scales={a:tag for a in ARMS},**options(quality))
    paired("STA05",tags,DOC,pairs,arms=arms,timing=("TA05",arms),amount=3_000_000_000)


if __name__=="__main__":
    {"TA04":scale,"TA05":timed,"V02":missing}[sys.argv[1]](*sys.argv[2:])
