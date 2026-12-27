"""TA00, TA01. All complete pairs, immutable health events and a separate sensitivity check."""
import sys
from control import E,R,get,sha
from configure import setup, timer
from stage_paced import BASIS, ALL, EXTRA, preflight, design
from stage_timing import ready, sources, PROGS
from timing_devices import qualify
from timing_schedule import SIZES,edge
from time_followup import measured
from verify_run import state_for
from designs import FULL,P,M,paired

DOC="records/TA00.md"
POLICY="paired-events-v1"
CODE=[*EXTRA,"stage_accept.py","test_timing_policy.py"]
ASSETS=[BASIS,"logs/paths-clock-01.log","logs/timing-policy-01.log"]


def options():
    priorities=qualify(R/BASIS)
    assert priorities["run"]==state_for("R04")[0].name and len(priorities["priority"])==8
    return dict(device_priority=priorities["priority"],health_policy=POLICY,extra=CODE,
                assets=[*ASSETS,*preflight()],extensions=PROGS)


def scale():
    refs, tags=sources([FULL,*ALL])
    ready(refs)
    arms=[FULL,"resize532","resize616",*ALL]
    assert len(set(arms))==len(arms)==15
    timer("TA00",tags,arms,DOC,targets=ALL,quality=refs,**options())


def selected(tag):
    root,cfg,obj,_=measured(tag)
    assert cfg["pool"]=="scale" and cfg["health_policy"]==POLICY and "idle_before_ns" not in cfg
    assert cfg["targets"]==ALL and obj["health"]["requests"]==1710
    assert not obj["cadence"] and set(obj["scale"])==set(ALL)
    assert {r["chosen"] for r in obj["scale"].values()}<=set(SIZES)
    return root, obj["scale"]


def missing(tag):
    root, refs=selected(tag)
    _,known,state=state_for("V00")
    assert state["status"]=="verified" and known["config"]["arms"]==["resize616"]
    remain={r["chosen"] for r in refs.values()}-{FULL,"resize616"}
    if not remain:
        print("No new resize prediction needed.")
        return
    assert remain=={"resize532"}
    src=root/"summary.json"
    for name,prior,role in (("V02s",None,"smoke"),("V02v","V02s","regression"),("V02","V02v",None)):
        setup(name,[tag]+([prior] if prior else []),["resize532"],decision=DOC,round_id="TA00",stage="resize",
              extra=["timing_schedule.py","study.py","stage_accept.py"],assets=[str(src.relative_to(R))],
              k=0,samples=[role] if role else None,audit=role is not None,workers=6 if name=="V02s" else 8,
              scale_parent=tag,scale_targets=sorted(refs),scale_selection=refs,repeat_parent=prior,
              direct_sizes={"resize532":edge("resize532")})
    paired("SV02",["R01","V02"],DOC,[("resize532",b) for b in (FULL,P,M,"ag","A192")])


def timed(tag):
    _,refs=selected(tag)
    arms,pairs,facts=design(refs)
    quality,tags=sources(arms)
    ready(quality)
    timer("TA01",tags+[tag],arms,DOC,pool="latency_A",quality=quality,scales={a:tag for a in refs},**options())
    paired("STA01",tags,DOC,pairs,facts,arms=arms,timing=("TA01",arms),amount=3_000_000_000)


if __name__=="__main__":
    {"TA00":scale,"V02":missing,"TA01":timed}[sys.argv[1]](*sys.argv[2:])
