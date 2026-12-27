"""TA06/TA07. Freeze a common roster, including both extreme and matched control lengths."""
from __future__ import annotations
import sys

from budget_rgb_verify import STAGE as DEVICE_STAGE, validate
from configure import setup, timed_sources
from control import E,R,get,sha
from designs import FULL,P,M,AP,write,paired
from launch import FROZEN
from stage_b01 import scales
from stage_next_timing import POLICY
import stage_overlap_timing as prev
from stage_timing import ready
from timing_budget_evidence import SMALL,COMPETITOR
from timing_path_budget import ARMS,FULL as ANCHOR
from timing_path_more import direct,PROGS
from verify_run import state_for


DOC="records/TA06.md"
PARENT="r69_mad"
BASE=[FULL,P,M,AP,"A192","ag","uniform",SMALL,COMPETITOR]
SIZE=["resize532","resize616"]
CLOCK_CODE=["cadence.py","online.py","timing_schedule.py","timing_verify.py","health.py","study.py","test_timing.py",
            "test_health.py","HEALTH.md","timing_abort.py","test_timing_abort.py","timing_devices.py",
            "test_timing_devices.py","stage_budget_timing.py","test_stage_budget_timing.py","records/R123.md",
            "records/R109-screen.md","budget_qualification.py","confirmation_stats.py",
            "budget_timing_score.py","test_budget_timing_score.py","BUDGET_TIMING_SCORE.md",
            "results/S109_screen/points.csv","results/S109_screen/source.json",*prev.CODE]


def structure(refs):
    assert set(refs)==set(ARMS)
    neighbors=sorted({v["chosen"] for v in refs.values()}-{FULL})
    assert set(neighbors)<=set(SIZE)
    a,b,c,d,e=ARMS
    arms=[a,FULL,b,P,c,M,d,AP,e,ANCHOR,SMALL,PARENT,"ag",COMPETITOR,"A192","uniform",*neighbors]
    assert len(arms)==len(set(arms)) and set(arms)==set([*BASE,ANCHOR,PARENT,*ARMS,*neighbors])
    # Every new length and both corresponding 192 paths have the identical control roster.
    pairs=[(x,y) for x in arms for y in (FULL,P,M) if x!=y]
    pairs+=[(x,y) for x in [*ARMS,ANCHOR,PARENT] for y in arms if x!=y]
    pairs+=[(SMALL,"ag"),(SMALL,"A192"),(COMPETITOR,SMALL)]
    return arms,list(dict.fromkeys(pairs))


def paths(arms,quality="R123",small="V02"):
    extra={a:(quality,"budget_online") for a in ARMS}
    extra.update({SMALL:("R03","reduced"),COMPETITOR:("R40","fork_router"),
                  ANCHOR:("R94","overlap_path"),PARENT:("R69","simple_medoid")})
    q,ext={},{}
    for a in arms:
        if a in extra:
            q[a],ext[a]=extra[a]
        else:
            q[a]=small if a=="resize532" else direct(a)
    return q,ext


def prerequisites(quality):
    from budget_qualification import check_screen
    check_screen()
    root,f,s=state_for(quality)
    assert s["status"]=="verified" and sha(root/"review.json")==s["receipt"]
    cfg=f["config"]
    assert cfg["stage"]==DEVICE_STAGE and cfg["level"]=="complete"
    validate(cfg,f)
    data=get(root/"review.json")["details"]
    assert data["images"]==12_221 and data["repeated"]==5*72
    assert data["active_checked"]==data["primary_forwards"]==data["parent_matches"]==5*12_221
    assert data["budgets"]=={"72":24442,"84":12221,"180":12221,"192":12221}
    code=[]
    for k,h in f["code"].items():
        if k in ("launch.py","control.py","partial_hold.py","study.py","verify_run.py"):
            continue
        assert sha(E/k)==h,k
        code.append(k)
    locked=[str((root/"review.json").relative_to(R))]
    for name,h in f["assets"].items():
        if str(name).startswith(str(R/"logs")+"/"):
            continue
        assert sha(name)==h
        locked.append(str(name)[len(str(R))+1:])
    return code,locked


def clock(name,arms,q,ext,predecessor,*,scale):
    ready(q)
    assert all(q[a]==q[ARMS[0]] for a in ARMS)
    code,assets=prerequisites(q[ARMS[0]])
    # Delegate all historical quality/source locks unchanged. R123 is a different
    # stage and its witnessed prefixes are checked explicitly above.
    old={a:v for a,v in q.items() if a not in ARMS}
    links=None if scale else {a:predecessor for a in ARMS}
    prior=list(dict.fromkeys([*q.values(),predecessor]))
    code,assets,refs=timed_sources(prior,old,ext,code+CLOCK_CODE,assets,links)
    _,f,s=state_for(predecessor)
    p=f["config"]
    assert s["status"]=="verified" and p["health_policy"]==POLICY and not p.get("rejected_devices")
    assert len(set(p["device_priority"]))==8
    if scale:
        assert p["pool"]=="latency_A" and set(q)==set(arms)-set(SIZE) and not refs
    else:
        assert p["pool"]=="scale" and p["targets"]==ARMS and set(arms)==set(q)
        assert p["quality"].items()<=q.items() and set(refs)==set(ARMS)
    pool="scale" if scale else "latency_A"
    setup(name,prior,arms,decision=DOC,samples=["latency_warm",pool],stage="latency",workers=1,
          assets=assets,extra=code,pool=pool,warmup=10,passes=2,extensions=ext,quality=q,
          targets=ARMS if scale else [],k=192,health_policy=POLICY,device_priority=p["device_priority"],
          cpu_parents=["D01","D22","G66","S109","D109j"],**({} if scale else {"frozen_scales":refs}))


def scale(quality="R123"):
    a,b,c,d,e=ARMS
    arms=[a,FULL,c,"resize532",b,ANCHOR,e,"resize616",d,PARENT]
    q,ext=paths([x for x in arms if x not in SIZE],quality)
    clock("TA06",arms,q,ext,"TA05",scale=True)


def missing(tag="TA06"):
    refs=scales(tag)
    assert set(refs)==set(ARMS)
    if not any(v["chosen"]=="resize532" for v in refs.values()) or (FROZEN/"V02.json").exists():
        print("No missing scale to materialize.")
        return
    root,_,_=state_for(tag)
    asset=str((root/"summary.json").relative_to(R))
    for name,prior,role in (("V02s",None,"smoke"),("V02v","V02s","regression"),("V02","V02v",None)):
        setup(name,[tag]+([prior] if prior else []),["resize532"],decision=DOC,round_id="TA06",
              stage="resize",extra=["timing_schedule.py","study.py","stage_budget_timing.py"],
              assets=[asset],k=0,samples=[role] if role else None,audit=role is not None,
              workers=6 if name=="V02s" else 8,scale_parent=tag,scale_targets=sorted(refs),
              scale_selection=refs,repeat_parent=prior,direct_sizes={"resize532":532})
    paired("SV02",["R01","V02"],DOC,[("resize532",b) for b in (FULL,P,M,"ag","A192")])


def timed(tag="TA06",small="V02"):
    import budget_timing_score as score
    _,f,_=state_for(tag)
    arms,pairs=structure(scales(tag))
    q,ext=paths(arms,f["config"]["quality"][ARMS[0]],small)
    settings=score.config("STA07","TA07",q,arms,pairs)
    design=score.design(arms,pairs)
    clock("TA07",arms,q,ext,tag,scale=False)
    write("STA07_design",design)
    write("STA07",settings)


if __name__=="__main__":
    {"TA06":scale,"TA07":timed,"V02":missing}[sys.argv[1]](*sys.argv[2:])
