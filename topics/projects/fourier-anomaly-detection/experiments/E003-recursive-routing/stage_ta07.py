"""Bind the independent TA06 choices to all quality paths, including R123."""
from control import R,get,sha
from stage_budget_timing import (DOC, ARMS, POLICY, CLOCK_CODE, scales, structure, paths,
                                 prerequisites, ready, timed_sources, setup, state_for, write)
import budget_timing_score as score


def budget_scales(tag,q,selection):
    assert set(selection)==set(ARMS)<=set(q)
    assert all(v["chosen"] in q for v in selection.values())
    return {a:dict(source=tag,**v) for a,v in selection.items()}


def timed(tag="TA06",small="V02"):
    root,f,s=state_for(tag)
    p=f["config"]
    assert s["status"]=="verified" and sha(root/"review.json")==s["receipt"]
    assert p["health_policy"]==POLICY and not p.get("rejected_devices") and len(set(p["device_priority"]))==8
    assert p["pool"]=="scale" and p["targets"]==ARMS
    selection=scales(tag)
    arms,pairs=structure(selection)
    quality=p["quality"][ARMS[0]]
    q,ext=paths(arms,quality,small)
    ready(q)
    assert set(arms)==set(q) and p["quality"].items()<=q.items()
    assert all(q[a]==quality for a in ARMS)
    # The historical writer checks stages inference/resize/overlap only.
    # Check the R123 RGB stage separately, then verify scales against the union.
    code,assets=prerequisites(quality)
    prior=list(dict.fromkeys([*q.values(),tag]))
    old={a:v for a,v in q.items() if a not in ARMS}
    code,assets,empty=timed_sources(prior,old,ext,code+CLOCK_CODE+["stage_ta07.py"],assets,None)
    assert not empty
    refs=budget_scales(tag,q,selection)
    assets=sorted(set(assets)|{str((root/"summary.json").relative_to(R))})
    setup("TA07",prior,arms,decision=DOC,samples=["latency_warm","latency_A"],stage="latency",workers=1,
          assets=assets,extra=code,pool="latency_A",warmup=10,passes=2,extensions=ext,quality=q,
          targets=[],k=192,health_policy=POLICY,device_priority=p["device_priority"],
          cpu_parents=["D01","D22","G66","S109","D109j"],frozen_scales=refs)
    write("STA07_design",score.design(arms,pairs))
    write("STA07",score.config("STA07","TA07",q,arms,pairs))


if __name__=="__main__":
    timed()
