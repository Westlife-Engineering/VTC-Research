"""R46. Compare real prompt evidence to R19 and R27. Keep residual rank ties visible."""
from collections import Counter,defaultdict
from arm_checks import VISUAL,EVIDENCE,eq_or_fail,same
from residual_track import PARENT,ARMS,ALL,CHECK,LOW,settings
from control import put,sha
from online_equivalence import witnesses
from runio import rows
from study import select_paths
from verify_run import readlines

GATE=("gate_arm","branch","steps","x","maps_sha","merger_sha","gram_sha","signals","action")
INTEGER={"r46_plain_only","r46_raw_only"}


def check(group,base,zero):
    assert set(ARMS)<=group.keys()<=set(ALL)
    low=base["branch"]=="L"
    assert base["branch"] in ("H","L") and base["action"]==(LOW if low else "j12_joint")
    same(base,zero,(*VISUAL,*GATE))
    zero_low="r46_no_both"
    true_sha=group["r46_raw_only"]["residual_sha"]
    if low:
        assert len(true_sha)==64 and bytes.fromhex(true_sha).hex()==true_sha
    else:
        assert true_sha is None
    for a,row in group.items():
        same(row,base,GATE)
        assert row["arm"]==a and row["parent_arm"]==PARENT and not row["dual"] and not row["local_used"]
        assert row["steps"]==row["k"]==192 and row["x"] is None and row["tracks"]=={row["action"]:192}
        expect=settings(a,base["branch"])
        assert all(row[k]==v for k,v in expect.items())
        assert row["residual_sha"]==(true_sha if expect["residual_used"] else None)
        if a in INTEGER and low:
            assert type(row["step_ties"])==int and 0<=row["step_ties"]<=192
        else:
            assert "step_ties" not in row
        if a==CHECK or not low:
            same(row,base,EVIDENCE)
        for other in [base,zero,*group.values()]:
            eq_or_fail(row,other)
    if not low:
        same(base,zero,EVIDENCE)
        return dict(images=1,low=0,high=1),None
    rank,raw,plain=(group["r46_"+p+"_only"] for p in ("rank","raw","plain"))
    result=dict(images=1,low=1,high=0,rank_raw_set=int(rank["selected"]==raw["selected"]),
                no_both_zero_set=int(group[zero_low]["selected"]==zero["selected"]),
                raw_ties=raw["step_ties"],plain_ties=plain["step_ties"])
    first=next((i+1 for i,(x,y) in enumerate(zip(rank["order"],raw["order"],strict=True)) if x!=y),0)
    result.update(rank_raw_order=int(first==0),raw_plain_set=int(raw["selected"]==plain["selected"]),
                  rank_raw_only_order=int(first>0 and rank["selected"]==raw["selected"]))
    return result,first


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==(ALL if cfg["audit"] else ARMS) and cfg["extension"]=="residual_track"
    assert cfg["audit"]==bool(not cfg.get("cache_run")) and cfg["k"]==192
    data={r["id"]:r for r in rows(cfg["samples"])}
    control=witnesses(f,data,{"R19":[PARENT],"R27":["r27_zero"]})
    previous={}
    if cfg["repeat_parent"]:
        for p in select_paths([cfg["repeat_parent"]]):
            for r in readlines(p):
                if r["arm"] in cfg["arms"]:
                    key=r["id"],r["arm"]
                    assert key not in previous
                    previous[key]=r
    repeated=len(previous)
    assert repeated=={6:0,72:48,12221:504}[len(data)]
    counts=defaultdict(Counter)
    steps=defaultdict(Counter)
    for p in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream=iter(readlines(p))
        for first in stream:
            group={}
            sid=first["id"]
            rec=data[sid]
            for i,arm in enumerate(cfg["arms"]):
                r=first if not i else next(stream)
                assert r["id"]==sid and r["arm"]==arm and r["sha256"]==rec["sha256"]
                if cfg["audit"]:
                    assert r["readout_arm"]==arm
                if (sid,arm) in previous:
                    last=previous.pop((sid,arm))
                    assert all(r[k]==last[k] for k in r.keys()|last.keys() if k!="readout_arm")
                group[arm]=r
            src=control.pop(sid)
            metrics,step=check(group,src[PARENT],src["r27_zero"])
            key=rec["dataset"],rec["role"]
            counts[key].update(metrics)
            if step is not None:
                steps[key][step]+=1
    assert not control and not previous
    low=sum(v["low"] for v in counts.values())
    assert low==sum(sum(c.values()) for c in steps.values())
    if not cfg["audit"]:
        assert low==9299
    file=root/"arm_checks.json"
    put(file,dict(images=len(data),repeated=repeated,
                  summary=[dict(dataset=d,role=g,**c) for (d,g),c in sorted(counts.items())],
                  first=[dict(dataset=d,role=g,step=t,images=m) for (d,g),v in sorted(steps.items())
                         for t,m in sorted(v.items())]))
    return dict(arm_rows=len(data)*len(cfg["arms"]),repeated=repeated,arm_checks=sha(file),high_identical=len(data)-low,
                pure_distance_checks=low*2,low=low)
