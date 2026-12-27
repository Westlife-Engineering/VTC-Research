"""R57. Check each branch and compute first-deviation and displacement counts."""
from collections import Counter,defaultdict
from itertools import combinations
from arm_checks import same,eq_or_fail,VISUAL,EVIDENCE
from control import put,sha
from online_equivalence import witnesses
from runio import rows
from study import select_paths
from verify_run import readlines
from frozen_route import CHECK,ALL,ARMS,PARENT,OFF,LOW,SPECS

GATE=("gate_arm","branch","steps","x","maps_sha","merger_sha","gram_sha","signals","action")
LABELS=[PARENT,OFF,*ARMS]


def contrast(a,b):
    first=next((i+1 for i,(x,y) in enumerate(zip(a["order"],b["order"],strict=True)) if x!=y),0)
    lost=len(set(a["selected"])-set(b["selected"]))
    assert 0<=lost<192 and (lost==0)==(a["selected"]==b["selected"])
    assert not lost or first>=2
    if not first:same(a,b,EVIDENCE)
    return dict(first=first,displaced=lost,set_changed=int(lost>0),order_changed=int(first>0),
                score_changed=int(a["score"]!=b["score"]),delta=b["score"]-a["score"])


def check(group,base,off):
    assert set(group) in (set(ARMS),set(ALL))
    same(base,off,(*VISUAL,*GATE))
    low=base["branch"]=="L"
    assert base["branch"] in ("H","L") and base["action"]==(LOW if low else "j12_joint")
    if low:
        x=off["residual_sha"]
        assert isinstance(x,str) and len(x)==64 and bytes.fromhex(x).hex()==x
    else:same(base,off,EVIDENCE)
    for a,r in group.items():
        same(r,base,GATE)
        assert r["arm"]==a and r["parent_arm"]==PARENT and r["steps"]==r["k"]==192
        assert r["x"] is None and r["tracks"]=={r["action"]:192} and not r["dual"] and not r["local_used"]
        assert r["residual_used"]==low and r["residual_sha"]==off["residual_sha"]
        assert r["intervention"]==(SPECS[a] if low else None)
        for other in (base,off,*group.values()):eq_or_fail(r,other)
        if a in CHECK:same(r,base if a==CHECK[0] else off,EVIDENCE)
        if not low:same(r,base,EVIDENCE)
    if not low:return {}
    records=[base,off,*(group[a] for a in ARMS)]
    assert len({r["order"][0] for r in records})==1
    for cohort in (records[::2],records[1::2]):
        assert len({tuple(r["order"][:2]) for r in cohort})==1
    return {(LABELS[i],LABELS[j]):contrast(records[i],records[j])
            for i,j in combinations(range(8),2) if (i//2==j//2 or i%2==j%2)}


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==(ALL if cfg["audit"] else ARMS) and cfg["extension"]=="frozen_route"
    assert cfg["audit"]==bool(not cfg.get("cache_run")) and cfg["k"]==192
    data={r["id"]:r for r in rows(cfg["samples"])}
    control=witnesses(f,data,{"R19":[PARENT],"R46":[OFF]})
    prior={}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for r in readlines(path):
                if r["arm"] in cfg["arms"]:
                    key=r["id"],r["arm"]
                    assert key not in prior and key[0] in data
                    prior[key]=r
    repeated=len(prior)
    assert repeated=={6:0,72:6,12221:72}[len(data)]*len(cfg["arms"])
    counts=defaultdict(Counter)
    steps=defaultdict(Counter)
    total=Counter()
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream=iter(readlines(path))
        for first in stream:
            group={}
            sid=first["id"]
            rec=data[sid]
            for i,arm in enumerate(cfg["arms"]):
                r=first if not i else next(stream)
                assert r["id"]==sid and r["arm"]==arm and r["sha256"]==rec["sha256"]
                if cfg["audit"]:assert r["readout_arm"]==arm
                if (sid,arm) in prior:
                    x=prior.pop((sid,arm))
                    assert all(r[k]==x[k] for k in r.keys()|x.keys() if k!="readout_arm")
                group[arm]=r
            src=control.pop(sid)
            pairs=check(group,src[PARENT],src[OFF])
            low=bool(pairs)
            total.update(low=int(low),high=int(not low),images=1)
            assert len(pairs)==16*int(low)
            for (a,b),v in pairs.items():
                key=(rec["dataset"],rec["role"],a,b)
                steps[key][v.pop("first")]+=1
                counts[key].update(images=1,**v)
    assert not control and not prior and total["images"]==len(data)
    assert sum(c["images"] for c in counts.values())==16*total["low"]
    if not cfg["audit"]:assert total["low"]==9299
    out=root/"arm_checks.json"
    put(out,dict(**total,repeated=repeated,
         summary=[dict(dataset=d,role=g,reference=a,candidate=b,**c,first=dict(sorted(steps[d,g,a,b].items())))
                  for (d,g,a,b),c in sorted(counts.items())]))
    return dict(arm_rows=len(data)*len(cfg["arms"]),arm_checks=sha(out),low=total["low"],
                repeated=repeated,high_identical=total["high"],parent_controls=len(data)*2)
