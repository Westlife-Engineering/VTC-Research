"""R55. Separate cell counts, support overlap, identities and cached-input checks."""
from collections import Counter,defaultdict
from arm_checks import same,eq_or_fail,VISUAL,EVIDENCE
from control import put,sha
from online_equivalence import witnesses
from runio import rows
from study import select_paths
from verify_run import readlines
from within_residual import N,K,CHECK,ARMS,ALL,SPECS,PARENT,LOW

GATE=("gate_arm","branch","steps","x","maps_sha","merger_sha","gram_sha","signals","action")
EXTRA=("source","shift","residual_sha","boundary_ties","fallback","neighbors","unique",
       "base_neighbors_sha","neighbors_sha","overlap")
OWN=("self_count","mutual","manhattan")
ONE="r27_full1"


def check(group,base,one):
    assert set(group) in (set(ALL),set(ARMS))
    same(base,one,(*VISUAL,*GATE))
    low=base["branch"]=="L"
    assert base["branch"] in ("H","L") and base["action"]==(LOW if low else "j12_joint")
    if not low:same(base,one,EVIDENCE)
    result={}
    for a,r in group.items():
        same(r,base,GATE)
        assert r["arm"]==a and r["steps"]==r["k"]==192 and r["x"] is None
        for other in [base,one,*group.values()]:eq_or_fail(r,other)
        if a in CHECK:same(r,base if a==CHECK[0] else one,EVIDENCE)
        if not low:
            assert not any(k in r for k in (*EXTRA,*OWN))
            same(r,base,EVIDENCE)
            result[a]=dict(images=1,high=1,low=0)
            continue
        src,width,shift=SPECS[a]
        assert all(k in r for k in EXTRA)
        assert (src,width,shift)==(r["source"],r["neighbors"],r["shift"])
        assert type(r["fallback"]) is int and 0<=r["fallback"]<=N
        for key in ("neighbors_sha","base_neighbors_sha","residual_sha"):
            x=r[key]
            assert isinstance(x,str) and len(x)==64 and bytes.fromhex(x).hex()==x
        for other in group.values():
            if other["residual_sha"]==r["residual_sha"]:same(r,other,EVIDENCE)
        m=width*N
        assert width<=r["unique"]<=m and 0<=r["overlap"]<=m
        if not shift:
            assert r["base_neighbors_sha"]==r["neighbors_sha"] and r["overlap"]==m
        details=dict(images=1,low=1,high=0,cells=N,reference_uses=m,
                     fallback=r["fallback"],unique=r["unique"],overlap=r["overlap"],
                     same_set=int(r["selected"]==base["selected"]),
                     same_order=int(r["order"]==base["order"]),score_delta=r["score"]-base["score"])
        if src=="normal":
            assert not any(k in r for k in OWN) and r["boundary_ties"] is None
            if width==10:assert r["base_neighbors_sha"]==one["full_nn"]
            if a==CHECK[1]:same(r,one,("fallback","residual_sha"))
        else:
            assert all(k in r for k in OWN)
            assert 0<=r["boundary_ties"]<=N and 0<=r["self_count"]<=(N if shift else 0)
            assert r["unique"]<=N and 0<=r["mutual"]<=N and r["mutual"]%2==0
            assert m-r["self_count"]<=r["manhattan"]<=m*46
            details.update({k:r[k] for k in (*OWN,"boundary_ties")})
        result[a]=details
    if low:
        x,y,g,z,v=(group[k] for k in ARMS)
        same(x,z,("base_neighbors_sha","unique","boundary_ties"))
        assert x["mutual"]==y["mutual"] and x["unique"]>=y["unique"]
        if CHECK[0] in group:
            same(group[CHECK[0]],v,("base_neighbors_sha","unique"))
    return result


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==(ALL if cfg["audit"] else ARMS) and cfg["extension"]=="within_residual"
    assert cfg["audit"]==bool(not cfg.get("cache_run")) and cfg["k"]==192
    data={r["id"]:r for r in rows(cfg["samples"])}
    control=witnesses(f,data,{"R19":[PARENT],"R27":[ONE]})
    previous={}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for r in readlines(path):
                if r["arm"] in cfg["arms"]:
                    key=r["id"],r["arm"]
                    assert key not in previous and r["id"] in data
                    previous[key]=r
    repeated=len(previous)
    assert repeated=={6:0,72:6,12221:72}[len(data)]*len(cfg["arms"])
    counts=defaultdict(Counter)
    grid=None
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
                if (sid,arm) in previous:
                    last=previous.pop((sid,arm))
                    assert all(r[k]==last[k] for k in r.keys()|last.keys() if k!="readout_arm")
                group[arm]=r
            src=control.pop(sid)
            per_arm=check(group,src[PARENT],src[ONE])
            if src[PARENT]["branch"]=="L":
                digest=group["r55_grid10"]["neighbors_sha"]
                if grid is None:grid=digest
                assert grid==digest
            for a,v in per_arm.items():
                counts[rec["dataset"],rec["role"],a].update(v)
    assert not control and not previous
    low=sum(c["low"] for (d,g,a),c in counts.items() if a==ARMS[0])
    assert sum(c["images"] for c in counts.values())==len(cfg["arms"])*len(data)
    assert sum(c["low"] for c in counts.values())==low*len(cfg["arms"])
    if not cfg["audit"]:assert low==9299
    file=root/"arm_checks.json"
    put(file,dict(images=len(data),repeated=repeated,grid=grid,
                  summary=[dict(dataset=d,role=g,arm=a,**c) for (d,g,a),c in sorted(counts.items())]))
    return dict(arm_rows=len(data)*len(cfg["arms"]),repeated=repeated,arm_checks=sha(file),
                high_identical=len(data)-low,low=low,parent_controls=2*len(data))
