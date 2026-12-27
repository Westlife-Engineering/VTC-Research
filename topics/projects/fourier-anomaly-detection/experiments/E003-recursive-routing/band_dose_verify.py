"""R43. Parent, exact swap extent by half, coordinates and prior readout audit."""
from collections import Counter,defaultdict
import hashlib
import numpy as np
from safetensors import safe_open
from arm_checks import same,eq_or_fail,EVIDENCE
from band_dose import PARENT,ARMS,ALL,CHECK,TOP,BOTTOM,BOTH,TRACE,select
from control import get,put,sha
from frontend import cache_path
from paired import label
from runio import rows
from study import info,select_paths
from verify_run import readlines
from worker import get_cache


KEYS=("branch","gate_arm","signals","maps_sha","merger_sha","gram_sha","tracks",
      "residual_used","local_used","dual","action","steps","x")


def verify(group,base,a):
    branch=base["branch"]
    assert set(ARMS)<=group.keys()<=set(ALL)
    assert a.shape==(576,) and hashlib.sha256(a.tobytes()).hexdigest()==base["merger_sha"]
    original=base["order"]
    bands=np.argsort(np.argsort(a,kind="stable"))//24
    counts=np.bincount(bands[original],minlength=24)
    capacity=np.minimum(counts,24-counts).reshape(2,-1).sum(axis=1)
    delta=int(capacity.min())
    plan=group[BOTH]["pair_sha"]
    old=group[BOTH]["parent_order_sha"]
    assert old==hashlib.sha256(np.array(original,dtype="<i8").tobytes()).hexdigest()
    expected=delta if branch=="L" else 0
    sides={}
    for arm,row in group.items():
        assert row["arm"]==arm and row["parent_arm"]==PARENT
        same(row,base,KEYS)
        for other in [base,*group.values()]:
            eq_or_fail(row,other)
        new=row["order"]
        assert row["capacity_bottom"]==capacity[0] and row["capacity_top"]==capacity[1]
        assert row["m"]==delta and row["pair_sha"]==plan and row["parent_order_sha"]==old
        assert np.array_equal(bands[new],bands[original])
        assert row["swap_bottom"]==expected*int(arm in (BOTTOM,BOTH))
        assert row["swap_top"]==expected*int(arm in (TOP,BOTH))
        pairs={u:v for u,v in zip(original,new,strict=True) if u!=v}
        assert row["swaps"]==len(pairs)==len(set(original)-set(new))==row["swap_bottom"]+row["swap_top"]
        assert sum(bands[u]>=12 for u in pairs)==row["swap_top"]
        assert set(pairs.values()).isdisjoint(original)
        assert abs(np.mean(a[new],dtype=float)-row["mean_a_after"])<1.e-14
        assert abs(row["mean_a_after"]-row["mean_a_before"]-row["delta_a_bottom"]-row["delta_a_top"])<1.e-12
        if not pairs:
            same(row,base,EVIDENCE)
        sides[arm]=pairs
    assert sides[BOTH]==sides[BOTTOM]|sides[TOP]
    assert set(sides[TOP]).isdisjoint(sides[BOTTOM])
    assert len(set(group[BOTTOM]["selected"])-set(group[TOP]["selected"]))==2*expected
    # One full deterministic replay fixes both disjoint mappings; the single sides must be restrictions.
    both,trace=select(original,a,base["visual_hash"],branch,BOTH)
    assert both.tolist()==group[BOTH]["order"] and all(group[BOTH][k]==trace[k] for k in TRACE)
    for name,other in ((BOTTOM,TOP),(TOP,BOTTOM)):
        key="delta_a_"+name.split("_")[-1]
        assert group[name][key]==group[BOTH][key] and group[other][key]==0
    return expected


def audit(root,f):
    cfg=f["config"]
    assert cfg["extension"]=="band_dose" and cfg["k"]==192
    assert cfg["arms"]==(ALL if cfg["audit"] else ARMS)
    data={r["id"]:r for r in rows(cfg["samples"])}
    src,_,_,files=info("R19")
    r01=info("R01")[0]
    assert {src.name,r01.name}<=set(f["parent_run_ids"])
    assert cfg["cache_run"]==(None if cfg["audit"] else r01.name)
    parents={}
    for p in files:
        for r in readlines(p):
            if r["arm"]==PARENT and r["id"] in data:
                assert r["id"] not in parents
                parents[r["id"]]=r
    assert set(parents)==set(data)
    cache=get_cache(r01.name)
    previous={}
    if cfg["repeat_parent"]:
        for p in select_paths([cfg["repeat_parent"]]):
            for r in readlines(p):
                if r["arm"] in cfg["arms"]:
                    key=r["id"],r["arm"]
                    assert key not in previous
                    previous[key]=r
    repeated=len(previous)
    assert repeated=={6:0,72:24,12221:216}[len(data)]
    counters=defaultdict(Counter)
    for p in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream=iter(readlines(p))
        for first in stream:
            group={}
            sid=first["id"]
            rec=data[sid]
            for i,name in enumerate(cfg["arms"]):
                r=first if not i else next(stream)
                assert r["id"]==sid and r["arm"]==name
                if cfg["audit"]:
                    assert r["readout_arm"]==name
                if (sid,name) in previous:
                    old=previous.pop((sid,name))
                    assert all(r[k]==old[k] for k in r.keys()|old.keys() if k!="readout_arm")
                group[name]=r
            base=parents.pop(sid)
            path=cache_path(sid)
            assert sha(path)==cache[sid]["file"]
            with safe_open(path,framework="pt",device="cpu") as h:
                assert h.metadata()["id"]==sid
                a=h.get_tensor("a").numpy()
            m=verify(group,base,a)
            peak=int(a.argmax())
            q=group[BOTH]
            c=counters[rec["dataset"],rec["product"],rec["role"],label(rec),base["branch"]]
            c.update(images=1,capacity_bottom=q["capacity_bottom"],capacity_top=q["capacity_top"],
                     theoretical=q["m"],m=m,affected=int(m>0),peak_before=int(peak in base["order"]),
                     peak_after=int(peak in q["order"]),mean_before=q["mean_a_before"],
                     delta_bottom=q["delta_a_bottom"],delta_top=q["delta_a_top"],
                     abs_bottom=abs(q["delta_a_bottom"]),abs_top=abs(q["delta_a_top"]))
    assert not parents and not previous
    file=root/"arm_checks.json"
    put(file,dict(summary=[dict(dataset=d,product=p,role=r,size=s,branch=b,**v)
                              for (d,p,r,s,b),v in sorted(counters.items())],
                  repeated=repeated,images=len(data)))
    return dict(arm_rows=len(data)*len(cfg["arms"]),repeated=repeated,arm_checks=sha(file),
                affected=sum(v["affected"] for v in counters.values()),swaps_per_side=sum(v["m"] for v in counters.values()))
