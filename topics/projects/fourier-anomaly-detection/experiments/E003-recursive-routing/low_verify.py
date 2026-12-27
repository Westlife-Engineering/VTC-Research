"""R27. Check unchanged gate, complete high path, new low residual provenance and repeats."""
from collections import Counter,defaultdict
import numpy as np
from arm_checks import same,eq_or_fail,EVIDENCE
from route_arms import row_signature
from low_prototype import CHECK,ARMS,PARENT,LOW
from runio import rows,product
from control import put,get,sha
from study import info,path_for,select_paths
from verify_run import readlines

PROOF=("centers","short_ids","full_nn","short_nn","proto_nn","distinct_proto","repeated_at_shift")


def check(group,ref,desc):
    low=ref["branch"]=="L"
    assert ref["branch"] in ("L","H")
    first=next(iter(group.values()))
    digest=row_signature(np.asarray(ref["order"],dtype=np.int64))
    common=("x","steps","gate_arm","branch","action","signals","maps_sha","merger_sha","gram_sha")
    for a,r in group.items():
        same(r,ref,common)
        assert r["original_sha"]==digest
        for other in (*group.values(),ref):eq_or_fail(r,other)
        if not low or a==CHECK:
            same(r,ref,EVIDENCE)
        if not low:
            assert not any(k in r for k in (*PROOF,"residual_sha","source","fallback"))
            continue
        assert r["action"]==LOW
        same(r,first,PROOF)
        assert r["centers"]==desc["means_sha"] and r["short_ids"]==desc["binding"]["indices"]
        assert 1<=r["distinct_proto"]<=576 and 0<=r["repeated_at_shift"]<=576
        assert r["repeated_at_shift"]%2==0
        for key in ("full_nn","short_nn","proto_nn"):
            assert len(r[key])==64 and int(r[key],16)>=0
        if a=="r27_zero":
            assert r["residual_sha"] is None and r["source"]=="off"
            continue
        assert len(r["residual_sha"])==64 and int(r["residual_sha"],16)>=0
        if a==CHECK:continue
        assert r["source"]==a
        if a=="r27_small10":assert r["fallback"] is None
        else:assert 0<=r["fallback"]<=576
        for z in group.values():
            if z["residual_sha"]==r["residual_sha"]:same(z,r,EVIDENCE)
    return low


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==([CHECK,*ARMS] if cfg["audit"] else ARMS)
    assert cfg["audit"]==bool(not cfg.get("cache_run")) and "R19" in cfg["requires"]
    raw=path_for("D27a","out/summary.json")
    assert str(raw) in f["assets"] and f["assets"][str(raw)]==sha(raw)
    products=get(raw)["products"]
    for name,d in products.items():
        p=raw.parent/(name+".safetensors")
        assert f["assets"][str(p)]==sha(p)==d["sha256"]
    data={s["id"]:s for s in rows(cfg["samples"])}
    root19,_,_,files=info("R19")
    assert root19.name in f["parent_run_ids"]
    parent={}
    for path in files:
        for r in readlines(path):
            sid=r["id"]
            if sid in data and r["arm"]==PARENT:
                assert sid not in parent
                parent[sid]=r
    assert set(parent)==set(data)
    earlier={}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for v in readlines(path):
                if v["arm"] in cfg["arms"]:earlier[v["id"],v["arm"]]=v
    repeated=len(earlier);counts=defaultdict(Counter)
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream=iter(readlines(path))
        for first in stream:
            group={}
            sid=first["id"];rec=data[sid]
            for i,a in enumerate(cfg["arms"]):
                r=first if i==0 else next(stream)
                assert r["id"]==sid and r["arm"]==a
                if (sid,a) in earlier:
                    v=earlier.pop((sid,a))
                    assert all(r[k]==v[k] for k in r.keys()|v.keys() if k!="readout_arm")
                group[a]=r
            ref=parent.pop(sid)
            low=check(group,ref,products[product(rec)])
            q=counts[rec["dataset"],rec["role"]]
            q.update(images=1,low=int(low),high=int(not low))
            if low:
                x=group["r27_mean"];rot=group["r27_shift"]
                q.update(cells=576,distinct=x["distinct_proto"],repeat=x["repeated_at_shift"],
                         mean_fallback=x["fallback"],shift_fallback=rot["fallback"],
                         small_fallback=group["r27_small1"]["fallback"],full_fallback=group["r27_full1"]["fallback"],
                         shift_same_order=int(x["order"]==rot["order"]),shift_same_set=int(x["selected"]==rot["selected"]))
    assert not parent and not earlier
    output=root/"arm_checks.json"
    put(output,dict(repeated=repeated,summary=[dict(dataset=d,role=r,**v) for (d,r),v in sorted(counts.items())]))
    return dict(arm_rows=len(data)*len(cfg["arms"]),repeated=repeated,arm_checks=sha(output),
                parent_controls=len(data),high_identical=sum(x["high"] for x in counts.values()))
