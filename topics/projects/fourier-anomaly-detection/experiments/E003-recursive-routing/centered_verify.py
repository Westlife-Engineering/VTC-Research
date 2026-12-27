"""R36 cross-worker controls for per-query and product-wide centering."""
from collections import Counter,defaultdict
import math

import numpy as np

from arm_checks import same,eq_or_fail,EVIDENCE
from centered_router import CHECK,ARMS,PARENT,LOW,support_centers
from control import put,sha
from frontend import Product
from runio import rows,product,sha_tensor
from study import info,select_paths
from verify_run import readlines


EXTRA=("source","center_sha","center_norm","center_rows","fallback")
PATH=("x","steps","gate_arm","branch","action","signals","maps_sha","merger_sha","gram_sha")


def centers(key):
    p=Product(key,("merger",),pin=False)
    raw=p.raw["merger"]
    a,b=support_centers(raw)
    assert tuple(raw.shape)==(p.n*576,3584) and len(a)==len(b)==3584
    assert np.array_equal(np.roll(a.numpy(),1792),b.numpy())
    length=math.sqrt(math.fsum(float(z)**2 for z in a.numpy()))
    return dict(n=p.n,raw=sha_tensor(raw),norm=length,r36_product=sha_tensor(a),r36_offset=sha_tensor(b))


def valid_digest(token):
    return isinstance(token,str) and len(token)==64 and bytes.fromhex(token).hex()==token


def check(group,ref,desc):
    low=ref["branch"]=="L"
    assert ref["branch"] in ("L","H") and ref["action"]==(LOW if low else "j12_joint")
    assert set(ARMS)<=group.keys()<=set([CHECK,*ARMS])
    for a,r in group.items():
        same(r,ref,PATH)
        for other in (*group.values(),ref):
            eq_or_fail(r,other)
        if not low or a==CHECK:
            same(r,ref,EVIDENCE)
            assert not any(k in r for k in EXTRA)
        if not low:
            assert "residual_sha" not in r
            continue
        assert valid_digest(r["residual_sha"])
        for other in group.values():
            if other["residual_sha"]==r["residual_sha"]:
                same(r,other,EVIDENCE)
        if a==CHECK:
            continue
        assert r["source"]==a and type(r["fallback"]) is int and 0<=r["fallback"]<=576
        assert valid_digest(r["center_sha"]) and 0<=r["center_norm"]<=1.00001
        if a=="r36_image":
            assert r["center_rows"]==576
        else:
            assert r["center_rows"]==desc["n"]*576 and r["center_sha"]==desc[a]
            assert abs(r["center_norm"]-desc["norm"])<=1.e-12
        for other in group.values():
            if other.get("center_sha")==r["center_sha"]:
                same(r,other,("residual_sha","fallback","center_norm"))
    return low


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==([CHECK,*ARMS] if cfg["audit"] else ARMS)
    assert cfg["audit"]==bool(not cfg.get("cache_run")) and "R19" in cfg["requires"]
    data={s["id"]:s for s in rows(cfg["samples"])}
    r19,_,_,files=info("R19")
    assert r19.name in f["parent_run_ids"]
    parent={}
    for file in files:
        for row in readlines(file):
            if row["id"] in data and row["arm"]==PARENT:
                assert row["id"] not in parent
                parent[row["id"]]=row
    assert set(parent)==set(data)
    earlier={}
    if cfg["repeat_parent"]:
        for file in select_paths([cfg["repeat_parent"]]):
            for row in readlines(file):
                key=row["id"],row["arm"]
                if key[1] in cfg["arms"]:
                    assert key not in earlier and key[0] in data
                    earlier[key]=row
    repeated=len(earlier)
    descriptors={}
    counts=defaultdict(Counter)
    for file in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream=iter(readlines(file))
        for first in stream:
            group={}
            sid=first["id"]
            rec=data[sid]
            key=product(rec)
            for i,a in enumerate(cfg["arms"]):
                r=first if i==0 else next(stream)
                assert r["id"]==sid and r["arm"]==a and r["sha256"]==rec["sha256"]
                if (sid,a) in earlier:
                    last=earlier.pop((sid,a))
                    assert all(r[k]==last[k] for k in r.keys()|last.keys() if k!="readout_arm")
                group[a]=r
            ref=parent.pop(sid)
            if ref["branch"]=="L" and key not in descriptors:
                descriptors[key]=centers(key)
            low=check(group,ref,descriptors.get(key))
            c=counts[rec["dataset"],rec["role"]]
            c.update(images=1,low=int(low),high=int(not low))
            if low:
                x,y,z=(group[a] for a in ARMS)
                c.update(cells=576,image_fallback=x["fallback"],product_fallback=y["fallback"],
                         rotated_fallback=z["fallback"],image_parent_same=int(x["selected"]==ref["selected"]),
                         product_parent_same=int(y["selected"]==ref["selected"]),
                         image_product_same=int(x["selected"]==y["selected"]),
                         product_offset_same=int(y["selected"]==z["selected"]))
    assert not parent and not earlier
    out=root/"arm_checks.json"
    put(out,dict(repeated=repeated,centers=descriptors,
                 summary=[dict(dataset=d,role=r,**v) for (d,r),v in sorted(counts.items())]))
    return dict(arm_rows=len(data)*len(cfg["arms"]),repeated=repeated,arm_checks=sha(out),
                parent_controls=len(data),high_identical=sum(x["high"] for x in counts.values()),
                products_checked=len(descriptors))
