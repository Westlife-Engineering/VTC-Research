"""R25. Quantization cells in the query Gram, all updates after the common merger seed."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import mass
from route_arms import row_signature
from control import put,sha
from runio import rows
from verify_run import readlines
from study import select_paths

CHECK="r25_max"
MODES={"r25_"+k:k for k in ("mass","count","frozen")}
ARMS=list(MODES)
D="j12_diverse"


def needs(a):
    assert a==CHECK or a in ARMS
    return (),("merger",)


def compute(a,gram,k,arm,*,trace=False,check=False):
    mode="max" if arm==CHECK else MODES[arm]
    order,stats=mass.select(a,gram,k,mode,inspect=trace)
    if check:
        from test_mass import oracle
        tested,info=oracle(a,gram,k,mode)
        assert np.array_equal(order,tested) and stats==info
    return order,stats


def pick(f,arm,k):
    assert k==192
    if arm==CHECK:
        f._oracle_mass=True
    a=f.a.cpu().numpy()
    g=f.gram
    order,stats=compute(a,g,k,arm,trace=True,check=getattr(f,"_oracle_mass",False))
    if not hasattr(f,"_r25"):
        control=order if arm==CHECK else compute(a,g,k,CHECK)[0]
        f._r25=dict(first_two=control[:2].tolist(),max_order=row_signature(control),
                    maps_sha=row_signature(a),gram_sha=row_signature(g))
    assert f._r25["first_two"]==order[:2].tolist()
    return order,dict(action=arm,branch="single",steps=k,x=None,stats=stats,**f._r25)


class Execution:
    def __init__(self,bank,arm):
        assert arm in MODES
        self.arm=arm
        self.bank=bank
        n=bank.raw["merger"].nbytes
        assert n==bank.n*576*3584*2 and bank.raw["merger"].is_pinned()
        self.metadata=dict(references=bank.n,tensor_bytes=n,resident_bytes=n,statistic_bytes=0,
                           pinned=True,source=bank.source_sha)
        mass.native()

    def pick(self,p,k):
        from frontend import Fields
        f=Fields(p,self.bank)
        order,_=compute(f.a.cpu().numpy(),f.gram,k,self.arm)
        assert f.transferred==self.metadata["tensor_bytes"] and f.loaded=={"merger"}
        return order,dict(action=self.arm,branch="single",steps=k,x=None,bank_bytes=f.transferred)


def bind(shared,arm):
    return Execution(shared,arm)


def check_one(group,control):
    from arm_checks import same,EVIDENCE,eq_or_fail
    for a,x in group.items():
        eq_or_fail(x,control)
        assert x["first_two"]==x["order"][:2]==control["order"][:2]
        assert x["max_order"]==row_signature(np.array(control["order"],dtype=np.int64))
        same(x,control,("maps_sha","gram_sha","steps","branch","x"))
        assert x["action"]==x["arm"]==a
        st=x["stats"]
        assert st["first_score"]==control["first_score"]
        assert 0<=st["nonmax_steps"]<=191 and 0<=st["split_steps"]<=191
        assert st["last_owner"] in x["order"][:-1] and st["last_size"]>0
        if a==CHECK:
            same(x,control,EVIDENCE)
            assert not st["nonmax_steps"]
        for other in group.values():eq_or_fail(other,x)
    assert group["r25_mass"]["order"][:3]==group["r25_frozen"]["order"][:3]


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==([CHECK,*ARMS] if cfg["audit"] else ARMS)
    assert cfg["audit"]==bool(not cfg.get("cache_run")) and "R12" in cfg["requires"]
    samples={r["id"]:r for r in rows(cfg["samples"])}
    pure={}
    for path in select_paths(["R12"]):
        for r in readlines(path):
            if r["arm"]==D and r["id"] in samples:
                assert r["id"] not in pure
                pure[r["id"]]=r
    assert pure.keys()==samples.keys()
    prior=cfg["repeat_parent"]
    earlier={};checked=0
    if prior:
        for path in select_paths([prior]):
            for r in readlines(path):
                if r["arm"] in cfg["arms"]:
                    earlier[r["id"],r["arm"]]=r
    total=defaultdict(Counter)
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream=iter(readlines(path))
        for first in stream:
            sid=first["id"];meta=samples[sid]
            group={}
            for j,arm in enumerate(cfg["arms"]):
                r=next(stream) if j else first
                assert r["arm"]==arm and r["id"]==sid
                if (sid,arm) in earlier:
                    old=earlier.pop((sid,arm))
                    assert all(v==old[k] for k,v in r.items() if k!="readout_arm")
                    checked+=1
                group[arm]=r
                stats=r["stats"]
                total[meta["dataset"],meta["role"],arm].update(
                    images=1,nonmax=stats["nonmax_steps"],split=stats["split_steps"],moves=stats["reassignments"])
            check_one(group,pure.pop(sid))
    assert not pure and not earlier
    dest=root/"arm_checks.json"
    put(dest,dict(totals=[dict(dataset=ds,role=role,arm=arm,**v) for (ds,role,arm),v in sorted(total.items())]))
    return dict(arm_checks=sha(dest),repeated=checked,identity_checks=len(samples),
                oracle_orders=len(samples)*len(cfg["arms"]) if cfg["audit"] else 0)
