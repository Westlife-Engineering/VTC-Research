"""R33. One shared seed, then compare competing definitions of missing content."""
from __future__ import annotations
from collections import Counter,defaultdict
import numpy as np
import surplus
from route_arms import row_signature
from control import put,sha
from runio import rows
from verify_run import readlines
from study import select_paths
from arm_checks import eq_or_fail,same,EVIDENCE

CHECK="r33_diverse"
MODES={"r33_"+k:k for k in ("minus","plus","frozen_minus","frozen_plus","least")}
ARMS=list(MODES)
D="j12_diverse"


def needs(arm):
    if arm not in ARMS and arm!=CHECK:raise KeyError(arm)
    return (),("merger",)


def run(a,gram,k,arm,*,check=False):
    mode="diverse" if arm==CHECK else MODES[arm]
    order,stats=surplus.select(a,gram,k,mode,inspect=True)
    if check:
        from test_surplus import verify
        verify(a,gram,k,mode,order,stats)
    return order,stats


def pick(f,arm,k):
    assert k==192
    if arm==CHECK:f._surplus_check=True
    a=f.a.cpu().numpy()
    gram=f.gram
    order,stats=run(a,gram,k,arm,check=getattr(f,"_surplus_check",False))
    if not hasattr(f,"_r33"):
        witness=order if arm==CHECK else surplus.select(a,gram,k,"diverse",inspect=False)[0]
        f._r33=dict(d_order=row_signature(witness),maps_sha=row_signature(a),gram_sha=row_signature(gram))
    assert order[0]==int(a.argmax())
    return order,dict(action=arm,branch="single",steps=stats["steps"],x=None,stats=stats,**f._r33)


class Execution:
    def __init__(self,bank,arm):
        assert arm in MODES
        self.bank,self.arm=bank,arm
        raw=bank.raw["merger"]
        assert raw.is_pinned() and raw.nbytes==bank.n*576*3584*2
        self.metadata=dict(references=bank.n,tensor_bytes=raw.nbytes,resident_bytes=raw.nbytes,
                           statistic_bytes=0,pinned=True,source=bank.source_sha)
        surplus.native()

    def pick(self,p,k):
        from frontend import Fields
        f=Fields(p,self.bank)
        order,stats=surplus.select(f.a.cpu().numpy(),f.gram,k,MODES[self.arm],inspect=False)
        assert f.transferred==self.metadata["tensor_bytes"] and f.loaded=={"merger"}
        return order,dict(steps=stats["steps"],action=self.arm,branch="single",x=None,bank_bytes=f.transferred)


def bind(shared,arm):
    return Execution(shared,arm)


def check_one(group,control):
    assert set(group) in (set(ARMS),set(ARMS+[CHECK]))
    for arm,current in group.items():
        mode="diverse" if arm==CHECK else MODES[arm]
        eq_or_fail(current,control)
        same(current,control,("maps_sha","gram_sha","branch","x"))
        assert current["action"]==current["arm"]==arm
        assert current["d_order"]==row_signature(np.asarray(control["order"],dtype=np.int64))
        assert current["order"][0]==control["order"][0]
        z=current["stats"]
        assert z["first_score"]==control["first_score"] and current["steps"]==z["steps"]
        assert z["steps"]==(2 if mode.startswith("frozen") else 1 if mode=="least" else 192)
        assert z["updated"]==(mode in ("minus","plus","diverse"))
        assert 0<=z["d_lt_a"]<=z["d_le_a"]<=191
        assert 0<=z["remaining_d_gt_a"]<=384
        assert (z["first_d_le_a"] is None)==(z["d_le_a"]==0)
        if mode=="minus":
            assert z["d_le_a"]==z["score_d_le_a"] and z["negative"]==z["d_lt_a"]
            if z["d_le_a"]:
                assert z["first_d_le_a"]==193-z["d_le_a"] and z["remaining_d_gt_a"]==0
        if arm==CHECK:same(current,control,EVIDENCE)
        for other in group.values():eq_or_fail(other,current)
    for sign in ("plus","minus"):
        assert group["r33_"+sign]["order"][:2]==group["r33_frozen_"+sign]["order"][:2]


def audit(root,frozen):
    cfg=frozen["config"]
    assert cfg["arms"]==([CHECK,*ARMS] if cfg["audit"] else ARMS)
    assert cfg["audit"]==(not cfg.get("cache_run")) and "R12" in cfg["requires"]
    samples={r["id"]:r for r in rows(cfg["samples"])}
    control={}
    for path in select_paths(["R12"]):
        for row in readlines(path):
            if row["arm"]==D and row["id"] in samples:
                assert row["id"] not in control
                control[row["id"]]=row
    assert samples.keys()==control.keys()
    earlier={};repeated=0
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for r in readlines(path):
                if r["arm"] in cfg["arms"]:
                    key=r["id"],r["arm"]
                    assert key not in earlier
                    earlier[key]=r
    totals=defaultdict(Counter)
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream=iter(readlines(path))
        for first in stream:
            sid=first["id"];rec=samples[sid];group={}
            for i,arm in enumerate(cfg["arms"]):
                r=first if i==0 else next(stream)
                assert (r["id"],r["arm"],r["role"])==(sid,arm,rec["role"])
                if (sid,arm) in earlier:
                    prior=earlier.pop((sid,arm))
                    assert set(prior)==set(r)
                    same(r,prior,[k for k in r if k!="readout_arm"])
                    repeated+=1
                group[arm]=r
                z=r["stats"]
                totals[rec["dataset"],rec["role"],arm].update(images=1,negative=z["negative"],
                           d_lt_a=z["d_lt_a"],d_le_a=z["d_le_a"],all_covered=int(z["remaining_d_gt_a"]==0),
                           first_nonpositive=int(z["first_d_le_a"] is not None),remaining=z["remaining_d_gt_a"])
            check_one(group,control.pop(sid))
    assert not control and not earlier
    dst=root/"arm_checks.json"
    put(dst,dict(totals=[dict(dataset=d,role=r,arm=a,**v) for (d,r,a),v in sorted(totals.items())]))
    return dict(arm_checks=sha(dst),repeated=repeated,identity_checks=len(samples),arm_rows=len(samples)*len(cfg["arms"]),
                oracle_orders=len(samples)*len(cfg["arms"]) if cfg["audit"] else 0)
