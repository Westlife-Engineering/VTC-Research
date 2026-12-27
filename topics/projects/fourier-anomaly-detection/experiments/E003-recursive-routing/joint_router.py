"""Parameter-free farthest-first merger routing and independent physical-path checks."""
from __future__ import annotations
from collections import Counter
from hashlib import sha256
import numpy as np
import joint
from control import put,sha
from frontend import Fields
from route_arms import row_signature
from runio import rows
from verify_run import readlines

MODES={"j12_"+m:m for m in ("joint","frozen","diverse")}
CHECK="j12_check"
LIMIT=("a_lt_d","a_eq_d","a_gt_d")


def needs(arm):
    assert arm in MODES or arm==CHECK
    return (),("merger",)


def oracle(a,gram,k,mode):
    """Incrementally mask candidates but re-evaluate D from the whole prefix each step."""
    assert mode in MODES.values() and k in (72,192)
    order=[int(a.argmax())]
    taken=np.zeros(576,bool)
    taken[order[0]]=True
    distance=np.float32(1)-np.clip(gram,-1.,1.)
    counts=Counter()
    last=None
    while len(order)<k:
        ref=order[:1] if mode=="frozen" else order
        d=distance[ref].min(0)
        score=d if mode=="diverse" else np.minimum(a,d)
        score[taken]=-np.inf
        i=int(np.argmax(score))
        assert not taken[i] and (last is None or score[i]<=last)
        key="a_eq_d" if a[i]==d[i] else "a_lt_d" if a[i]<d[i] else "a_gt_d"
        counts[key]+=1
        taken[i]=True
        order.append(i)
        last=float(score[i])
    info=dict(first_score=float(a[order[0]]),last_score=last,nonincreasing=True,
              **{k:counts[k] for k in LIMIT})
    return np.array(order,dtype=np.int64),info


def evaluate(field,arm,k,inspect):
    mode=MODES.get(arm)
    a=field.a.cpu().numpy()
    gram=field.gram
    if arm==CHECK:
        assert inspect
        checks={m:oracle(a,gram,k,m) for m in MODES.values()}
        order,info=checks["joint"]
        info["checks"]={m:dict(ordered=row_signature(idx),**trace) for m,(idx,trace) in checks.items()}
    else:
        assert mode is not None
        order,info=joint.select(a,gram,k,mode,inspect=inspect)
    if inspect:
        assert order[0]==int(a.argmax()) and info["nonincreasing"]
        assert sum(info[l] for l in LIMIT)==k-1 and info["first_score"]==float(a[order[0]])
        info.update(maps_sha=row_signature(a),gram_sha=row_signature(gram))
    info.update(action=arm,steps=2 if mode=="frozen" else k,branch="single",x=None)
    return order,info


def pick(field,arm,k):
    return evaluate(field,arm,k,True)


class Execution:
    def __init__(self,bank,arm):
        self.bank,self.arm=bank,arm
        size=bank.raw["merger"].nbytes
        self.metadata=dict(tensor_bytes=size,statistic_bytes=0,resident_bytes=size,
                           references=bank.n,source=bank.source_sha,pinned=bank.raw["merger"].is_pinned())
        assert self.metadata["pinned"] and size==bank.n*576*3584*2 and arm in MODES
        joint.native()

    def pick(self,p,k):
        field=Fields(p,self.bank)
        order,info=evaluate(field,self.arm,k,False)
        assert field.transferred==self.metadata["tensor_bytes"] and field.loaded=={"merger"}
        info["bank_bytes"]=field.transferred
        return order,info


def bind(shared,arm):
    return Execution(shared,arm)


def check_one(group,parent,k):
    from arm_checks import eq_or_fail,same,EVIDENCE
    ag,mer=parent["ag"],parent["merger-only"]
    if CHECK in group:
        same(group[CHECK],group["j12_joint"],EVIDENCE)
        same(group["ag"],ag,EVIDENCE)
        for arm,mode in MODES.items():
            x=group[arm]
            expected=group[CHECK]["checks"][mode]
            assert expected["ordered"]==row_signature(np.asarray(x["order"],dtype=np.int64))
            same_fields=(*LIMIT,"last_score","nonincreasing","first_score")
            assert all(x[key]==expected[key] for key in same_fields)
    for arm,mode in MODES.items():
        x=group[arm]
        eq_or_fail(x,ag);eq_or_fail(x,mer)
        assert x["order"][0]==ag["order"][0]
        assert x["action"]==arm and x["branch"]=="single" and x["x"] is None
        assert x["steps"]==(2 if mode=="frozen" else k)
        assert x["maps_sha"]==mer["maps_sha"] and x["gram_sha"]==group["j12_joint"]["gram_sha"]
        assert sum(x[k] for k in LIMIT)==k-1 and x["nonincreasing"]
        assert 0<=x["last_score"]<=2 and 0<=x["first_score"]<=2
        for other in MODES:
            eq_or_fail(x,group[other])
    assert group["j12_joint"]["order"][:2]==group["j12_frozen"]["order"][:2]


def audit(root,f):
    from arm_checks import baseline
    cfg=f["config"];k=cfg["k"]
    arms=cfg["arms"]
    data={r["id"]:r for r in rows(cfg["samples"])}
    parent=baseline(data)
    assert arms==(["ag",CHECK] if cfg["audit"] else [])+list(MODES)
    count=0;seen=set();checks=Counter()
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        records=iter(readlines(path))
        for first in records:
            sid=first["id"]
            group={a:(first if not i else next(records)) for i,a in enumerate(arms)}
            assert sid in parent and sid not in seen and all(r["id"]==sid and r["arm"]==a for a,r in group.items())
            seen.add(sid)
            check_one(group,parent[sid],k)
            count+=len(arms)
            for other in ("j12_frozen","j12_diverse"):
                checks[other]+=int(group[other]["selected"]!=group["j12_joint"]["selected"])
    assert seen==set(data) and count==len(data)*len(arms)
    path=root/"arm_checks.json"
    put(path,dict(rows=count,oracle=cfg["audit"],changed=dict(checks)))
    return dict(arm_checks=sha(path),arm_rows=count)
