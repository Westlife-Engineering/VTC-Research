"""Verify R67 endpoints, evidence signatures and held-out replay of all overlapped steps."""
from collections import defaultdict,Counter
from itertools import combinations

import numpy as np

from arm_checks import eq_or_fail,same,EVIDENCE
from control import sha,put
from facility_router import MODES,ARMS,ALL,CHECK,FORWARD,FROZEN,REVERSE,METRICS
from online_equivalence import witnesses
from paired import label
from runio import rows
from study import select_paths,info
from verify_run import readlines

BASE="j12_joint"


def verify_trace(order,t,metrics,mode):
    assert t["arm"]==mode and t["n"]==576 and t["k"]==len(order)==192
    seq=t["steps"];direction=mode.startswith("reverse_")
    n=len(seq)
    assert n==len(set(seq))==len(t["scores"])==len(t["costs"])==(384 if direction else 192)
    assert len(set(order))==192 and 0<=min(seq)<=max(seq)<576
    if direction:
        assert order==sorted(set(range(576))-set(seq))
        assert t["phi_initial"]==0 and 0<=t["own_strict_disagreements"]<=t["own_disagreements"]<=n
        assert np.all(np.asarray(t["scores"])<=t["costs"])
    else:
        assert seq==order and t["own_disagreements"] is t["own_strict_disagreements"] is None
        assert all(x>=y for x,y in zip(t["scores"],t["scores"][1:]))
        assert np.all(np.asarray(t["scores"])>=t["costs"])
    assert all(v>=0 for v in t["costs"])
    assert sum(t["costs"])==abs(t["phi_initial"]-t["phi_final"])
    assert set(metrics)==set(METRICS) and all(0<=v<1.e6 for v in metrics.values())
    assert 0<=metrics["end_a"]<=metrics["end_raw"]<=768
    assert metrics["end_a" if mode.endswith("_a") else "end_raw"]==t["phi_final"]
    assert metrics["zeros"]==t["costs"].count(0)
    assert metrics["all_strictly_better"]==(t["own_strict_disagreements"] or 0)
    assert metrics["own_different"]==(t["own_disagreements"] or 0)
    assert t["cap_n"]==384 and t["cap_fraction"]==t["cap_strict"]/384
    assert t["cap_strict"]+t["cap_equal"]<=384
    for k in ("cap_strict","cap_equal"):
        assert metrics[k]==t[k]


def verify(group,base):
    mother=base[BASE]
    assert mother["maps_sha"]==base["merger-only"]["maps_sha"]
    for arm,row in group.items():
        source=FORWARD if arm==CHECK else arm
        assert row["action"]==arm and row["branch"]=="single" and row["x"] is None
        assert row["steps"]==len(row["facility"]["steps"])
        assert row["selected"]==sorted(row["order"])
        same(row,mother,("gram_sha","maps_sha"))
        verify_trace(row["order"],row["facility"],row["metrics"],MODES[source])
        for target in (FORWARD,REVERSE):
            k="overlap_forward" if target==FORWARD else "overlap_reverse"
            assert row["metrics"][k]==len(set(row["selected"])&set(group[target]["selected"]))
    for x,y in combinations([*group.values(),*base.values()],2):
        eq_or_fail(x,y)
    assert group[FORWARD]["order"][0]==group[FROZEN]["order"][0]
    if CHECK in group:
        same(group[CHECK],group[FORWARD],(*EVIDENCE,"facility","metrics"))


def audit(root,f):
    cfg=f["config"]
    assert cfg["k"]==192 and cfg["extension"]=="facility_router" and not cfg["write_cache"]
    assert cfg["arms"]==(ALL if cfg["audit"] else ARMS)
    data={r["id"]:r for r in rows(cfg["samples"])}
    n=len(data)
    assert n=={"smoke":6,"regression":72,"A":12221}[cfg["samples"][0]]
    assert cfg["audit"]==(n!=12221)
    assert cfg["cache_run"]==(None if cfg["audit"] else info("R01")[0].name)
    parents=witnesses(f,data,{"R01":["merger-only","ag","A192"],"R12":[BASE]})
    prior={}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for path in select_paths([cfg["repeat_parent"]]):
            for row in readlines(path):
                k=row["id"],row["arm"]
                if row["arm"] in cfg["arms"]:
                    assert k not in prior and row["id"] in data
                    prior[k]=row
    repeated=len(prior)
    assert repeated==len(cfg["arms"])*{6:0,72:6,12221:72}[n]
    totals=defaultdict(Counter)
    count=0
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream=iter(readlines(path))
        for first in stream:
            sid=first["id"]
            item=data[sid]
            base=parents.pop(sid)
            group={}
            for i,arm in enumerate(cfg["arms"]):
                row=next(stream) if i else first
                assert (row["id"],row["arm"],row["sha256"])==(sid,arm,item["sha256"])
                if cfg["audit"]:assert row["readout_arm"]==arm
                if (sid,arm) in prior:
                    old=prior.pop((sid,arm))
                    same(row,old,(set(old)|set(row))-{"readout_arm"})
                group[arm]=row
            verify(group,base)
            r=item["role"]
            size=label(item) if r=="A" else "calibration"
            for arm,row in group.items():
                if arm==CHECK:continue
                key=(item["dataset"],item["product"],r,size,arm)
                t=totals[key]
                t.update(row["metrics"])
                assert group[FORWARD]["facility"]["phi_initial"]==group[FROZEN]["facility"]["phi_initial"]
                count+=row["steps"]
                t.update(images=1,steps=row["steps"],first_add_j=int(row["steps"]==192 and row["order"][0]==base[BASE]["order"][0]),
                         overlap_j=len(set(row["order"])&set(base[BASE]["order"])),
                         equal_forward=int(row["selected"]==group[FORWARD]["selected"]))
    assert not prior and not parents and count==n*(4*384+3*192)
    names=("dataset","product","role","size","arm")
    path=root/"arm_checks.json"
    put(path,dict(images=n,steps=count,repeated=repeated,
        summary=[dict(zip(names,k,strict=True),**v) for k,v in sorted(totals.items())]))
    return dict(arm_rows=n*len(cfg["arms"]),decision_steps=count,arm_checks=sha(path),
                independent_oracles=n*7 if cfg["audit"] else 0,repeated=repeated)
