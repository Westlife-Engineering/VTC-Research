"""D134. Validate product FP capacity against independent score and alert receipts."""
from __future__ import annotations

import csv
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np

import action_matrix as am
from carrier_source import tables_to_csv
from control import get, put, lock, digest
from designs import write
import paired
import study as st
import tail_capacity as tc
from verify_run import readlines


R, X, AG, F = "r69_mad", "pool69", "ag_random_16", "Full"
SOURCE = {"R69":R, "R03":AG, "R01":F}
SCORES = {"S01":(F,F), "S03":(AG,AG), "S66":(R,am.CUT)}


def config(name="D134"):
    return dict(name=name,kind="analysis",program="capacity_study.py",decision="records/D134.md",
                parents=[*SOURCE,*SCORES,"D113a","D120","G66"],pred=list(SOURCE),samples=["A","calibration"],
                code=["tail_capacity.py","test_tail_capacity.py","TAIL_CAPACITY.md","test_capacity_study.py",
                      "paired.py","action_matrix.py","carrier_source.py","oracle_core.py","simple_medoid.py",
                      "reference_tables.py","tables.py","test_oracle_core.py"],
                arms=list(tc.ARMS),modes=list(tc.MODES),reserve_bytes=100_000_000,
                outputs=["summary.json",*(k+".csv" for k in tc.TABLES)])


def inputs(state):
    cfg=state["config"]
    assert cfg==config(state["name"])
    samples,rows=am.manifest()
    assert samples==state["samples"]
    by_id={r["id"]:r for r in rows}
    signatures={}
    fits=get(st.path_for("G66","out/fits.json"))
    for i,t in enumerate(cfg["parents"]):
        st.check_stop()
        root,job,reg,paths=st.info(t)
        assert root.name==state["parents"][i] and reg["receipt"]==state["receipts"][t]
        if t in ("D113a","D120"):
            assert all(job["receipts"][k]==state["receipts"][k] for k in set(cfg["parents"])&set(job["receipts"]))
        if t not in SOURCE:
            continue
        assert job["samples"]==samples and SOURCE[t] in job["config"]["arms"]
        if t=="R69":
            assert job["code"]["simple_medoid.py"]==state["code"]["simple_medoid.py"]
        arm=SOURCE[t]
        found=set()
        for path in paths:
            st.check_stop()
            assert Path(path).name=="predictions.jsonl"
            for r in readlines(path):
                if r["arm"]!=arm:
                    continue
                s=by_id[r["id"]]
                assert r["id"] not in found and r["role"]==s["role"] and r["sha256"]==s["sha256"]
                found.add(r["id"])
                sig=tuple(r[k] for k in am.KEYS)
                assert signatures.setdefault(s["id"],sig)==sig and r["n"]==576 and r["grid"]==[24,24]
                assert r["score"]==r["yes"]-r["no"] and math.isfinite(r["score"])
                assert len(r["selected"])==(0 if arm==F else 192)
                assert r["selected"]==sorted(set(r["selected"]))==sorted(r["order"])
                s[arm]=float(r["score"])
                if arm==R:
                    key="/".join(paired.product(s))
                    v=r["signals"]
                    assert v["cut"]==fits[key]["typical"]["rules"]["uen"]["mad"]["cut"]
                    assert (v["pool"]>=v["cut"])==(r["branch"]=="H")==(r["action"]==am.UB)
                    assert math.isfinite(v["pool"])
                    s[X]=float(v["pool"])
                elif arm==AG:
                    n=12 if paired.product(s)==("MVTec","toothbrush") else 16
                    assert r["risk_n"]==r["search_n"]==n and r["branch"]=="single" and r["action"]=="ag"
        assert found==set(by_id)
    assert len(rows)==12221 and tc.ARMS==(R,X,AG,F)
    return rows

def merged_front(products,arm,cap):
    """Independent integer DP. Sweep every distinct A score, never split a tie."""
    width=1+sum(int(s["tiny"]) for group in products.values() for s in group)
    best=np.full((cap+1,width),-10**7,dtype=np.int32)
    best[0,0]=0
    for items in products.values():
        bins=defaultdict(lambda:[0,0,0])
        for s in items:
            fp_tp_tiny=bins[s[arm]]
            fp_tp_tiny[bool(s["label"])]+=1
            fp_tp_tiny[2]+=int(s["tiny"])
        nxt=best.copy()  # no alerts
        f=h=t=0
        for score in sorted(bins,reverse=True):
            u,v,w=bins[score]
            f,h,t=f+u,h+v,t+w
            if f>cap:
                break
            np.maximum(nxt[f:,t:], best[:cap+1-f,:width-t]+h, out=nxt[f:,t:])
        best=nxt
    # Keep all triples with the largest TP at each (FP,tiny), then exclude
    # a weakly higher TP at lower FP or strictly greater tiny support.
    prefix=np.maximum.accumulate(np.maximum.accumulate(best[:,::-1],axis=1)[:,::-1],axis=0)
    valid=best>=0
    valid[1:] &= best[1:]>prefix[:-1]
    valid[:,:-1] &= best[:,:-1]>prefix[:,1:]
    return {(int(f),int(best[f,t]),int(t)) for f,t in zip(*np.nonzero(valid),strict=True)}


def counts(rows,arm,cut):
    a=[s for s in rows if s[arm]>cut]
    return len(a)-sum(s["label"] for s in a),sum(s["label"] for s in a),sum(s["tiny"] for s in a)


def verify_counts(rows,tables):
    a,c=defaultdict(list),defaultdict(list)
    for s in rows:
        (a if s["role"]=="A" else c)[paired.product(s)].append(s)
    assert a.keys()==c.keys()
    own={}
    by_key={}
    for r in tables["products"]:
        key=r["dataset"],r["product"]
        arm,mode=r["arm"],r["mode"]
        cut=float.fromhex(r["cut_hex"])
        assert not math.isnan(cut)
        assert counts(a[key],arm,cut)==(r["fp"],r["tp"],r["tiny_tp"])
        assert counts(c[key],arm,cut)==(r["cal_over"],0,0)
        assert sum(s[arm]==cut for s in c[key])==r["cal_equal"]
        assert (key,arm,mode) not in by_key
        by_key[key,arm,mode]=r
        if mode=="own":
            assert cut==sorted((x[arm] for x in c[key]),reverse=True)[len(c[key])//20]
            own[key,arm]=cut
    assert len(by_key)==len(a)*len(tc.ARMS)*len(tc.MODES)
    for key in a:
        q=by_key[key,R,"own"]["fp"]
        for arm in tc.ARMS:
            for mode in tc.MODES:
                entry=by_key[key,arm,mode]
                assert entry["q"]==q and entry["slack"]==q-entry["fp"]
            ns=sorted((x[arm] for x in a[key] if x["label"]==0),reverse=True)
            threshold=ns[q] if q<len(ns) else -math.inf
            fixed=by_key[key,arm,"fixed"]
            assert fixed["q"]==q and fixed["fp"]<=q
            assert threshold==float.fromhex(fixed["cut_hex"])
    certified=0
    for d in {key[0] for key in a}:
        cohort={key:v for key,v in a.items() if key[0]==d}
        cap=sum(by_key[key,R,"own"]["fp"] for key in cohort)
        target=sum(by_key[key,R,"own"]["tp"] for key in cohort)
        for arm in tc.ARMS:
            for mode in tc.MODES:
                line,=[r for r in tables["summary"] if r["arm"]==arm and r["mode"]==mode and r["dataset"]==d]
                for k in tc.TOTALS:
                    assert line[k]==sum(by_key[key,arm,mode][k] for key in cohort)
                assert line["goal_tp"]==target
                assert line["goal_tiny"]==sum(by_key[key,R,"own"]["tiny_tp"] for key in cohort)
                assert line["meets"]==(line["fp"]<=cap and line["tp"]>=target and line["tiny_tp"]>=line["goal_tiny"])
            exact=merged_front(cohort,arm,cap)
            observed=[(v["fp"],v["tp"],v["tiny_tp"]) for v in tables["frontier"]
                      if v["dataset"]==d and v["arm"]==arm]
            assert exact==set(observed) and len(exact)==len(observed)
            ok=[v for v in exact if v[1]>=target]
            pick=(max(ok,key=lambda v:(v[2],v[1],-v[0])) if ok else
                  max(exact,key=lambda v:(v[1],v[2],-v[0])))
            assert pick==tuple(sum(by_key[key,arm,"pooled"][k] for key in cohort) for k in ("fp","tp","tiny_tp"))
            certified+=len(exact)
    assert certified==len(tables["frontier"])
    return by_key,own,certified

def verify_history(rows,tables,by_key,own):
    matched=0
    for tag,(arm,alias) in SCORES.items():
        pending={key for key,a in own if a==arm}
        for p in get(st.path_for(tag,"out/details.json"))["products"]:
            key=paired.product(p)
            pending.remove(key)
            r=by_key[key,arm,"own"]
            q,=[v for v in p["quality"] if v["arm"]==alias]
            assert own[key,arm]==p["thresholds"][alias]["point"]
            for metric,(den,num) in tc.METRICS.items():
                assert q["numerator"][metric]==r[num] and q["denominator"][metric]==r[den]
            matched+=1
        assert not pending
    with np.load(st.path_for("D113a","out/alarms.npz"),allow_pickle=False) as source:
        assert np.array_equal(source["ids"],np.array([s["id"] for s in rows]))
        methods=list(source["methods"])
        assert len(set(methods))==len(methods)
        for arm,alias in ((R,am.CUT),(X,X),(F,F)):
            ref=source["alarms"][:,methods.index(alias)]
            expected=np.array([0 if s["role"]!="A" else
                               1 if s[arm]>own[paired.product(s),arm] else -1 for s in rows])
            assert np.array_equal(expected,ref)
    # The D120 ledger takes R69 minus ag16. D134 uses the opposite direction.
    pairs={(r["dataset"],r["metric"]):r for r in tables["pairs"]
           if r["reference"]=="own" and r["arm"]==AG and r["mode"]=="own"}
    with st.path_for("D120","out/pairs.csv").open() as f:
        for v in csv.DictReader(f):
            if v["dataset"] not in am.DS or v["reference"]!=AG or v["candidate"]!=R:
                continue
            r=pairs.pop((v["dataset"],v["metric"]))
            assert (int(v["rescued"]),int(v["lost"]),int(v["n"]))==(r["lost"],r["rescued"],r["n"])
            assert r["both_correct"]==int(v["both_correct"]) and r["both_wrong"]==int(v["both_wrong"])
    assert not pairs and matched==81
    return dict(own_thresholds=matched,D113a_calls=3*2381,D120_transitions=6)


def main(path):
    state=get(path)
    rows=inputs(state)
    tables=tc.analyze(rows,stop=st.check_stop)
    assert set(tables)==set(tc.TABLES)
    st.check_stop()
    by_key,own,n=verify_counts(rows,tables)
    checks=verify_history(rows,tables,by_key,own)
    st.check_stop()
    target=path.parent/"out"
    target.mkdir()
    for key,values in tables.items():
        assert values
        tables_to_csv(target/(key+".csv"),values)
    put(target/"summary.json",dict(rows=len(rows),cross=dict(checks,independent_front=n),
                 id_hash=digest([s["id"] for s in rows]),samples=state["samples"],receipts=state["receipts"],
                 tables={k:len(v) for k,v in tables.items()}),new=True)


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        write("D134",config())
    elif sys.argv[1]=="export":
        from reference_tables import Export
        with lock("timing",shared=True):
            tag=sys.argv[2]
            ex=Export(tag)
            ex.source(tag,"summary.json")
            for t in tc.TABLES:
                ex.add(t,ex.source(tag,t+".csv"))
            ex.end()
    else:
        main(Path(sys.argv[1]))
