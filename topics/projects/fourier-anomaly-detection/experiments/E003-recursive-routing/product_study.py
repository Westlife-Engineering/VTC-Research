"""D135. Product switches at the actual independently calibrated thresholds."""
from __future__ import annotations

from collections import Counter,defaultdict
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np

import action_matrix as am
from carrier_source import tables_to_csv
from control import digest,get,lock,put
from designs import write
import paired
import product_ceiling as pc
import study as st


ARMS={"r":am.CUT,"x":"pool69","p":am.P}
METRICS=("tiny_tp","tp","fp")
TABLES=(*pc.TABLES,"products","moves")


def config(name="D135"):
    return dict(name=name,kind="analysis",decision="records/D135.md",program="product_study.py",
                parents=["D134","D113a"],pred=[],samples=["A","calibration","latency_A"],
                code=["paired.py","action_matrix.py","carrier_source.py","product_ceiling.py",
                      "PRODUCT_CEILING.md","test_product_study.py","test_product_ceiling.py","reference_tables.py","tables.py"],
                rules=list(pc.RULES),objectives=list(pc.OBJECTIVES),reserve_bytes=100_000_000,
                outputs=["summary.json",*(t+".csv" for t in TABLES)])


def read_csv(tag,key):
    with st.path_for(tag,"out/"+key+".csv").open() as stream:
        return list(csv.DictReader(stream))


def counts(s):
    return dict(normal=sum(1-r["label"] for r in s),positive=sum(r["label"] for r in s),
                tiny=sum(r["tiny"] for r in s),timed=sum(r["timed"] for r in s))


def inputs(state):
    samples,rows=am.manifest()
    samples["latency_A"]=st.sha(st.manifest("latency_A"))
    assert state["samples"]==samples
    for i,t in enumerate(state["config"]["parents"]):
        root,f,reg,_=st.info(t)
        assert reg["receipt"]==state["receipts"][t] and root.name==state["parents"][i]
        assert all(samples[k]==v for k,v in f["samples"].items())
        if t=="D134":
            assert f["receipts"]["D113a"]==state["receipts"]["D113a"]
    with np.load(st.path_for("D113a","out/alarms.npz"),allow_pickle=False) as z:
        assert list(z["ids"])==[s["id"] for s in rows]
        fields=list(z["methods"])
        assert len(fields)==len(set(fields))
        y=z["alarms"][:,[fields.index(k) for k in ARMS.values()]]
    a=defaultdict(list)
    timed=list(paired.records([st.manifest("latency_A")]))
    index={t["id"]:t for t in timed}
    assert len(timed)==len(index)==200
    for s,bits in zip(rows,y,strict=True):
        if s["role"]!="A":
            assert s["role"]=="calibration" and not np.any(bits)
            continue
        key=paired.product(s)
        assert set(bits)<= {-1,1}
        t=index.pop(s["id"],None)
        if t is not None:
            assert t["sha256"]==s["sha256"] and paired.product(t)==key
        a[key].append(dict(label=int(s["label"]),tiny=bool(s["tiny"]),timed=t is not None,
                           **{k:bool(bit==1) for k,bit in zip(ARMS,bits,strict=True)}))
    assert not index and len(a)==27
    old={(*paired.product(r),r["arm"]):r for r in read_csv("D113a","products") if r["arm"] in ARMS.values()}
    own={(*paired.product(r),r["arm"]):r for r in read_csv("D134","products")
         if r["mode"]=="own" and r["arm"] in ("r69_mad","pool69")}
    result=[]
    for key,v in sorted(a.items()):
        q=dict(dataset=key[0],product=key[1],**counts(v))
        for k,arm in ARMS.items():
            active=counts([r for r in v if r[k]])
            hits=dict(tiny_tp=active["tiny"],tp=active["positive"],fp=active["normal"])
            proofs=[old.pop((*key,arm))]
            if k!="p":
                proofs.append(own.pop((*key,"r69_mad" if k=="r" else "pool69")))
            for w in proofs:
                expected={**q,**hits}
                assert all(float(w[col])==expected[col] for col in ("normal","positive","tiny",*METRICS))
            q.update({k+"_"+m:hits[m] for m in METRICS})
        result.append(q)
    assert not old and not own
    for d,size in zip(am.DS,(12,15),strict=True):
        part=[r for r in result if r["dataset"]==d]
        assert len(part)==size and sum(r["timed"] for r in part)==100
        assert tuple(sum(r[k] for r in part) for k in ("normal","positive","tiny"))==am.COUNTS[d]
    return result,a


def verify_subsets(rows,results):
    """Rebuild every total from the chosen method, checking integer differences directly."""
    tab=lambda t,d:[r for r in results[t] if r["dataset"]==d]
    checked=0
    for d in sorted({r["dataset"] for r in rows}):
        part=sorted([r for r in rows if r["dataset"]==d],key=lambda r:r["product"])
        names=[r["product"] for r in part]
        n=len(part)
        den=[sum(r[k] for r in part) for k in ("tiny","positive","normal")]
        count=sum(r["timed"] for r in part)
        p,r=[[sum(x[a+"_"+m] for x in part) for m in METRICS] for a in ("p","r")]
        eligible={rule:[] for rule in pc.RULES}
        for k in range(n+1):
            for subset in itertools.combinations(range(n),k):
                tag=["x" if j in subset else "r" for j in range(n)]
                h,t,f=[sum(v[prefix+"_"+m] for prefix,v in zip(tag,part)) for m in METRICS]
                a=sum(part[j]["normal"]+part[j]["positive"] for j in subset)
                b=sum(part[j]["timed"] for j in subset)
                z=(a,b,h,t,-f,-sum(1<<j for j in subset))
                if all(100*(base[0]-h)<=2*den[0] and 100*(base[1]-t)<=2*den[1]
                       and 100*(f-base[2])<=den[2] for base in (r,p)):
                    eligible["guard"].append(z)
                if h>=r[0] and t>=r[1] and f<=r[2]:
                    eligible["exact"].append(z)
                if all(part[j]["r_tiny_tp"]<=part[j]["x_tiny_tp"] and part[j]["r_tp"]<=part[j]["x_tp"]
                       and part[j]["r_fp"]>=part[j]["x_fp"] for j in subset):
                    eligible["local"].append(z)
                checked+=1
        for rec in tab("summary",d):
            good=eligible[rec["rule"]]
            assert rec["total"]==2**n and rec["feasible"]==len(good)
            assert rec["quarter"]==sum(4*s[1]>=count for s in good)
            assert rec["half"]==sum(2*s[1]>count for s in good)
            got=Counter((-s[-1]).bit_count() for s in good)
            assert all(v["feasible"]==got[v["k"]] for v in tab("by_k",d) if v["rule"]==rec["rule"])
        for rec in tab("witness",d):
            good=eligible[rec["rule"]]
            if rec["objective"]=="max_A_quarter":
                good=[v for v in good if 4*v[1]>=count]
            if not good:
                assert rec["mask"] is None
                continue
            winner=max(good,key=lambda v:(v[1],v[0],*v[2:])) if rec["objective"]=="max_timed" else max(good)
            assert winner==(rec["saved_A"],rec["saved_timed"],rec["tiny_tp"],rec["tp"],-rec["fp"],-rec["mask"])
            assert json.loads(rec["names"])==[k for j,k in enumerate(names) if rec["mask"]&(1<<j)]
    return checked

def moves(data,witness):
    out=[]
    for v in witness:
        if v["mask"] is None:
            continue
        chosen=set(json.loads(v["names"]))
        ds=v["dataset"]
        group=[dict(s,use=k in chosen) for (d,k),samples in data.items() if d==ds for s in samples]
        assert sum(r["use"] for r in group)==v["saved_A"]
        assert sum(r["use"] and r["timed"] for r in group)==v["saved_timed"]
        for ref in ("r","p"):
            for metric in METRICS:
                matches=Counter()
                for s in group:
                    if not (s["tiny"] if metric=="tiny_tp" else s["label"] if metric=="tp" else not s["label"]):
                        continue
                    bit=s["x" if s["use"] else "r"]
                    matches[bit==s["label"],s[ref]==s["label"]]+=1
                good=matches[True,False]+matches[True,True]
                total=sum(matches.values())
                assert (total-good if metric=="fp" else good)==v[metric]
                out.append(dict(dataset=ds,rule=v["rule"],objective=v["objective"],mask=v["mask"],
                        reference=ref,metric=metric,n=total,rescued=matches[True,False],lost=matches[False,True],
                        both_correct=matches[True,True],both_wrong=matches[False,False]))
    return out


def main(path):
    state=get(path)
    assert state["config"]==config(state["name"])
    rows,data=inputs(state)
    tables=pc.analyze(rows,stop=st.check_stop)
    assert set(tables)==set(pc.TABLES)
    st.check_stop()
    verified=verify_subsets(rows,tables)
    assert verified==36864 and len(tables["witness"])==18
    tables.update(products=rows,moves=moves(data,tables["witness"]))
    out=path.parent/"out"
    out.mkdir()
    for k in TABLES:
        assert tables[k]
        tables_to_csv(out/(k+".csv"),tables[k])
    put(out/"summary.json",dict(subsets=verified,products=len(rows),samples=state["samples"],
        receipts=state["receipts"],records=digest(rows),tables={k:len(tables[k]) for k in TABLES}),new=True)


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        write("D135",config())
    elif sys.argv[1]=="export":
        from reference_tables import Export
        with lock("timing",shared=True):
            tag=sys.argv[2]
            ex=Export(tag)
            ex.source(tag,"summary.json")
            for t in TABLES:
                ex.add(t,ex.source(tag,t+".csv"))
            ex.end()
    else:
        main(Path(sys.argv[1]))
