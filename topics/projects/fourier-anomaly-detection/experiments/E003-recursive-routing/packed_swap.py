"""R144 selection exchange. Only verified A predictions can populate the index."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

from control import get, put, sha
from runio import rows

DOC = "records/R144.md"
BASE = {"R":"r94_11","A":"ag_random_16"}
COND = ("OO","OP","PO","PP","OC1","OU1","OC2","OU2")
SEEDS = (42,314159)
STAGE = "packed_exchange"
LEVELS = {"smoke":["smoke"],"regression":["regression"],"complete":["A"]}
GRID = frozenset(range(576))


def arm(key,condition):
    assert key in BASE and condition in COND
    return f"w144_{key}_{condition}"


ARMS = [arm(key,c) for key in BASE for c in COND]


def sample(pool,m,sid,seed,purpose):
    # Uniform under a random permutation. The same image-level permutation is
    # restricted to each selector's own pool. No encounter order or label enters.
    import numpy as np
    key = sha256(f"R144/{seed}/{purpose}/{sid}".encode()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(key,"big")))
    rank = rng.permutation(576).tolist()
    return set([i for i in rank if i in pool][:m])


def layouts(sid,original,packed):
    o,p = set(original),set(packed)
    assert type(sid) is str and sid
    assert original==sorted(o) and packed==sorted(p) and len(o)==len(p)==192
    assert all(type(i) is int for i in o|p) and o|p<=GRID
    m = len(o-p)
    out = dict(OO=original,OP=packed,PO=original,PP=packed)
    for j,seed in enumerate(SEEDS,1):
        add = sample(GRID-(o|p),m,sid,seed,"add")
        delete = sample(o,m,sid,seed,"delete")
        assert len(add)==len(delete)==m
        out[f"OC{j}"] = sorted((o&p)|add)
        out[f"OU{j}"] = sorted((o-delete)|add)
    assert tuple(out)==COND and all(len(v)==len(set(v))==192 for v in out.values())
    return m,out


def config(name="D144i",job="R138"):
    parents=["R94","R03",job]
    return dict(name=name,kind="analysis",decision=DOC,program="packed_swap.py",
                code=["test_packed_swap.py","runio.py","packed_drift.py","paired.py","packed_plan.py",
                      "stage_packed_swap.py","tables.py","reference_tables.py"],
                parents=parents,pred=parents,samples=["A"],outputs=["index.json","summary.json"],
                reserve_bytes=300_000_000)


def trigger(data):
    import math
    assert len(data)>0
    summary={}
    for a in BASE.values():
        n=len(data)
        pairs=[(v["arms"][a]["O"],v["arms"][a]["P"]) for v in data.values()]
        m=[len(set(o["selected"])-set(p["selected"])) for o,p in pairs]
        count=sum(h>0 for h in m)
        delta=math.fsum(abs(o["score"]-p["score"]) for o,p in pairs)
        active=count*4>=n and (sum(m)*20>=n*192 or delta*16>=n)
        summary[a]=dict(images=n,changed=count,mean_m=sum(m)/n,mean_abs=delta/n,
                        max_m=max(m),eligible=active)
    return any(q["eligible"] for q in summary.values()),summary


def register(items,source):
    from packed_drift import reading
    data={i:dict(sha256=s["sha256"],arms={a:{} for a in BASE.values()}) for i,s in items.items()}
    for names,stream in source:
        for r in stream:
            if r["arm"] not in names or r["role"]!="A":
                continue
            sid=r["id"]
            reading(r,items[sid])
            a=r["arm"].removeprefix("packed__")
            which="O" if r["arm"]==a else "P"
            target=data[sid]["arms"][a]
            assert which not in target
            rec={k:r[k] for k in ("selected","score","yes","no","visual_hash","position_hash",
                                "ids_hash","mask_hash","position_hash_full")}
            if which=="P":
                rec["active_sha"]=r["active_sha"]
            target[which]=rec
    for v in data.values():
        assert all(set(pair)=={"O","P"} for pair in v["arms"].values())
        for stage in ("O","P"):
            assert len({pair[stage]["visual_hash"] for pair in v["arms"].values()})==1
        for field in ("ids_hash","mask_hash","position_hash_full"):
            assert len({s[field] for pair in v["arms"].values() for s in pair.values()})==1
    return data


def main(path):
    import study as st
    from verify_run import readlines
    root=Path(path).parent
    state=get(path)
    cfg=state["config"]
    assert cfg==config(state["name"],cfg["parents"][-1])
    assert state["samples"]=={"A":sha(st.manifest("A"))}
    items={s["id"]:s for s in rows(["A"])}
    assert Counter(s["dataset"] for s in items.values())=={"VisA":1516,"MVTec":865}
    def inputs(files):
        for f in files:
            assert Path(f).name=="predictions.jsonl"
            st.check_stop()
            yield from readlines(f)
    streams=[]
    for i,t in enumerate(cfg["parents"]):
        pr,ref,status,files=st.info(t)
        assert ref["samples"]["A"]==state["samples"]["A"]
        assert pr.name==state["parents"][i] and status["receipt"]==state["receipts"][t]
        names=({BASE["R"]},{BASE["A"]},{"packed__"+a for a in BASE.values()})[i]
        assert names<=set(ref["config"]["arms"])
        if i==2:
            assert ref["config"]["stage"]=="packed_query" and ref["config"]["level"]=="complete"
        streams.append((names,inputs(files)))
    data=register(items,streams)
    passed,checks=trigger(data)
    hist=[]
    for a in BASE.values():
        for ds in ("VisA","MVTec"):
            distribution=Counter()
            for sid,s in items.items():
                if s["dataset"]==ds:
                    z=data[sid]["arms"][a]
                    distribution[len(set(z["O"]["selected"])-set(z["P"]["selected"]))]+=1
            hist.extend(dict(base=a,dataset=ds,m=m,images=n) for m,n in sorted(distribution.items()))
    report=dict(trigger=passed,summary=checks,distribution=hist,receipts=state["receipts"],samples=state["samples"])
    put(root/"out"/"index.json",dict(rows=data,**report),new=True)
    put(root/"out"/"summary.json",report,new=True)
    print(checks,passed)


def export(tag):
    from reference_tables import Export
    ex=Export(tag)
    z=ex.source(tag,"summary.json")
    assert set(z["summary"])==set(BASE.values())
    assert z["trigger"]==any(v["eligible"] for v in z["summary"].values())
    ex.add("eligibility",[dict(base=b,**z["summary"][b]) for b in BASE.values()])
    for a,r in z["summary"].items():
        h={k:sum(v["images"] for v in z["distribution"] if v["base"]==a and v["m"]==k)
           for k in range(193)}
        assert sum(h.values())==r["images"] and r["changed"]==r["images"]-h[0]
        assert sum(i*n for i,n in h.items())/r["images"]==r["mean_m"]
    ex.add("distribution",z["distribution"])
    ex.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        from control import lock
        with lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(sys.argv[1])
