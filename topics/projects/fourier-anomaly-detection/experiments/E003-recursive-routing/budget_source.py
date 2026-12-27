"""D109i. Authenticate and expose query orders, never outcomes, for an A-only intervention."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import sys

from control import digest,get,put
from runio import rows
from verify_run import readlines

DOC="records/R109.md"
ACTIONS={"L":"X_RO_2_FO","H":"X_OO_8_FO"}
PARENT="r69_mad"
COUNTS={"VisA":{"L":748,"H":768},"MVTec":{"L":242,"H":623}}
SHIFT=120
SCHEDULE={d:{b:divmod(72*sum(c.values())+SHIFT*(sum(c.values())-v),sum(c.values()))
             for b,v in c.items()} for d,c in COUNTS.items()}
RAW=["b109_L72","b109_H72","b109_uniform72",*["b109_"+x+y for x in "HL" for y in ("lo","hi")]]
COMMON=("role","sha256","text_rows","visual_hash","grid","ids_hash","position_hash_full","mask_hash","n")
SAME=("order","selected","position_hash","score","yes","no","hit","defect","coverage","k","action")


def config(name="D109i"):
    return dict(name=name,kind="analysis",program="budget_source.py",decision=DOC,
                parents=["R01","R69"],pred=["R01","R69"],samples=["A","calibration"],
                code=["simple_medoid.py","test_budget.py"],outputs=["choices.jsonl","summary.json"],
                reserve_bytes=100_000_000)


def valid(order):
    assert len(order)==192 and len(set(order))==192
    assert all(type(v) is int and 0<=v<576 for v in order)


def plan(dataset,branch):
    """Live branch controls action. The data-set-specific fixed-cost arms are controls only."""
    assert branch in ACTIONS and dataset in SCHEDULE
    entries={RAW[0]:("L",72),RAW[1]:("H",72),RAW[2]:("U",72)}
    for target in ("H","L"):
        q,r=SCHEDULE[dataset][target]
        assert r and 72<q<192
        entries["b109_"+target+"lo"]=(branch,q)
        entries["b109_"+target+"hi"]=(branch,q+1)
    assert list(entries)==RAW
    return entries


def foreground(cfg):
    from study import path_for
    from control import R
    p=path_for(cfg["cpu_parents"][0],"out/choices.jsonl")
    assert str(p.relative_to(R))==cfg["ranks"]
    return p


def lookup(path,ids):
    ids=set(ids)
    out={}
    for row in readlines(path):
        if row["id"] in ids:
            assert row["id"] not in out and row["branch"] in ACTIONS
            assert set(row)=={"id","sha256","role","branch","H","L"}
            for a in ACTIONS:
                valid(row[a])
            out[row["id"]]=row
    assert out.keys()==ids
    return out


def main(path):
    from study import select_paths,check_stop
    state=get(path)
    cfg=state["config"]
    assert cfg==config(state["name"])
    data=rows(cfg["samples"])
    originals={}
    rev={v:k for k,v in ACTIONS.items()}
    for p in select_paths(["R01"]):
        check_stop()
        for row in readlines(p):
            if row["arm"] in rev:
                sid=row["id"]
                key=sid,rev[row["arm"]]
                assert key not in originals and row["arm"]==row["action"]
                valid(row["order"])
                assert row["selected"]==sorted(row["order"]) and row["k"]==192
                originals[key]=row
    gate={}
    for p in select_paths(["R69"]):
        check_stop()
        for row in readlines(p):
            if row["arm"]==PARENT:
                sid=row["id"]
                assert sid not in gate and row["branch"] in ACTIONS and row["action"]==ACTIONS[row["branch"]]
                assert row["branch"]==("H" if row["signals"]["pool"]>=row["signals"]["cut"] else "L")
                gate[sid]=row
    assert len(gate)==len(data)==12221 and len(originals)==2*len(data)
    out=path.parent/"out"
    out.mkdir()
    count=Counter()
    with (out/"choices.jsonl").open("x") as f:
        for sample in data:
            sid=sample["id"]
            r=gate.pop(sid)
            b=r["branch"]
            assert all(r[k]==sample[k] for k in ("id","role","sha256"))
            q={side:originals.pop((sid,side)) for side in ACTIONS}
            assert all(a[k]==r[k] for k in COMMON for a in q.values())
            assert all(q[b][k]==r[k] for k in SAME),(sid,b)
            count[sample["dataset"],r["role"],b]+=1
            keys={k:r[k] for k in ("id","sha256","role","branch")}
            outrow=dict(**keys,**{side:a["order"] for side,a in q.items()})
            f.write(json.dumps(outrow,sort_keys=True,separators=(",",":"))+"\n")
    assert not originals and not gate
    assert all(count[d,"A",b]==v for d,c in COUNTS.items() for b,v in c.items())
    put(out/"summary.json",dict(parents=state["receipts"],samples=state["samples"],
            images=len(data),ordered_tracks=2*len(data),exact_matches=len(data),
            id_hash=digest([s["id"] for s in data]),actions=ACTIONS,counts={"|".join(k):v for k,v in count.items()},
            schedules={d:plan(d,"L") for d in COUNTS}),new=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
