"""CPU-only D29. Validate independent ordering witnesses and compare costs before any physical choice."""
from __future__ import annotations
import sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np

import partner_bound as b
import two_cell as old
from control import E,get,put,append,sha,digest
from runio import rows,product,grouped
from paired import label
from study import info,path_for,check_stop
from verify_run import readlines
from tables import output


def config(tag="D29a"):
    assert tag=="D29a"
    spec=get(E/"configs/D20.json")
    return dict(spec,name=tag,parents=[*spec["parents"],"D20"],decision="records/D29a.md",
                retry_of="20261226T112722Z-gpu41-eb2ac6a0854a46bfaa3408ed5faa5eed",
                program="partner_study.py",code=spec["code"]+["two_cell.py","partner_bound.py","test_partner_bound.py","configs/D20.json","records/D29.md"],
                caps=list(b.CAPS),methods=list(b.MODES),guards=[0.,b.ERR],reserve_bytes=200000000)


def candidate(sim,full,ref,oldrow,model,order):
    n=len(sim)
    layer,stats=model
    assert (b.T,b.GAP,b.MAD_TO_SD)==(old.T,old.GAP,old.old.MAD_TO_SD)
    assert b.MIDDLE==old.MIDDLE and 2*b.RETURN==old.QUERY*4
    mad=tuple(float(np.asarray(v).item()) for v in stats["no_mean"]["mad"])
    calc,z=old.energy(full[None],model)
    assert old.sha_array(full)==ref["maps_sha"]==oldrow["maps_sha"]
    assert b.value(z[0],mad)==float(calc[0])==ref["signals"]["gate_value"]==oldrow["risk"]
    truth=ref["branch"]
    assert truth==oldrow["branch"]==("H" if calc[0]>=b.T else "L")
    slots={}
    for cap in b.CAPS:
        idx=sorted(order[:cap]);post=sorted(set(range(n))-set(idx))
        head,suffix=(sim[v,576:].max(axis=0).reshape(3,576,4) for v in (idx,post))
        for error in (0.,b.ERR):
            lower,upper,lo,hi=b.intervals(full[0],head,suffix,layer["layers"],error)
            assert (lo<=z[0]).all() and (hi>=z[0]).all()
            if not error:
                assert np.array_equal(z[0],lo) and np.array_equal(hi,lo)
            survivor=b.partners(upper,mad)
            for mode in b.MODES:
                r=b.simulate(lower,upper,lo,hi,mad,mode)
                verdict,k,j=r
                assert verdict=="?" or verdict==truth
                if "partners" in mode and not error and verdict=="?":
                    assert abs(calc[0]-b.T)<=b.GAP
                if mode=="partners" and j:
                    assert k==0 and j==len(survivor)
                if mode=="two_then_partners":
                    assert k+j<=len(survivor) and (not j or k==2)
                if cap==8 and not error:
                    assert b.value(upper,mad)==oldrow["upper"]
                    if mode in ("two","prefix"):
                        key=old.ACTIONS.index("upper4" if mode=="two" else "prefix")
                        assert verdict==oldrow["decisions"][key]
                slots[cap,("guarded" if error else "ideal"),mode]=r
    return slots


def main(path):
    state=get(path);cfg=state["config"]
    assert cfg==config()
    for tag in cfg["parents"]:
        root,job,status,files=info(tag)
        assert root.name in state["parents"] and status["receipt"]==state["receipts"][tag]
        if tag=="G17":
            assert state["samples"]==job["samples"]
            predictions=files
    out=path.parent/"out";out.mkdir()
    d20={r["id"]:r for r in readlines(path_for("D20","out/diagnostic.jsonl"))}
    orders=get(path_for("D01","out/orders.json"))
    support=grouped(rows(["support"]))
    for key,plan in orders.items():
        assert digest([v["id"] for v in support[key]])==plan["ordered_id_hash"]
    data={q["id"]:q for q in rows(["A","calibration"])}
    models,oldfit=old.sg.prepare()
    assert oldfit==get(path_for("G17","out/fits.json"))
    totals=defaultdict(Counter);counts=defaultdict(list);seen=set()
    with old.maps.Evidence("Q09") as ev:
        for src in predictions:
            for ref in readlines(src):
                if ref["arm"]!=old.TARGET:continue
                sid=ref["id"];rec=data[sid];key=product(rec)
                assert ref["role"]==rec["role"] and sid not in seen and ev.index[sid]["visual"]==ref["visual_hash"]
                seen.add(sid)
                sim=ev.read(rec,full=True)["maxima"]
                assert len(sim)==orders[key]["n"]
                order=orders[key]["methods"]["random"]["order"]
                slots=candidate(sim,old.maps.expand(sim),ref,d20.pop(sid),models[key]["p"],order)
                append(out/"diagnostic.jsonl",dict(id=sid,slots={"_".join(map(str,k)):v for k,v in slots.items()}))
                size=label(rec) if rec["role"]=="A" else "calibration"
                for mode,r in slots.items():
                    parts=b.costs(len(sim),mode[0],r)
                    for name,where in ((rec["product"],size),("ALL",size),("ALL","all")):
                        g=(rec["dataset"],rec["role"],name,where,*mode)
                        totals[g].update(parts)
                        counts[g].append(parts["queries"])
                if len(seen)%500==0:check_stop();print(len(seen),flush=True)
    assert not d20 and seen==data.keys() and len(seen)==12221
    output_rows=[]
    for k,v in sorted(totals.items()):
        ds,role,name,size,cap,guard,mode=k
        q=np.asarray(counts[k])
        assert len(q)==v["images"] and q.sum()==v["queries"]
        assert v["host_upload"]<=v["gpu_upload"]<=v["full_bytes"]
        p50,p95,p99=np.quantile(q,[.5,.95,.99])
        output_rows.append(dict(dataset=ds,role=role,product=name,size=size,cap=cap,guard=guard,method=mode,
                           **v,query_p50=p50,query_p95=p95,query_p99=p99,query_max=int(q.max()),query_mean=q.mean(),
                           pairs_pct=100*v["pairs"]/v["full_pairs"],gpu_pct=100*v["gpu_upload"]/v["full_bytes"],
                           host_pct=100*v["host_upload"]/v["full_bytes"],min_scan_pct=100*v["host_scan_min"]/v["full_bytes"]))
    output(out,"costs",output_rows)
    aggregates=[r for r in output_rows if r["size"]=="all"]
    put(out/"summary.json",dict(checked=len(seen),decisions=len(seen)*len(slots),inputs=state["receipts"],
               aggregates=aggregates,costs=sha(out/"costs.csv"),witness=sha(out/"diagnostic.jsonl")))


if __name__=="__main__":
    if sys.argv[1]=="config":
        from designs import write
        write("D29a",config())
    else:main(Path(sys.argv[1]))
