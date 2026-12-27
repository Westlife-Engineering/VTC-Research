"""R07. Conditional matching of two already-executed choices. No new LM inputs."""
from __future__ import annotations
from collections import Counter
from itertools import groupby
import json
import math
import os
from pathlib import Path
import sys
from paired import check,records,manifests,write,product,label
from gate_replay import SIGNATURE,READOUT,P61,MERGER,old

PAIRS={"rank":("fg","A192"),"act":(old.LOW_FIXED,old.UP_BASE)}
GATES=("p","m","h","s")
ARMS=tuple(f"g7_{b}_rank" for b in (*GATES,"sat"))+("g7_sat_act",)
MATCH=(*SIGNATURE,*READOUT,"role","id","sha256","order","k")
INPUT=(*SIGNATURE,"role","id","sha256","k")


def source_equal(a,b):
    return all(a[k]==b[k] for k in MATCH)


def condition(flags,risk):
    check(set(flags)==set(GATES) and all(isinstance(v,bool) for v in flags.values()),"gate identities")
    check(isinstance(risk,(float,int)) and 0<=risk<=1,"ag risk")
    flags=dict(flags,sat=risk==1)
    for arm in ARMS:
        _,b,kind=arm.split("_")
        yield arm,flags[b],PAIRS[kind][int(flags[b])]


def verify(r,rows,rec):
    sid=rec["id"]
    a=r["arm"]
    check((r["id"],r["role"],r["sha256"])==(sid,rec["role"],rec["sha256"]),"sample drift")
    check(all(r[k]==rows["ag"][k] for k in INPUT) and r["grid"]==[24,24],"query drift")
    check(r["score"]==r["yes"]-r["no"] and math.isfinite(r["score"]),"score drift")
    check(len(r["order"])==len(r["selected"])==r["k"]==192 and
          r["selected"]==sorted(set(r["order"])) and 0<=min(r["selected"])<=max(r["selected"])<576,
          "arm budget")
    origin=rows[r["readout_arm"]]
    check(origin["readout_arm"]==origin["arm"] and
          all(origin[k]==r[k] for k in INPUT+READOUT),"downstream input mismatch")
    if a in sum(PAIRS.values(),()):
        check(r["action"]==a,"fixed action")


def derive(rec,rows,binary):
    flags={}
    for arm in ["ag",P61,MERGER,*sum(PAIRS.values(),())]:
        verify(rows[arm],rows,rec)
    for b in GATES:
        r=binary[b]
        verify(r,rows,rec)
        check(r["arm"]==f"b6_{b}_bin" and r["branch"] in ("L","H"),"binary gate")
        high=r["branch"]=="H"
        expected=PAIRS["act"][int(high)]
        check(r["action"]==expected and source_equal(r,rows[expected]),"binary intervention")
        if b in ("p","m"):
            ancestor=rows[P61 if b=="p" else MERGER]
            check(high==(ancestor["branch"] in ("U","B")) and
                  r["signals"]["PKB0131"]==ancestor["signals"]["PKB0131"],"parent gate")
        flags[b]=high
    risk=rows["ag"]["r"]
    if risk==1:
        check(source_equal(rows["ag"],rows["A192"]),"saturation identity")
    for arm,high,action in condition(flags,risk):
        base=rows[action]
        result={k:base[k] for k in (*MATCH,"readout_arm","steps")}
        result.update(arm=arm,branch="H" if high else "L",action=action,x=None)
        yield result


def blocks(paths,expected):
    for path in paths:
        for sid,group in groupby(records([path]),key=lambda row:row["id"]):
            items=list(group)
            keys=[r["arm"] for r in items]
            check(len(keys)==len(set(keys)) and set(keys)==set(expected),f"incomplete prediction {sid}")
            yield sid,{r["arm"]:r for r in items}


def main(file):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","requires CPU")
    from study import info,get,manifest,sha
    state=get(file)
    cfg=state["config"]
    check(cfg["parents"]==cfg["pred"]==["R01","G06"] and cfg["kind"]=="replay","parents")
    root,f,s,files=info("R01")
    gate,g,reg,gate_files=info("G06")
    check(state["receipts"]=={"R01":s["receipt"],"G06":reg["receipt"]} and
          g["receipts"]=={"R01":s["receipt"]} and state["parents"]==[root.name,gate.name],"lineage")
    check(f["samples"]==g["samples"]==state["samples"]==
          {a:sha(manifest(a)) for a in ("A","calibration")},"manifests")
    ids=manifests(manifest("A"),manifest("calibration"))
    summary=get(gate/"out/summary.json")
    check(sha(gate/"out/summary.json")==get(gate/"receipt.json")["outputs"]["out/summary.json"]["sha256"],
          "gate receipt")
    out=file.parent/"out";out.mkdir()
    calls=Counter();counts=Counter();seen=set()
    with (out/"predictions.jsonl").open("x") as dest:
        for original,derived in zip(blocks(files,f["config"]["arms"]),blocks(gate_files,summary["arms"]),strict=True):
            sid,group=original
            check(sid==derived[0] and sid in ids and sid not in seen,"image identity/order")
            rec=ids[sid];seen.add(sid)
            gates={k:derived[1][f"b6_{k}_bin"] for k in GATES}
            for r in derive(rec,group,gates):
                dest.write(json.dumps(r,allow_nan=False,ensure_ascii=False,separators=(",",":"))+"\n")
                calls[(*product(rec),rec["role"],label(rec),r["arm"],r["branch"])]+=1
                counts[r["arm"]]+=1
    check(set(ids)==seen and counts=={a:len(ids) for a in ARMS},"incomplete replay")
    detail=[dict(dataset=ds,product=p,role=role,label=t,arm=a,branch=b,n=n)
            for (ds,p,role,t,a,b),n in sorted(calls.items())]
    write(out/"summary.json",dict(images=len(ids),arms=ARMS,counts=counts,dispatch=detail))
    write(out/"audit.json",dict(inputs=state["receipts"],samples=state["samples"],
                   outputs={p.name:sha(p) for p in out.iterdir()}))
    print("checked",len(ids),"images, arms",ARMS)


if __name__=="__main__":
    main(Path(sys.argv[1]))
