"""D109j. Reconstruct the 2x2 table and the effects of budget randomization and action choice."""
from __future__ import annotations

from pathlib import Path
import csv
import json
import sys

from budget_source import ACTIONS,DOC,PARENT,RAW
import budget_value as value
import budget_shuffle as randomization
from control import get,put
from runio import rows
from study import path_for,select_paths,check_stop
from verify_run import readlines

NAMES=("actual","products","strata","metrics","net","leave_one")
POLICY={"H_short":"b109_H_short","L_short":"b109_L_short","all_short":"b109_short","all_long":PARENT}
BOTH={"actual":(POLICY["all_short"],PARENT),"always_L":(RAW[0],ACTIONS["L"]),"always_H":(RAW[1],ACTIONS["H"])}


def config(name="D109j",score="S109",parent="R109"):
    inputs=["R01","R69",parent]
    return dict(name=name,kind="analysis",decision=DOC,program="budget_effects.py",parents=[*inputs,score],
                pred=inputs,score=score,samples=["A","calibration"],
                code=["paired.py","budget_source.py","budget_anchors.py","budget_shuffle.py","budget_value.py","test_budget.py",
                      "test_budget_value.py","test_budget_shuffle.py","BUDGET_SHUFFLE.md","BUDGET_VALUE.md"],
                seed=42,reps=2000,draws=999,reserve_bytes=200_000_000,
                outputs=["summary.json",*["shuffle_"+k+".csv" for k in NAMES],
                         *["value_"+k+".csv" for k in value.TABLES]])


def inputs(cfg):
    want={r["id"]:{k:r[k] for k in ("id","dataset","product","role","group_id","label","tiny","sha256")}
          for r in rows(cfg["samples"])}
    assert len(want)==12221
    for tag,decode in zip(cfg["pred"],({ACTIONS["L"]:"ll",ACTIONS["H"]:"hl"},
                                      {PARENT:"long"},{RAW[0]:"ls",RAW[1]:"hs"}),strict=True):
        for file in select_paths([tag]):
            check_stop()
            for r in readlines(file):
                key=decode.get(r["arm"])
                if not key:
                    continue
                sample=want[r["id"]]
                assert (r["role"],r["sha256"])==(sample["role"],sample["sha256"])
                assert key not in sample and r["score"]==r["yes"]-r["no"]
                sample[key]=r["score"]
                if key=="long":
                    sample["branch"]=r["branch"]
                if key in ("ls","hs"):
                    assert r["k"]==72 and r["gate"]==sample["branch"]
    for r in want.values():
        y=r["branch"].lower()
        assert r[y+"l"]==r["long"]
        r["short"]=r[y+"s"]
    return list(want.values())


def validate(controls,mechanism,score):
    s=get(path_for(score,"out/summary.json"))
    d=get(path_for(score,"out/details.json"))
    thresholds={(u["dataset"],u["product"],k):v["point"] for u in d["products"] for k,v in u["thresholds"].items()}
    truth={(u["dataset"],u["arm"]):u["numerator"] for u in s["quality"]}
    assert len(d["products"])==27
    for r in controls["actual"]:
        v=truth[r["dataset"],POLICY[r["direction"]]]
        assert [v[m] for m in randomization.METRICS]==[r[k] for k in ("tiny_tp","tp","fp")]
    for r in controls["products"]:
        assert r["cut"]==thresholds[r["dataset"],r["product"],POLICY[r["direction"]]]
    for r in mechanism["thresholds"]:
        for k,a in zip(("short","long"),BOTH[r["action"]],strict=True):
            assert r[k]==thresholds[r["dataset"],r["product"],a]
    for r in mechanism["counts"]:
        if r["mode"]!="own" or r["scope"]!="dataset" or r["branch"]!="all":
            continue
        for k,a in zip(("short_wrong","long_wrong"),BOTH[r["action"]],strict=True):
            v=truth[r["dataset"],a]
            count={"normal":v["fpr"],"tiny":r["n"]-v["tiny_recall"],
                   "other":r["n"]-(v["recall"]-v["tiny_recall"])}[r["kind"]]
            assert count==r[k]
    return dict(gates=len(controls["products"]),value_cuts=2*len(mechanism["thresholds"]),
                actual_endpoints=3*len(controls["actual"]))


def main(path):
    st=get(path)
    cfg=st["config"]
    items=inputs(cfg)
    controls=randomization.evaluate(items,seed=cfg["seed"],draws=cfg["draws"])
    check_stop()
    mechanism=value.evaluate(items,seed=cfg["seed"],reps=cfg["reps"])
    checks=validate(controls,mechanism,cfg["score"])
    out=path.parent/"out"
    out.mkdir()
    counts={}
    for name,data in (("shuffle",controls),("value",mechanism)):
        for key,table in data.items():
            json.dumps(table,allow_nan=False)
            f=name+"_"+key+".csv"
            fields=list(dict.fromkeys(k for r in table for k in r))
            with (out/f).open("x") as stream:
                w=csv.DictWriter(stream,fields,lineterminator="\n")
                w.writeheader()
                w.writerows(table)
            counts[f]=len(table)
    put(out/"summary.json",dict(split="A",parents=st["receipts"],samples=st["samples"],checks=checks,
              images=len(items),counts=counts,reps=cfg["reps"],draws=cfg["draws"],seed=cfg["seed"]),new=True)


def export(tag="D109j"):
    from reference_tables import Export
    from review_tables import subset
    ex=Export(tag)
    for key in ("actual","products","metrics","net","strata","leave_one"):
        subset(ex,tag,"shuffle_"+key)
    subset(ex,tag,"value_standardized")
    subset(ex,tag,"value_leave_product",lambda r:r["mode"]=="own" and r["action"] in ("actual","balanced"))
    subset(ex,tag,"value_counts",lambda r:r["scope"]=="dataset")
    subset(ex,tag,"value_thresholds")
    from study import info
    subset(ex,info(tag)[1]["config"]["score"],"cost")
    ex.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        from control import lock
        with lock("timing",shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))
