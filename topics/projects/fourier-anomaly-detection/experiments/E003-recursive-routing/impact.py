"""Audit each matched decision from risk through coverage, score and threshold. CPU only."""
from __future__ import annotations
from collections import defaultdict,Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import statistics
import struct
import sys
from control import get,put
from runio import rows,product
from study import path_for,select_paths
from verify_run import readlines
from tables import output
from paired import label


@dataclass(slots=True)
class Value:
    score:float
    selection:int
    order:bytes
    position:str
    visual:str
    hit:int|None
    defect:int|None
    branch:str
    action:str
    risk:float|None
    trace:dict|None

    @staticmethod
    def parse(r):
        order=r["order"]
        kept=r["selected"]
        assert kept==sorted(set(order)) and len(kept)==len(order) and len(order) in (0,72,192)
        key=sha256(struct.pack("<"+"H"*len(order),*order)).digest()
        bits=sum(1<<x for x in kept) if kept else (1<<576)-1
        return Value(r["score"],bits,key,r["position_hash"],r["visual_hash"],r["hit"],r["defect"],
                     r["branch"],r["action"],r.get("r"),r.get("risk_trace"))


def attributes(x,y,cut_x,cut_y,anomaly):
    """x is the new arm, y is the reference. Common to normal and anomalous queries."""
    a=x.score>cut_x;b=y.score>cut_y; parent_call=x.score>cut_y
    changed=x.selection!=y.selection
    assert x.visual==y.visual
    if not changed:
        assert x.position==y.position and x.score==y.score and x.hit==y.hit
    displaced=(y.selection & ~x.selection).bit_count()
    rescue=a!=b and a==anomaly
    lost=a!=b and b==anomaly
    yall=anomaly and y.hit==y.defect
    xall=anomaly and x.hit==x.defect
    out=dict(images=1,order_change=x.order!=y.order,set_change=changed,displaced=displaced,
             score_change=x.score!=y.score,score_increase=x.score>y.score,
             score_delta=x.score-y.score,abs_delta=abs(x.score-y.score),
             alarm=a,ref_alarm=b,rescued=rescue,lost=lost,
             same_set_alarm_flip=not changed and a!=b,
             same_set_rescued=not changed and rescue,same_set_lost=not changed and lost,
             fixed_alarm_flip=parent_call!=b,threshold_effect=parent_call!=a,
             threshold_only_flip=parent_call==b and a!=b,threshold_canceled=parent_call!=b and a==b,
             all_gain=xall and not yall,all_loss=yall and not xall,
             gained_all_and_lost_alarm=xall and not yall and lost,
             lost_all_and_rescued=yall and not xall and rescue,
             complete_and_missed=xall and not a,ref_complete_and_missed=yall and not b,
             missed_both_complete=xall and yall and not a and not b)
    if x.risk is not None and y.risk is not None:
        out.update(risk_change=x.risk!=y.risk,risk_delta=x.risk-y.risk,risk_higher=x.risk>y.risk,
                   risk_changed_set_fixed=x.risk!=y.risk and not changed)
    return out


def routes(data,files,arms):
    result={}
    for path in files:
        for r in readlines(path):
            sid=r["id"];a=r["arm"]
            assert sid in data and r["role"]==data[sid]["role"]
            if a not in arms:
                continue
            assert (sid,a) not in result and r["k"] in (72,192,576)
            result[sid,a]=Value.parse(r)
    assert len(result)==len(data)*len(arms)
    return result


def thresholds(study,detail,values,arms):
    out={}
    for p in detail["products"]:
        tag=p["dataset"]+"/"+p["product"]
        cal=[s["id"] for s in study.values() if product(s)==tag and s["role"]=="calibration"]
        assert len(cal)==p["calibration"]
        for a in arms:
            cut=sorted(values[sid,a].score for sid in cal)[len(cal)-len(cal)//20-1]
            assert cut==p["thresholds"][a]["point"]
            out[tag,a]=cut
    return out


def risk_table(data,values,arms):
    groups=defaultdict(list)
    for sid,r in data.items():
        group="calibration" if r["role"]=="calibration" else label(r)
        for a in arms:
            x=values[sid,a]
            if x.risk is not None or x.trace is not None:
                for p in (r["product"],"ALL"):
                    groups[r["dataset"],p,group,a].append(x)
    for (ds,product_name,group,a),seq in sorted(groups.items()):
        n=len(seq)
        row=dict(dataset=ds,product=product_name,size=group,arm=a,images=n)
        if seq[0].trace:
            vals=[x.trace["r_first"] for x in seq]
            row.update(variable=sum(x.trace["r_changes"]>0 for x in seq),
                       r_last_lower=sum(x.trace["r_last"]<x.trace["r_first"] for x in seq),
                       r_last_higher=sum(x.trace["r_last"]>x.trace["r_first"] for x in seq),
                       j_stuck=sum(x.trace["j_last"]==2 for x in seq),
                       mean_j_last=statistics.mean(x.trace["j_last"] for x in seq),
                       mean_step_r=statistics.mean(x.trace["r_mean"] for x in seq))
        else:
            vals=[x.risk for x in seq]
        assert all(0<=v<=1 for v in vals)
        row.update(mean_r=statistics.mean(vals),median_r=statistics.median(vals),zero=vals.count(0),
                   half=vals.count(.5),one=vals.count(1))
        yield row


def check_primary(s,by_size):
    n=0
    for pair in s["pairs"]:
        ds=pair["dataset"]
        if ds=="equal":
            continue
        a,b=pair["candidate"],pair["reference"]
        for endpoint,sizes in [("tiny_recall",["tiny"]),("recall",["other","tiny"]),("fpr",["normal"])]:
            v=sum((by_size[ds,a,b,z]["images"] for z in sizes))
            truth=pair["transitions"][endpoint]
            assert truth["n"]==v
            for k in ("rescued","lost"):
                assert truth[k]==sum(by_size[ds,a,b,z][k] for z in sizes)
            for z in sizes:
                q=by_size[ds,a,b,z]
                assert q["same_set_alarm_flip"]==q["same_set_rescued"]+q["same_set_lost"]
                assert q["same_set_rescued"]<=q["rescued"] and q["same_set_lost"]<=q["lost"]
            n+=1
    return n


def reports(data,values,cuts,design):
    by_size=defaultdict(Counter);by_action=defaultdict(Counter);by_product=defaultdict(Counter)
    for sid,r in data.items():
        group="calibration" if r["role"]=="calibration" else label(r)
        ds=r["dataset"];prod=product(r)
        if {"ag","A192"}<=set(design["arms"]) and values[sid,"ag"].risk==1:
            assert values[sid,"ag"].order==values[sid,"A192"].order
        for a,b in design["pairs"]:
            x=values[sid,a];y=values[sid,b]
            diff=attributes(x,y,cuts[prod,a],cuts[prod,b],bool(r["label"]))
            by_size[ds,a,b,group].update(diff)
            if r["role"]=="A":
                by_action[ds,a,b,group,y.action,x.action].update(diff)
                by_product[ds,a,b,group,r["product"]].update(diff)
    return by_size,by_action,by_product


def flatten(table,extra):
    keys=["dataset","candidate","reference","size",*extra]
    for group,v in sorted(table.items()):
        row=dict(zip(keys,group,strict=True))
        assert v["images"]>0
        for k,n in v.items():
            if k in ("score_delta","abs_delta","displaced","risk_delta"):
                row["mean_"+k]=n/v["images"]
            else:
                row[k]=int(n)
        yield row


def main(file):
    cfg=get(file)["config"];tag=cfg["score"]
    summary=get(path_for(tag,"out/summary.json"))
    detail=get(path_for(tag,"out/details.json"))
    assert tag in cfg["parents"] and summary["split"]=="A"
    design=summary["design"]
    assert not any(a.startswith("resize") for a in design["arms"])
    data={s["id"]:s for s in rows(["A","calibration"])}
    values=routes(data,select_paths(cfg["pred"]),design["arms"])
    cuts=thresholds(data,detail,values,design["arms"])
    by_size,by_action,by_product=reports(data,values,cuts,design)
    checked=check_primary(summary,by_size)
    folder=file.parent/"out";folder.mkdir()
    output(folder,"flow",flatten(by_size,[]))
    output(folder,"flows_by_action",flatten(by_action,["previous_action","action"]))
    output(folder,"flows_by_product",flatten(by_product,["product"]))
    dist=list(risk_table(data,values,design["arms"]))
    if dist:
        output(folder,"risk",dist)
    put(folder/"summary.json",dict(matched_rows=len(values),verified_endpoints=checked,score=tag,
                        threshold_matches=len(cuts),risk_rows=len(dist),flow_rows=len(by_size)))
    print("validated",checked,"paired endpoints and",len(cuts),"cutoffs")


if __name__=="__main__":
    main(Path(sys.argv[1]))
