"""Apply the frozen per-parent rule to full-precision, co-measured evidence, after acceptance."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

from confirmation_stats import assess, ranking, PROGRESS
from control import E, R, get, lock, sha
from designs import AP, FULL, M, P
from study import path_for
from verify_run import state_for

STATIC=[AP,"ag","A192","uniform"]
ANCHORS=[FULL,P,M,*STATIC]
PARENT="r69_mad"
DESIGNS={
    "TA03":{
        PARENT:("r39_typical_no_mean","structure","two peak coefficients tied"),
        "r39_typical_pkb":("u09_full","p50",""),
        "r39_typical_no_mean":("e17_p_no_mean","p50",""),
        "r34_p_111":(P,"structure","removed alternate low and concentrated actions and associated controls"),
        "r35_j_local":("r34_p_111","structure","removed one independent high-action coefficient"),
        "r50_no16_ub":("r34_p_111","structure","no layer 16 lookup"),
        "r30_no16_pkb_ub":("u09_full","structure","no layer 16 lookup"),
        "u31_device":("u20_device","p50",""),
    },
    "TA05":{a:(PARENT,"p50","") for a in ("r94_10","r94_01","r94_11")},
}
LEDGER=E/"configs/ledger_b01.csv"


def structure(candidate,parent,removed,summary):
    entries={r["arm"]:r for r in csv.DictReader(LEDGER.read_text().splitlines())}
    size={r["arm"]:r["resident_bytes"] for r in summary["timing"] if r["dataset"]=="mixed"}
    def shape(arm):
        r=entries[PARENT if arm.startswith("r94_") else arm]
        taps=sum(c!="-" for c in r["middle_8_16_24"])+int(int(r["merger_n32"])>0)
        return dict(branches=int(r["branches"]),layers=taps,parameters=int(r["h_real"]),resident_bytes=size[arm])
    return dict(candidate=shape(candidate),parent=shape(parent),verified=True,removed=[removed] if removed else [])


def parent_progress(tag,mode,report):
    """TA03 uses PLAN's disjunction. TA05 explicitly narrows the scheduling claim to P50."""
    if tag=="TA05":
        assert mode=="p50"
        return mode
    assert tag=="TA03" and mode in PROGRESS
    options={r["metric"]:r["point_pass"] for r in report["progress"] if r["role"]=="parent"}
    assert set(options)==set(PROGRESS) and all(type(x) is bool for x in options.values()), options
    return next((k for k in (mode,*PROGRESS) if options[k]),mode)


def spec(tag,candidate,selected,summary):
    parent,mode,removed=DESIGNS[tag][candidate]
    params=dict(candidate=candidate,parent=parent,anchors=ANCHORS,static=STATIC,resize=selected["chosen"],
                scale_matched=selected["matched"],parent_progress=mode,merger_progress="tiny",
                structure=structure(candidate,parent,removed,summary))
    if tag=="TA03":
        unrestricted=assess(summary,**{**params,"parent_progress":None})
        assert unrestricted["status"]!="incomplete",unrestricted.get("missing",unrestricted)
        params["parent_progress"]=parent_progress(tag,mode,unrestricted)
    return params


def evaluate(summary,tag,refs):
    assert summary["split"]=="A" and set(DESIGNS[tag])<=set(refs)
    parameters={}
    reports=[]
    for a in DESIGNS[tag]:
        params=spec(tag,a,refs[a],summary)
        parameters[a]=params["structure"]["candidate"]["parameters"]
        report=assess(summary,**params)
        assert report["status"]!="incomplete",report.get("missing",report)
        assert all(t["point_pass"] is not None for t in report["checks"])
        assert all(t["point_pass"] is not None for t in report["progress"] if t["selected"])
        report["scheduled_priority"]=DESIGNS[tag][a][1]
        if tag=="TA03":
            raw=assess(summary,**{**params,"parent_progress":None})
            assert raw["point_pass"]==report["point_pass"]
        reports.append(report)
    return dict(tag=tag,reports=reports,ranking=ranking(reports,parameters),parameters=parameters)


def publish(tag,*,save=True):
    root,job,st=state_for(tag)
    cfg=job["config"]
    assert st["status"]=="verified" and cfg["pool"]=="latency_A"
    clock=get(root/"summary.json")
    assert sha(root/"summary.json")==get(root/"review.json")["details"]["time_summary"]
    assert clock["health"]["status"]=="accepted" and clock["quality_matches"]==len(cfg["arms"])*200
    score=path_for("S"+tag,"out/summary.json")
    control=path_for("D"+tag+"e","out/summary.json")
    event=get(control)
    assert event["tag"]==tag and event["source"]==root.name
    summary=get(score)
    for key,fields in (("timing",("dataset","arm")),("ratios",("dataset","candidate","reference"))):
        def index(obj):
            rows={tuple(row[k] for k in fields):row for row in obj[key]}
            assert len(rows)==len(obj[key]) and rows
            return rows
        official=index(summary)
        assert all(official[k]==v for k,v in index(event).items())
    assert cfg["arms"]==summary["design"]["timed_arms"]
    outcome=evaluate(summary,tag,cfg["frozen_scales"])
    assert all(r["resize_matched"]==clock["scale"][r["candidate"]]["matched"] for r in outcome["reports"])
    outcome["upstream"]={p.name if p.parent==E else str(p.relative_to(E if E in p.parents else R)):sha(p)
        for p in [Path(__file__),E/"confirmation_stats.py",LEDGER,score,control,root/"summary.json",E/"records"/"CB01.md",
                  E/"records"/("TA03-screen.md" if tag=="TA03" else "TA04.md")]}
    for r in outcome["reports"]:
        failed=[k["reference"]+"/"+k["dataset"]+"/"+k["metric"] for k in r["checks"] if not k["point_pass"]]
        failed.extend(k["role"]+"/"+k["metric"] for k in r["progress"] if k["selected"] and not k["point_pass"])
        print(r["candidate"],r["status"],r["conservative_pass"]," ".join(failed))
    print("ranked",outcome["ranking"])
    if save:
        folder=E/"results"/("Q"+tag)
        path=folder/"decision.json"
        if path.exists():
            assert outcome==get(path)
        else:
            folder.mkdir(exist_ok=True)
            path.write_text(json.dumps(outcome,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return outcome


if __name__=="__main__":
    with lock("timing",shared=True):
        publish(sys.argv[1],save="--dry" not in sys.argv[2:])
