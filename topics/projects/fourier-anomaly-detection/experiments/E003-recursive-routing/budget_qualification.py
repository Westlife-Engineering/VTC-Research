"""TA07. A single already-screened fixed policy competes with the matched online 192 control."""
from pathlib import Path
import csv
import sys

from confirmation_stats import assess,ranking
from control import E,R,sha,get,put,lock
from designs import AP,FULL,M,P
from study import path_for
from timing_path_budget import ARMS,FULL as ANCHOR
from timing_budget_evidence import SMALL,COMPETITOR
from verify_run import state_for

CANDIDATE=ARMS[0]
PARENT="r69_mad"
CONTROLS=[AP,"ag","A192","uniform",SMALL]
POINTS=E/"results/S109_screen/points.csv"
INDEX=POINTS.with_name("source.json")
DOC=E/"records/TA06.md"


def check_screen():
    meta=get(INDEX)
    assert meta["table"]==sha(POINTS) and meta["decision"]==sha(E/"records/R109-screen.md")
    rows=list(csv.DictReader(POINTS.read_text().splitlines()))
    assert {x["arm"] for x in rows}==set(ARMS)
    assert [x["arm"] for x in rows if x["system_quality_necessary"]=="True"]==[CANDIDATE]
    return meta


def spec(summary,selection):
    sizes={x["arm"]:x["resident_bytes"] for x in summary["timing"] if x["dataset"]=="mixed"}
    assert sizes[CANDIDATE]==sizes[ANCHOR]==sizes[PARENT]
    counts=dict(branches=2,layers=4,parameters=4,resident_bytes=sizes[ANCHOR])
    proof=dict(parent=counts,candidate=counts,removed=[],verified=True)
    return dict(candidate=CANDIDATE,parent=ANCHOR,anchors=[FULL,P,M,PARENT,COMPETITOR,*CONTROLS],
                static=[*CONTROLS,COMPETITOR],resize=selection["chosen"],scale_matched=selection["matched"],
                parent_progress="p50",merger_progress="tiny",structure=proof)


def evaluate(summary,selection):
    assert summary["split"]=="A" and summary["selected_counts"][CANDIDATE]==180
    metric=("tiny_recall","recall","fpr")
    pairs={(r["dataset"],r["candidate"],r["reference"]):r for r in summary["pairs"]}
    for d in ("VisA","MVTec"):
        for key in metric:
            assert pairs[d,CANDIDATE,PARENT][key]==pairs[d,CANDIDATE,ANCHOR][key]
    report=assess(summary,**spec(summary,selection))
    assert report["status"]!="incomplete",report.get("missing",report)
    assert all(row["point_pass"] is not None for row in report["checks"])
    assert all(row["point_pass"] is not None for row in report["progress"] if row["selected"])
    report["scheduled_priority"]="p50"
    parameters={CANDIDATE:4}
    return dict(reports=[report],ranking=ranking([report],parameters),parameters=parameters)


def publish(tag="TA07"):
    root,f,state=state_for(tag)
    c=f["config"]
    assert state["status"]=="verified" and c["pool"]=="latency_A" and c["decision"]=="records/TA06.md"
    assert f["code"][Path(__file__).name]==sha(__file__) and f["decision_hash"]==sha(DOC)
    clock=get(root/"summary.json")
    assert sha(root/"summary.json")==get(root/"review.json")["details"]["time_summary"]
    assert clock["health"]["status"]=="accepted" and clock["quality_matches"]==200*len(c["arms"])
    s=path_for("S"+tag,"out/summary.json")
    e=path_for("D"+tag+"e","out/summary.json")
    full=get(s)
    event=get(e)
    assert full["design"]["timed_arms"]==c["arms"]
    assert event["tag"]==tag and event["source"]==root.name
    for key,fields in (("timing",("dataset","arm")),("ratios",("dataset","candidate","reference"))):
        def index(obj):
            rows={tuple(row[k] for k in fields):row for row in obj[key]}
            assert len(rows)==len(obj[key]) and rows
            return rows
        assert index(full)==index(event)
    meta=check_screen()
    actual={r["dataset"]:r for r in full["quality"] if r["arm"]==CANDIDATE}
    count=[actual[d]["numerator"][k] for d in ("VisA","MVTec") for k in ("tiny_recall","recall","fpr")]
    assert count==meta["quality"][CANDIDATE]
    outcome=evaluate(full,c["frozen_scales"][CANDIDATE])
    report=outcome["reports"][0]
    assert report["resize_matched"]==clock["scale"][CANDIDATE]["matched"]
    outcome["tag"]=tag
    files=[Path(__file__).resolve(),E/"confirmation_stats.py",DOC,INDEX,POINTS,E/"records/R109-screen.md",
           E/"records/R123.md",E/"records/CB01.md",s,e,root/"summary.json",root/"review.json"]
    outcome["upstream"]={str(p.relative_to(E if E in p.parents else R)):sha(p) for p in files}
    missing=[v for v in report["checks"] if not v["point_pass"]]
    missing.extend(v for v in report["progress"] if v["selected"] and not v["point_pass"])
    path=E/"results"/("Q"+tag)/"decision.json"
    path.parent.mkdir(exist_ok=True)
    if path.is_file():
        assert get(path)==outcome
    else:
        put(path,outcome,new=True)
    print(CANDIDATE,report["status"],[(v["reference"],v["metric"],v["point"]) for v in missing])
    print("ranked",outcome["ranking"])


if __name__=="__main__":
    with lock("timing",shared=True):
        publish(*sys.argv[1:])
