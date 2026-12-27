"""Validated timing lineage, single accepted retry and per-pass diagnostics."""
from collections import defaultdict
import json
import numpy as np
from control import E, get, sha
from study import info
from verify_run import readlines, state_for
from designs import write
from tables import output


def measured(tag):
    root,f,state,files=info(tag)
    cfg=f["config"]
    assert state["status"]=="verified" and cfg["stage"]=="latency" and len(files)==1
    assert sha(root/"summary.json")==get(root/"review.json")["details"]["time_summary"]
    obj=get(root/"summary.json")
    assert len(state["workers"])==1 and obj["health"]["status"]=="accepted"
    if cfg.get("health_policy")=="paired-events-v1":
        assert obj["health"]["policy"]==cfg["health_policy"] and type(obj["health"]["thermal_delta"]) is bool
    else:
        assert not obj["health"]["flags"] and "health_policy" not in cfg
    return root,cfg,obj,files[0]


def score_retry(base,ok,new):
    """Link a new score-only config to a complete health-only retry. No partial passes."""
    scoring=get(E/f"configs/{base}.json")
    assert scoring["kind"]=="score-only" and len(scoring["timing"])==1
    initial=scoring["timing"][0]
    assert initial!=ok and new!=base
    _,cfg,_,_=measured(ok)
    assert cfg["pool"]=="latency_A"
    now=cfg
    incidental={"name","parents","decision","retry_of","device_priority","rejected_devices","device_basis","code","assets"}
    while now["name"]!=initial:
        prev,parent,state=state_for(now["retry_of"])
        assert state["status"]=="failed" and get(E/f"results/runs/{prev.name}.json")["status"]=="failed"
        pre=parent["config"]
        assert now["parents"]==pre["parents"]+[pre["name"]]
        for key in set(now)|set(pre):
            if key not in incidental: assert now[key]==pre[key]
        assert set(pre["assets"])<=set(now["assets"]) and set(pre["code"])<=set(now["code"])
        assert all(h==get(prev/"frozen.json")["code"][k]==sha(E/k) for k,h in parent["code"].items())
        now=pre
    assert scoring["parents"]==scoring["pred"]+[initial]
    assert cfg["arms"]==get(E/scoring["design"])["timed_arms"]
    write(new,dict(scoring,name=new,parents=[*scoring["pred"],ok],timing=[ok]))


def publish(tag):
    """Descriptive order check. Retain both passes in all primary statistics."""
    root,cfg,s,file=measured(tag)
    used=defaultdict(list)
    for r in readlines(file):
        assert r["pass_id"] in (0,1)
        used[r["arm"],r["pass_id"]].append(r["ms"])
        used[r["arm"],"both"].append(r["ms"])
    out=E/"results"/tag;out.mkdir(exist_ok=True)
    counts=52 if cfg["pool"]=="scale" else 200
    results=[]
    for a in cfg["arms"]:
        for side in [0,1,"both"]:
            v=used[a,side]
            assert len(v)==counts*(2 if side=="both" else 1)
            med=np.median(v)
            if side=="both":
                assert med==s["timings"][a]["p50"]
            results.append(dict(arm=a,pass_id=side,observed=len(v),p50_ms=float(med),
                                p95_ms=float(np.quantile(v,.95,method="linear"))))
    output(out,"passes",results)
    output(out,"scale",(dict(target=a,**{k:x for k,x in v.items() if k!="frozen"}) for a,v in s["scale"].items()))
    output(out,"payload",(dict(arm=a,resident=s["resident"][a],peak=s["peak"][a],**s["timings"][a])
                             for a in cfg["arms"]))
    record=dict(run=root.name,sha256=sha(root/"summary.json"),source=sha(file),pool=cfg["pool"],
                device=s["health"]["uuid"],qualifications=s["quality_matches"],products=s["products"],
                joint_payload_bytes=s["physical_payload_bytes"],tables={p.name:sha(p) for p in sorted(out.glob("*.csv"))})
    (out/"source.json").write_text(json.dumps(record,indent=2)+"\n")
    print(tag,root.name,len(results),"pass summaries")
