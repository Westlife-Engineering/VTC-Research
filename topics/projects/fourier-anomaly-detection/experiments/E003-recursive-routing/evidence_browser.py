"""Publish an offline, development-only view of a specific E003 frontier snapshot."""
from __future__ import annotations

import csv
from collections import defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
import sys

HOME=Path(__file__).resolve().parent
BASE=HOME/"results"
TEMPLATE=HOME/"evidence_view.html.in"
DEN=(506,842,674,60,629,236)
FIELDS=[s+"_"+m+"_hits" for s in ("VisA","MVTec") for m in ("tiny_recall","recall","fpr")]
LIMIT=(218,431,26,43,427,7)


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def get(file):
    return json.loads(file.read_text())


def data(name):
    assert re.fullmatch("GL[0-9]+",name)
    base=BASE/name
    log=get(base/"source.json")
    proof={str((base/"source.json").relative_to(BASE)):sha(base/"source.json")}
    def rows(folder,table):
        root=BASE/folder
        f=root/(table+".csv")
        assert sha(f)==get(root/"source.json")["tables"][f.name]
        proof[str(f.relative_to(BASE))]=sha(f)
        with f.open(newline="") as stream:
            return list(csv.DictReader(stream))
    def unique(rr):
        by={r["arm"]:r for r in rr}
        assert len(by)==len(rr)
        return by
    def num(s):
        if s in (None,""):
            return None
        v=float(s)
        return int(v) if int(v)==v else round(v,5)
    def guard(x):
        return all(a<=b if i%3==2 else a>=b for i,(a,b) in enumerate(zip(x,LIMIT,strict=True)))
    binary=unique(rows(name,"binary"))
    methods=unique(rows(name,"inventory"))
    candidates=unique(rows(name,"candidates"))
    timings=rows(name,"measured")
    dates=sorted(log["timing"])
    q={}
    for arm,r in methods.items():
        hit=[int(r[k]) for k in FIELDS]
        assert all(0<=v<=n for v,n in zip(hit,DEN,strict=True)) and guard(hit)==bool(int(r["p61_guard"]))
        tag=r["scope"]
        assert (tag=="independent_binary_replay")==bool(arm in binary)
        src=r["exports"].split("|")
        assert all(re.fullmatch("[A-Za-z0-9_-]+",z) and (BASE/z/"quality.csv").is_file() for z in src)
        q[arm]=dict(n=hit,src=src,scope={"independent_binary_replay":"BINARY",
                    "language":"LM","dataset_bracket":"COST"}[tag],front=int(r["quality_front"]),
                    p=int(r["p61_guard"]),lm=num(r.get("language_front")))
        if arm in binary:
            z=binary[arm]
            q[arm]["resource"]=[num(z.get(k)) for k in ("all_paths_B32","all_paths_retrieval_MAC32",
                "h_real","branches","mandatory_lm_calls_A","min_blocks","max_blocks")]
    cost={}
    for a,r in candidates.items():
        target=r["quality_id"]
        if not target:
            assert a=="resize532"
            continue
        assert target in q
        assert all(int(r[k])==v for k,v in zip(FIELDS,q[target]["n"],strict=True))
        cost[a]=dict(id=target,resource=[num(r.get(k)) for k in ("bank_features_B32","retrieval_MAC32",
                    "h_real","branches","lm_layer_rows","vision_layer_rows","k")],
                    path=r["path"],layout=r.get("layout") or "",schedule=r.get("schedule_A") or "",
                    visual=r.get("lm_visual_schedule") or "",rewind=num(r.get("rewind_layers")),
                    local=num(r.get("vision_local_QK_AV_MAC")),projection=num(r.get("projected_rows")))
        q[target].setdefault("devices",[]).append(a)
    measurements={}
    for tag in dates:
        assert tag in {"TA01","TA03","TA05","TA07"}
        methods0=unique([r for r in timings if r["timing_run"]==tag])
        scores=unique([r for r in rows("S"+tag,"time") if r["dataset"]=="mixed"])
        ratios=unique([dict(r,arm=r["candidate"]) for r in rows("S"+tag,"ratios")
                       if r["dataset"]=="mixed" and r["reference"]=="Full" and r["candidate"]!="Full"])
        assert set(methods0)==set(scores)==set(ratios)|{"Full"}
        live={}
        for a,r in methods0.items():
            identity=cost[a]["id"]
            assert identity==r["quality_id"]
            assert [int(r[k]) for k in FIELDS]==q[identity]["n"]
            assert all(isclose(float(r[k+"_ms"]),float(scores[a][k+"_point"]),rel_tol=1e-6)
                       for k in ("p50","p95"))
            x=[num(r[k]) for k in ("p50_ms","p95_ms","transfer_mean","resident_all_products","peak_gpu")]
            both=int(r["passes_full_time"])
            assert both==(x[0]<=.9*float(scores["Full"]["p50_point"]) and x[1]<=1.05*float(scores["Full"]["p95_point"]))
            z=ratios.get(a)
            ci=[float(z[k+"_"+t]) for k in ("p50","p95") for t in ("point","lo","hi")] if z else None
            live[a]=dict(id=identity,m=x,front=int(r["a_front"]),speed=both,ci=ci)
            assert int(scores[a]["observations"])==400 and int(scores[a]["images"])==200
        assert sum(z["front"] for z in live.values())==log["timing"][tag]["a_front"]
        assert sum(z["speed"]*q[z["id"]]["p"] for z in live.values())==log["timing"][tag]["passes_time_and_P"]
        measurements[tag]=live
    assert len(q)==log["counts"]["all"]["arms"] and len(binary)==log["counts"]["binary"]["arms"]
    assert len(timings)==sum(map(len,measurements.values()))
    # Mechanism trials have their own paired comparators. Never combine their
    # relative times, qualify candidates or borrow predictions across settings.
    probes={}
    for tag,narms,npairs in (("TA10",18,34),("TA11",6,9),("TA12",7,10)):
        ev="D"+tag+"e"
        if not (BASE/ev/"source.json").is_file():
            continue
        def source(folder):
            f=BASE/folder/"source.json"
            proof[str(f.relative_to(BASE))]=sha(f)
            return get(f)
        def registered(sid,phase):
            file=BASE/"runs"/(sid+".json")
            rec=get(file)
            assert rec["status"]=="passed" and rec["phase"]==phase and rec["run_id"]==sid
            proof[str(file.relative_to(BASE))]=sha(file)
            return rec
        ts=source(tag)
        event=source(ev)
        run=ts["run"]
        clock=registered(run,tag)
        match=event["sources"][ev+"/pairs.csv"]["source"]
        assert run in registered(match,ev)["parent_run_ids"]
        assert match==event["sources"][ev+"/arms.csv"]["source"]
        header,=rows(ev,"overview")
        assert (header["run"],header["device"])==(run,ts["device"])
        assert ts["pool"]=="latency_A" and int(header["measurements"])==400*narms
        assert ts["qualifications"]==int(header["quality_matches"])==narms*200
        timings0=unique([r for r in rows(tag,"passes") if r["pass_id"]=="both"])
        payload=unique(rows(tag,"payload"))
        arms=unique([r for r in rows(ev,"arms") if r["dataset"]=="mixed" and r["direction"]=="both" and r["condition"]=="all"])
        assert len(arms)==narms and set(arms)==set(timings0)==set(payload)
        pane={}
        points={}
        for a,r in arms.items():
            shape=a.split("__",1)[1] if a.startswith(("bounds__","reuse__")) else a
            identity=cost[shape]["id"]
            assert identity in q and q[identity]["scope"]=="LM"
            if a.startswith("packed__") or a.startswith("z139_"):
                assert identity==a
                parent="S138" if a.startswith("packed__") else "S139"
                assert parent in q[a]["src"]
                qmeta=source(parent)
                rec=registered(qmeta.get("run",qmeta.get("source")),parent)
                expected="R138" if parent=="S138" else "R139"
                shared=set(rec["parent_run_ids"]) & set(clock["parent_run_ids"])
                assert any(get(BASE/"runs"/(key+".json"))["phase"]==expected for key in shared)
            assert int(r["requests"])==int(timings0[a]["observed"])==int(payload[a]["observed"])==400
            pair=[float(r[k+"_ms"]) for k in ("p50","p95")]
            assert all(isclose(v,float(timings0[a][k+"_ms"]),rel_tol=2e-6)
                       for v,k in zip(pair,("p50","p95"),strict=True))
            pane[a]=dict(id=identity,t=pair,warning=int(r["flagged"]),
                         bytes=[num(payload[a][k]) for k in ("transfer_mean","resident","peak")])
            points[a]=tuple(u*(-1 if i%3==2 else 1) for i,u in enumerate(q[identity]["n"]))+tuple(-v for v in pair)
        assert sum(v["warning"] for v in pane.values())==int(header["flagged"])
        for a,p0 in points.items():
            pane[a]["front"]=not any(v!=p0 and all(x>=y for x,y in zip(v,p0,strict=True)) for v in points.values())
        pairs={}
        for r in rows(ev,"pairs"):
            if r.get("dataset","mixed")!="mixed":
                continue
            a,b,k=r["candidate"],r["reference"],r["filter"]
            key=a,b
            assert a in arms and b in arms and a!=b and k not in pairs.setdefault(key,{})
            total=int(r["observations"])
            assert total+int(r["removed"])==400 and int(r["forward"])+int(r["reverse"])==total
            values=[None if not r["ratio_"+m+"_"+w] else float(r["ratio_"+m+"_"+w])
                    for m in ("p50","p95") for w in ("point","lo","hi")]
            if k=="all":
                assert total==400 and int(r["images"])==200
                for i,m in enumerate(("p50","p95")):
                    assert int(r["ratio_"+m+"_valid"])==2000
                    assert isclose(values[3*i],pane[a]["t"][i]/pane[b]["t"][i],rel_tol=1e-6)
            pairs[key][k]=[total,*values]
        assert len(pairs)==npairs and all(set(w)=={"all","pass_clean","image_clean"} for w in pairs.values())
        probes[tag]=dict(arms=pane,events=ev,warnings=int(header["flagged"]),pairs=[[a,b,v] for (a,b),v in pairs.items()])
    return dict(name=name,den=DEN,guard=LIMIT,cohorts=measurements,score=q,paths=cost,probes=probes),proof


def build(name):
    page=TEMPLATE.read_text()
    db,proof=data(name)
    blob=json.dumps(db,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    assert page.count("@@STATE@@")==1 and "</script" not in blob
    result=BASE/"explorer.html"
    payload=page.replace("@@STATE@@",blob).replace("@@GL@@",name)
    assert "@@" not in payload
    result.write_text(payload)
    stamp=dict(snapshot=name,source=proof,script=sha(Path(__file__)),template=sha(TEMPLATE),sha256=sha(result),
               command='"$PY" -B evidence_browser.py '+name)
    (BASE/"explorer.json").write_text(json.dumps(stamp,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print(result.relative_to(HOME),len(db["score"]),result.stat().st_size,stamp["sha256"])


if __name__=="__main__":
    from control import lock
    with lock("timing",shared=True):
        build(sys.argv[1])
