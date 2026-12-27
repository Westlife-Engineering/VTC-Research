"""Archive verification only. No model, scorer, samples, or prediction parsing."""
from collections import Counter, defaultdict
from datetime import datetime
from graphlib import TopologicalSorter
import json
from pathlib import Path
import sys
from urllib.parse import urlparse

from control import E, R, get, sha, digest, lock, occupied, holding, put

BASE=E/"results"
LIMIT="c1a26eeecdaef42ffdce6b258daaa529d05354cc66424e55a4d3743e68fc2fa8"
VALID={"passed","failed","incomplete"}
SIDE = {"banks":"products.json","time_summary":"summary.json",
        "cache_index":"cache_index.json","history_sha":"historical.json","arm_checks":"arm_checks.json",
        "width_banks":"width_banks.json","width_index":"width.json","map_index":"maps.json",
        "row_index":"rows.json","corner_index":"corner.json","corner_banks":"corner_banks.json"}


def local(uri):
    u=urlparse(uri)
    assert u.scheme=="ssh" and u.hostname=="gpu41" and not u.query and not u.fragment
    return Path(u.path)


def trace_manifest(folder, info, anchors):
    """Check source digests against a passed receipt or a named derived table."""
    linked=set()
    def bind(rid, values):
        assert rid in anchors,(folder,rid)
        for k,v in values.items():
            if k in ("source","sha256","details","receipt","review","checks","transfer",
                     "upstream","summary") and isinstance(v,str) and v!=rid:
                assert v in anchors[rid],(folder,rid,k,v)
                linked.add((rid,v))
    if "sources" in info:
        for key,x in info["sources"].items():
            if key=="generator" and folder=="G70":
                assert x==dict(sha256=sha(E/"small_diffuse_tables.py"))
            elif "provenance" in x:
                src=E/key
                assert src.resolve()==src and src.is_relative_to(BASE)
                assert sha(src)==x["sha256"] and sha(src.parent/"source.json")==x["provenance"]
                rid=x["run"]
                if "registry" in x:
                    assert sha(BASE/"runs"/(rid+".json"))==x["registry"]
                bind(rid,{k:v for k,v in x.items() if k!="sha256"})
                linked.add((rid,x["sha256"]))
            else:
                bind(x["source"],x)
    elif folder=="R52":
        for k in ("R40","R52"):
            bind(info[k]["run"],info[k])
    else:
        bind(info.get("run",info.get("source")),info)
    assert linked,folder
    return sorted(linked)


def tables(runs,anchors):
    seen={}
    manifests={}
    bindings={}
    for file in sorted(BASE.glob("*/source.json")):
        info=get(file)
        manifests[file.parent.name]=sha(file)
        bindings[file.parent.name]=trace_manifest(file.parent.name,info,anchors)
        if "table" in info:
            [csv]=list(file.parent.glob("*.csv"))
            values={csv.name:info["table"]}
        else:
            values=info["tables"]
        for name,value in values.items():
            path=file.parent/name
            assert path.resolve()==path and path.parent==file.parent and sha(path)==value,path
            seen[str(path.relative_to(BASE))]=value
    # Five early exports predate the per-folder source manifests.
    early={"coverage":"D01/coverage","products":"D01/products",
           "gap":"D03/summary","gap_products":"D03/products"}
    for name,ref in early.items():
        tag,table=ref.split("/")
        r=runs[tag]
        receipt=R/"runs"/r["run_id"]/"receipt.json"
        assert sha(receipt)==r["acceptance"]["receipt"] and r["status"]=="passed"
        h=get(receipt)["outputs"]["out/"+table+".csv"]["sha256"]
        key="bank/"+name+".csv"
        assert sha(BASE/key)==h
        seen[key]=h
    key="timing_rejections/attempts.csv"
    meta=BASE/"timing_rejections"/"evidence.json"
    proof=get(meta)
    assert sha(BASE/key)==proof["rows"] and len(proof["attempts"])==16
    seen[key]=proof["rows"]
    for file,h in proof["files"].items():
        if file!="health.py":
            assert sha(E/file)==h
    bound=absent=0
    for tag,item in proof["attempts"].items():
        rid=runs[tag]["run_id"]
        assert rid==item["run_id"] and runs[tag]["status"]=="failed" and not item["usable_for_timing"]
        root=R/"runs"/rid
        queue=R/"queue"/(tag+".json")
        assert get(queue)["code"]["health.py"]==proof["files"]["health.py"]
        alt={"queue":queue,"public_register":BASE/"runs"/(rid+".json")}
        for loc,h in item["hashes"].items():
            p=alt.get(loc,root/loc)
            assert p.resolve()==p and (p.is_relative_to(root) or loc in alt)
            if h is None:
                assert loc=="attempt-001/shard-00/timings.jsonl" and not p.exists()
                absent+=1
                continue
            assert sha(p)==h,p
            bound+=1
    assert set(seen)=={str(p.relative_to(BASE)) for p in BASE.glob("*/*.csv")}
    return dict(manifests=len(manifests),exports=len(seen),sources_sha256=digest(manifests),
                source_links=sum(map(len,bindings.values())),link_sha256=digest(bindings),
                early_exports=len(early)+1,refused_hashes=bound,no_measured_file=absent,refused_manifest=sha(meta),
                exports_sha256=digest(seen))


def figures():
    """Verify archived rendered artifacts against source CSVs, registries and code."""
    folder=BASE/"figures"
    report={}
    assert {p.stem for p in folder.glob("*.json")}=={p.stem for p in folder.glob("*.svg")}
    for p in sorted(folder.glob("*.json")):
        record=get(p)
        graphic=p.with_suffix(".svg")
        assert sha(graphic)==record["figure"],graphic
        command=record["command"].split()
        assert len(command)==4 and command[-1]==p.stem
        assert command[2] in ("latency_plot.py","baseline_plot.py","rank_plot.py","timing_plots.py","propagation_plot.py","capacity_plot.py","geometry_plot.py","allocation_plot.py","intervention_plot.py","packed_plot.py","depth_time_plot.py","ordinal_plot.py","packed_swap_plot.py")
        if command[2]=="intervention_plot.py":
            assert record["dependencies"]=={k:sha(E/k) for k in ("frontier.py","detector_frontier.py")},p
        if command[2] in ("packed_plot.py","depth_time_plot.py","ordinal_plot.py","packed_swap_plot.py"):
            dependencies=("intervention_plot.py","frontier.py","detector_frontier.py")
            if command[2]=="packed_plot.py":
                dependencies+=("packed_plan.py",)
            assert record["dependencies"]=={k:sha(E/k) for k in dependencies},p
        if command[2]=="timing_plots.py":
            dependencies=("latency_plot.py","frontier.py","detector_frontier.py","mask_plan.py")
            assert record["dependencies"]=={k:sha(E/k) for k in dependencies},p
        assert sha(E/command[2])==record["script"],p
        for name,source in record["source"].items():
            item=E/name
            assert item.is_relative_to(BASE) and item.resolve()==item
            assert sha(item)==source["sha256"] and sha(item.parent/"source.json")==source["provenance"]
            run=get(BASE/"runs"/(source["run"]+".json"))
            assert run["phase"]==item.parent.name and run["status"]=="passed"
        report[p.stem]=dict(source=sha(p),figure=record["figure"])
    return report


def bound_status(missing, releases, late):
    """An observed lease release can bound an end, never replace an exit code."""
    unbounded=Counter(missing)-Counter({n:b["workers"] for n,b in releases.items()})
    if late:
        label="observed_late"
    elif unbounded:
        label="unknown"
    elif missing:
        label="within_limit_with_release_bounds"
    else:
        label="within_limit"
    return dict(status=label,unbounded=dict(unbounded),
                gpu_hours_basis="lower_bound" if missing else "logged")


def validate_cards(snapshot,watcher):
    from control import FLOOR,SESSION
    assert snapshot["verified"] and snapshot["watcher"] is watcher
    assert snapshot["session"]==SESSION and snapshot["supervisor"]>0
    cards=snapshot["cards"]
    assert [c["index"] for c in cards]==list(range(8))
    assert len({c["uuid"] for c in cards})==8
    for c in cards:
        if c["status"]=="holding":
            assert c["worker"] and len(c["measure"])==1
        else:
            assert c["status"] in ("worker_waiting","supervisor_waiting")
            assert c["poll_pid"] and c["others"]>0 and not c["measure"]
    free=min(d["projected"] for d in snapshot["disks"].values())
    assert free>=FLOOR
    return [c["status"] for c in cards]


def terminal_receipt(meta,runs):
    """Bind the recorded handover, admission fence and independent final card checks."""
    from holder_check import status
    from journal import live
    stop=R/"state/stop"
    fence=get(stop)
    marker=R/"provenance/research-closed.json"
    assert get(marker)==dict(stop=sha(stop),**fence)
    assert get(R/"state/finish-watcher")["stop"]==sha(stop)
    assert fence["deadline_sha256"]==LIMIT and fence["sealed"] and not (R/"state/opened-B.json").exists()
    jobs=live()
    studies={p.stem:get(p)["status"] for p in (R/"analyses").glob("*.json")}
    assert fence["states"]==digest([jobs,studies])
    last=fence["last_gpu"]
    rid=runs[last]["run_id"]
    assert get(R/"state/active.json")["run_id"]==rid and jobs[last]=="verified"
    root=R/"runs"/rid
    logs=R/"logs/events.jsonl"
    events=[json.loads(s) for s in logs.read_text().splitlines()]
    mark,=[i for i,row in enumerate(events) if row["event"]=="research-end"]
    assert events[mark]["last_gpu"]==last
    assert events[-1]["event"]=="watch-end" and len(events)>mark+1
    assert not any(r["event"] in ("watch-start","launch","frozen") for r in events[mark+1:])
    i,=[i for i,row in enumerate(events) if row["event"]=="return-to-agent" and row.get("run")==rid]
    assert i<mark and not any(r["event"]=="launch" for r in events[i:])
    returned=next(r for r in reversed(events[:i]) if r["event"]=="handover")
    assert returned["action"]=="start" and returned["status"]=="holding"
    end=max(datetime.fromisoformat(w["end"]) for w in get(root/"state.json")["workers"])
    assert end.isoformat()==meta["last_known_worker_end"]
    restart=datetime.fromisoformat(returned["utc"])
    assert end<=restart<=datetime.fromisoformat(fence["utc"])
    snapshots={}
    for name,watch in (("last-gpu",True),("at-stop",True),("closed",False)):
        evidence=R/"provenance"/("cards-"+name+".json")
        s=get(evidence)
        if name=="at-stop":
            assert sha(evidence)==fence["cards"]
        assert datetime.fromisoformat(s["utc"])>=restart
        snapshots[name]=dict(sha256=sha(evidence),utc=s["utc"],cards=validate_cards(s,watch))
    current=status()
    return dict(last=last,worker_end=end.isoformat(),holder_ack=returned["utc"],
                ack_seconds=(restart-end).total_seconds(),stop_utc=fence["utc"],watch_end=events[-1]["utc"],
                events_sha256=sha(logs),last_cards=snapshots,terminal_cards=validate_cards(current,False),
                checked=current["utc"],stop_sha256=sha(stop),marker_sha256=sha(marker),
                verification_sha256=sha(E/"holder_check.py"))


def _check(final=False):
    deadline=R/"state/deadline.json"
    assert sha(deadline)==LIMIT
    cap=datetime.fromisoformat(get(deadline)["deadline_utc"].replace("Z","+00:00"))
    opened=R/"state/opened-B.json"
    closed=R/"state/closed-B.json"
    assert not opened.exists() or closed.is_file()
    if final:
        assert (R/"state/stop").is_file() and holding()
        assert not any(occupied(k) for k in ("scheduler","watcher","workers"))
    run_ids={}
    hashes={}
    for f in sorted((BASE/"runs").glob("*.json")):
        r=get(f)
        name,rid=r["phase"],r["run_id"]
        assert rid==f.stem and name not in run_ids and rid not in hashes
        assert r["experiment_id"]=="E003" and r["status"] in VALID
        assert datetime.strptime(rid[:16],"%Y%m%dT%H%M%SZ").replace(tzinfo=cap.tzinfo)<cap
        hashes[rid]=sha(f)
        run_ids[name]=r
    links={r["run_id"]:r["parent_run_ids"] for r in run_ids.values()}
    assert set(TopologicalSorter(links).static_order())==set(hashes)
    if final:
        assert set(run_ids)=={"R00cpu"}|{p.stem for folder in ("queue","analyses")
                                         for p in (R/folder).glob("*.json")}
        assert set(hashes)=={p.name for p in (R/"runs").iterdir() if p.is_dir()}
    count=Counter()
    size=Counter()
    details=defaultdict(Counter)
    hours=Counter()
    meta={}
    late=[]
    missing_end=[]
    release_bounds={}
    pinned={}
    anchors={}
    workers=0
    end_times=[]
    sealed=[]
    def verify(p,h,group,length=None):
        assert p.is_relative_to(R) and p.resolve()==p and p.is_file(),p
        n=p.stat().st_size
        assert length is None or n==length,p
        if final or n<1048576:
            assert sha(p)==h,p
        count[group]+=1
        size[group]+=n
    for name,r in run_ids.items():
        rid=r["run_id"]
        state=r["status"]
        details[r["kind"]][state]+=1
        hours[state]+=r["gpu_hours"]
        root=R/"runs"/rid
        assert root==local(r["artifact_uri"]) and get(root/"register.json")==r
        acceptance=r["acceptance"]
        # An opened holdout remains sealed. Inspect only its registered lifecycle.
        holdout=bool(set(r["split"])&{"B","latency_B"}) or name in {
            "CB01q","CB01t","CB01tr","SCB01","SCB01r"}
        if holdout:
            assert opened.is_file() and closed.is_file()
            sealed.append(name)
        for it in r.get("evidence",[]):
            assert it["state"]=="available" and it["retention"]=="key"
            p=local(it["uri"])
            assert p.is_relative_to(root)
            if not holdout:
                verify(p,it["sha256"],"registered",it["size_bytes"])
        if state=="passed" and not holdout:
            anchors[rid]={v for v in acceptance.values() if isinstance(v,str) and len(v)==64}
            anchors[rid].update(it["sha256"] for it in r.get("evidence",[]))
        if name=="R00cpu":
            assert [get(root/"frozen.json")["parent"]]==r["parent_run_ids"]
            assert digest(get(root/"frozen.json"))==r["config_hash"]
            assert local(r["snapshot_uri"])==root/"sources.tar.gz"
            verify(root/"sources.tar.gz",r["working_tree_hash"],"certification")
            verify(root/"results.jsonl",acceptance["result_hash"],"certification")
            verify(root/"review.json",acceptance["review_sha"],"certification")
            verify(R/"bank/certified.json",acceptance["review_sha"],"certification")
            for prod,h in get(R/"bank/certified.json")["products"].items():
                verify(R/"bank"/prod/"normal.npy",h,"support")
            continue
        study=(root/"receipt.json").is_file()
        if not holdout:
            archive=root/"sources.tar.gz"
            assert local(r["snapshot_uri"])==archive
            verify(archive,r["working_tree_hash"],"sources")
            frozen=get(root/("study.json" if study else "frozen.json"))
            config=E/"configs"/(name+".json")
            assert get(config)==frozen["config"],name
            frozen_hash=(digest([frozen[k] for k in ("config","samples","code","receipts")])
                         if study else digest(frozen["config"]))
            assert r["config_hash"]==frozen_hash,name
            assert frozen["parents" if study else "parent_run_ids"]==r["parent_run_ids"],name
            pinned[name]=sha(config)
        if study:
            index=get(R/"analyses"/(name+".json"))
            assert index["run_id"]==rid and index["status"]==state
            assert sha(root/"receipt.json")==index["receipt"]==acceptance["receipt"]
            proof=get(root/"receipt.json")
            assert proof["status"]==state and proof["config_hash"]==r["config_hash"]
            if not holdout:
                for k,v in proof["outputs"].items():
                    verify(root/k,v["sha256"],"analysis",v["bytes"])
                    if state=="passed":
                        anchors[rid].add(v["sha256"])
            if datetime.fromisoformat(proof["utc"])>cap:
                late.append(name)
            continue
        assert get(root/"frozen.json")==get(R/"queue"/(name+".json"))
        status=get(root/"state.json")
        assert status["status"]==("verified" if state=="passed" else state)
        if "worker_release_bound" in status:
            # Process termination cannot be inferred from the last output. A later
            # observation under the exclusive worker lease only gives an upper bound.
            assert state=="incomplete" and all(w.get("rc") is None for w in status["workers"])
            bound=status["worker_release_bound"]
            witness=R/"provenance"/(name+"-orphan-end.json")
            verify(witness,bound["sha256"],"orphan_bounds")
            obs=get(witness)
            assert obs["active"]["run_id"]==rid and obs["utc"]==bound["utc"] and obs["holding"]
            assert obs["launch"]==[sha(x) for x in sorted(root.glob("attempt-*/shard-*/launch.json"))]
            assert all(w["pid"] not in g["pids"] for w in status["workers"] for g in obs["gpus"])
            for rel,h in bound["receipts"].items():
                receipt=root/rel
                verify(receipt,h,"incomplete_receipts")
                for loc,v in get(receipt)["files"].items():
                    verify(Path(loc),v["sha256"],"incomplete_outputs",v["bytes"])
            if datetime.fromisoformat(obs["utc"])>cap:
                late.append(name)
            release_bounds[name]=dict(utc=obs["utc"],workers=len(status["workers"]),
                                      receipts=len(bound["receipts"]),sha256=bound["sha256"])
        for task in status["workers"]:
            workers+=1
            if not task.get("end"):
                missing_end.append(name)
                continue
            t=datetime.fromisoformat(task["end"])
            end_times.append(t)
            if t>cap:
                late.append(name)
        if state!="passed":
            continue
        assert sha(root/"review.json")==status["receipt"]
        audit=root/"audit_files.json"
        assert sha(audit)==acceptance["files_hash"]
        if holdout:
            continue
        for field,file in SIDE.items():
            if acceptance.get(field):
                verify(root/file,acceptance[field],"gpu_summary")
        for k,h in get(audit).items():
            p=root/k
            verify(p,h,"gpu_logs")
            if p.name!="done.json":
                continue
            info=get(p)
            assert info["run_id"]==rid
            if datetime.fromisoformat(info["utc"])>cap:
                late.append(name)
            for loc,v in info["files"].items():
                path=Path(loc)
                verify(path,v["sha256"],"gpu_outputs",v["bytes"])
                anchors[rid].add(v["sha256"])
                if path.name=="verified.json" and name=="R00a1":
                    for item,b in get(path)["files"].items():
                        verify(path.parent/item,b["sha"],"support",b["size"])
    meta.update(configs=len(pinned),configs_sha256=digest(pinned),
                deadline=LIMIT,registered=len(hashes),parents=sum(map(len,links.values())),
                by_kind=details,by_outcome=sum(details.values(),Counter()),gpu_hours=hours,
                gpu_total=sum(hours.values()),failed_or_incomplete=[a for a,r in run_ids.items()
                    if r["status"]!="passed"],run_records_sha256=digest(hashes),
                files=count,bytes=size,table_audit=tables(run_ids,anchors),figures=figures(),sealed_metadata_only=sealed,
                completion_after_deadline=sorted(set(late)),code=sha(Path(__file__)),
                gpu_workers=workers,missing_worker_end=sorted(missing_end),worker_release_bounds=release_bounds,
                time_evidence=bound_status(missing_end,release_bounds,late),
                last_known_worker_end=max(end_times).isoformat() if end_times else None,
                mode="all_hashes_except_sealed" if final else "preview_size_and_hash_below_1MiB")
    if final:
        import run_index
        meta["handover"]=terminal_receipt(meta,run_ids)
        meta["registry"]=run_index.check(run_index.render())
        assert meta["registry"]["rows"]==len(hashes)
        meta["registry"]["code"]=sha(E/"run_index.py")
        page=get(BASE/"explorer.json")
        for name,h in page["source"].items():
            assert sha(BASE/name)==h
        assert sha(BASE/"explorer.html")==page["sha256"]
        assert page["template"]==sha(E/"evidence_view.html.in") and page["script"]==sha(E/"evidence_browser.py")
        meta.update(explorer=page["sha256"],snapshot=page["snapshot"])
    return meta


def check(final=False):
    # A fresh exclusive probe on a different descriptor would see our own lock.
    # Acquire exclusivity once, through publication of the terminal receipt.
    if not __debug__:
        raise RuntimeError("audit requires Python assertions")
    with lock("timing",shared=not final):
        report=_check(final)
        if final:
            put(BASE/"closure.json",report,new=True)
        return report


if __name__=="__main__":
    assert sys.argv[1:] in (["preview"],["close"])
    print(json.dumps(check(sys.argv[1]=="close"),ensure_ascii=False,sort_keys=True,indent=2))
