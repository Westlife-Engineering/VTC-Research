"""Read-only verification of GPU jobs, timings, snapshots and ownership transitions.

Units are observed worker wall seconds, including model loading. They are not
latency or speedup claims. Per-job answer counts include cached records.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from .config import digest
from .runlog import write_json


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat(timespec="milliseconds")


def intervals(periods):
    """Ordered span, busy union and gap seconds. Avoid double counting concurrent runs."""
    if not periods:
        raise ValueError("no job")
    start=last=min(t for t,_ in periods)
    busy=0.
    for t,u in sorted(periods):
        assert t<=u
        busy+=max(0.,u-max(last,t))
        last=max(last,u)
    return dict(first=utc(start),last=utc(last),elapsed_s=last-start,busy_s=busy,
                uncovered_s=last-start-busy)


def table(path,rows):
    assert rows
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for z in rows for k in z)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verify_source(root,name,job_spec):
    folder=root/"provenance"/name
    meta=read(folder/"source.json")
    assert digest(folder/"source.json")==job_spec["source_hash"]
    assert digest(folder/"source.tar.gz")==meta["tar_sha256"]
    with tarfile.open(folder/"source.tar.gz","r:gz") as f:
        assert sorted(f.getnames())==sorted(meta["files"])
        for m in f:
            assert m.isfile() and sha256(f.extractfile(m).read()).hexdigest()==meta["files"][m.name]
    assert job_spec["plan"]==meta["files"]["PLAN.md"]==digest(root/"provenance/PLAN.md")
    return meta


def check_worker(root,stage,job,dispatch):
    run=Path(job["run"])
    name=job["name"]
    assert run.resolve()==root/"work"/stage/name
    assert digest(run/"pairs.json")==job["pairs_sha256"]
    assert len(set(read(run/"pairs.json")))==len(read(run/"pairs.json"))==job["n"]
    src=Path(job["cmd"][job["cmd"].index("--source")+1])
    assert digest(src/"data/MANIFEST.sha256")==job["data_sha256"]
    latest=run/"logs/latest.json"
    if not latest.exists():
        assert not any((run/"answers").glob("*.jsonl"))
        return None
    meta=read(latest)
    rec=run/"logs"/(meta["attempt"]+".json")
    assert read(rec)==meta and meta["name"]==name and meta["stage"]==stage
    assert list((run/"logs").glob("*Z.json"))==[rec]
    assert meta["argv"][-len(job["cmd"]):]==job["cmd"]
    log=Path(meta["log"])
    assert log.resolve()==run/"logs"/(meta["attempt"]+".log")
    triggers=[d for d in dispatch if d.get("name")==name and d["event"] in ("start","end")]
    starts=[d for d in triggers if d["event"]=="start"]
    ends=[d for d in triggers if d["event"]=="end"]
    assert len(starts)==len(ends)==1
    assert starts[0]["attempt"]==meta["attempt"] and starts[0]["uuid"]==meta["uuid"]
    assert ends[0]["passed"]==meta["passed"] and meta["gpu"]==starts[0]["card"]==ends[0]["card"]
    assert 0<=meta["gpu"]<8
    if meta["passed"]:
        assert meta["seen"] and meta["peak_mib"]>=10000 and meta["code"]==0
    timing=run/"logs/timing.jsonl"
    measured=lines(timing)[-1] if timing.is_file() else {}
    if meta["passed"]:
        assert measured["event"]=="end" and measured["status"]=="passed"
    outputs=sorted((run/"answers").glob("*.jsonl"))
    rows=sum(sum(1 for _ in v.open("rb")) for v in outputs)
    return dict(run=root.name,stage=stage,job=name,gpu=meta["gpu"],uuid=meta["uuid"],attempt=meta["attempt"],
        start=meta["start"],end=meta["end"],worker_s=round(meta["end"]-meta["start"],6),
        peak_sampled_mib=meta["peak_mib"],peak_allocated_mib=measured.get("peak_alloc_mib"),
        samples=meta["samples"],module=job["cmd"][0],pairs=job["n"],passed=int(meta["passed"]),
        process_exit=meta["code"],answer_rows=rows,worker_record=rec.relative_to(root).as_posix(),
        record_sha256=digest(rec),log_sha256=digest(log),timing_sha256=digest(timing) if timing.is_file() else "",
        output_sha256=" ".join(v.name+"="+digest(v) for v in outputs),pair_sha256=job["pairs_sha256"],
        data_sha256=job["data_sha256"],counts=json.dumps(measured.get("counts",{}),sort_keys=True,separators=(",",":")))


def stage_rows(root,stages=None):
    jobs,waves=[],[]
    for qpath in sorted((root/"config").glob("*.queue.json")):
        queue=read(qpath)
        name=queue["stage"]
        if stages and name not in stages:
            continue
        assert queue["run"]==str(root) and name==qpath.name[:-11]
        snap=verify_source(root,name,queue)
        log=root/"logs"/(name+"-dispatch.log")
        events=[json.loads(x) for x in log.open() if x.startswith("{")] if log.exists() else []
        workers=[a for j in queue["jobs"] if (a:=check_worker(root,name,j,events))]
        wave=dict(run=root.name,stage=name,queued=len(queue["jobs"]),workers=len(workers),
                  source_sha256=queue["source_hash"],archive_sha256=snap["tar_sha256"],
                  queue_sha256=digest(qpath),dispatch_sha256=digest(log) if log.exists() else "")
        if not workers:
            assert not events
            waves.append(dict(wave,outcome="preflight-stop" if log.exists() else "superseded"))
            continue
        assert events[0]["event"]=="wave" and events[-1]["event"]=="wave-end"
        # A protected pause may land while an acquired card is clearing memory.
        # Count attempted workers only, but verify every lease and every unstarted ID.
        jobs_expected = {j["name"] for j in queue["jobs"]}
        launched = {j["job"] for j in workers}
        assert len(jobs_expected)==len(queue["jobs"]) and len(launched)==len(workers)
        assert sorted(j["name"] for j in events if j["event"]=="start")==sorted(launched)
        assert sorted(j["name"] for j in events if j["event"]=="end")==sorted(launched)
        complete = {j["job"] for j in workers if j["passed"]}
        assert sorted(events[-1]["missing"])==sorted(jobs_expected-complete)
        paused = launched != jobs_expected
        if paused:
            stop = read(root/"logs"/(name+"-pause.json"))
            assert stop["stage"]==name and stop["dispatch"]==digest(log)
            assert sorted(stop["unstarted"])==sorted(jobs_expected-launched) and stop["reason"]
            assert stop["errors"]==events[-1]["errors"]
            assert all(s=="live preflight failed" for s in stop["errors"])
        else:
            assert not events[-1]["errors"]
        leases={}
        exit_to_free = events[-2]["event"]=="verified-release"
        if exit_to_free:
            assert name in ("spacing01","spacing01b") and not paused and not events[-1]["missing"]
            assert set(queue["cards"])==set(range(8))
            assert set(complete)==jobs_expected and len(complete)==32
            assert all(job["cmd"][0]=="e002.inc_spacing" for job in queue["jobs"])
        released=set()
        recovery={}
        previous={}
        for z in events:
            if z["event"]=="acquired":
                assert z["card"] not in leases and z["card"] in queue["cards"]
                leases[z["card"]]=z["uuid"]
                previous[z["card"]]=z["benchmark_pid"]
            if z["event"]=="restore-unverified":
                # Successful worker, controller exited on five rapid handovers.
                # Recovery still requires the same UUID, new live controller,
                # per-card and final proofs, and a separate full eight-card audit.
                j=z["card"]
                assert name=="decodepath02" and j in (0,1) and j not in recovery and leases[j]==z["uuid"]
                archived=root/f"logs/decodepath02-gpu{j}-resolved.json"
                mark=root/f"logs/decodepath02-gpu{j}.giveup"
                assert mark.is_file() and mark.stat().st_size==0
                doc=read(archived)
                assert doc["card"]==j and doc["pid"]==previous[j] and doc["uuid"]==leases[j]
                full=read(root/"logs/holds-all-1798574642253604713.json")
                assert full["complete"] and set(map(int,full["cards"]))==set(range(8))
                recovery[j]=full["cards"][str(j)]
                assert recovery[j]["controller"]!=previous[j] and recovery[j]["uuid"]==leases[j]
                released.add(j)
            if z["event"]=="start":
                assert leases[z["card"]]==z["uuid"] and z["card"] not in released
            if z["event"]=="released":
                card=z["card"]
                assert exit_to_free and card not in released and leases[card]==z["uuid"]
                assert previous[card]==z["controller"]
                released.add(card)
            if z["event"]=="verified-release":
                assert z==events[-2] and exit_to_free and released==set(range(8))
                handoff=read(root/"logs/release-scope.json")
                proof=read(root/"logs/released-final.json")
                assert handoff["stage"]==proof["stage"]==name and proof["root"]==str(root)==handoff["root"]
                assert z["tag"]==proof["tag"]==handoff["tag"]=="released-final" and z["complete"] and proof["complete"]
                assert z["cards"]==proof["cards"] and len(z["cards"])==len(handoff["cards"])==8
                for label,row in z["cards"].items():
                    k=int(label)
                    assert all(row[a]==b for a,b in handoff["cards"][label].items())
                    assert leases.pop(k)==row["uuid"] and previous[k]==row["controller"]
                    assert row["account"]=="zengzx" and not row["hold"] and row["own_workers"]==0
                    assert set(row["workers"])=={e["pid"] for e in map(
                        lambda j:read(root/j["worker_record"]),workers) if e["gpu"]==k}
                    released.remove(k)
            if z["event"]=="restored":
                assert not exit_to_free and leases[z["card"]]==z["uuid"]
                released.add(z["card"])
            if z["event"]=="verified-holds":
                proof=read(root/"logs"/("holds-"+z["tag"]+".json"))
                assert z["complete"] and z["cards"]==proof["cards"] and set(map(int,z["cards"]))==set(z["requested"])
                for k,app in z["cards"].items():
                    assert app["account"]=="zengzx" and app["mib"]>=12000 and app["pid"]>0
                    if len(z["requested"])==1 and int(k) in released:
                        if int(k) in recovery:
                            assert all(recovery[int(k)][field]==app[field] for field in
                                       ("uuid","controller","controller_start","pid","started"))
                        assert leases.pop(int(k))==app["uuid"]
                        released.remove(int(k))
        assert not leases and not released
        if name=="decodepath02":
            assert set(recovery)=={0,1}
            wave["restoration"]="controller exit, restored by supervisor and verified"
        else:
            wave["restoration"]="released and verified" if exit_to_free else "verified"
        final=events[-2]
        acquired = {z["card"] for z in events if z["event"]=="acquired"}
        assert final["event"]==("verified-release" if exit_to_free else "verified-holds")
        assert set(final["requested"])==acquired
        assert {j["gpu"] for j in workers}<=acquired
        if not paused:
            assert {j["gpu"] for j in workers}==acquired
        active=[(j["start"],j["end"]) for j in workers]
        span=intervals(active)
        wave.update(outcome="partial" if events[-1]["missing"] else "passed",
                    passed=sum(j["passed"] for j in workers),cards=" ".join(map(str,final["requested"])),
                    wall_s=events[-1]["seconds"],gpu_h=sum(j["worker_s"] for j in workers)/3600,
                    failed_gpu_h=sum(j["worker_s"] for j in workers if not j["passed"])/3600,
                    answer_rows_passed=sum(j["answer_rows"]*j["passed"] for j in workers),
                    holds=final["tag"],minimum_verified_free_bytes=min(z["free_bytes"] for z in events if "free_bytes" in z),
                    **span)
        waves.append(wave)
        jobs.extend(workers)
    return jobs,waves


def account(roots,out,stages=None):
    jobs,waves=[],[]
    for r in roots:
        j,w=stage_rows(r.resolve(),stages)
        jobs.extend(j)
        waves.extend(w)
    jobs.sort(key=lambda j:j["start"])
    waves.sort(key=lambda j:j.get("first",""))
    assert jobs
    by=defaultdict(list)
    for j in jobs:
        by[j["gpu"]].append(j)
    for k,group in by.items():
        assert len({z["uuid"] for z in group})==1
        assert all(a["end"]<=b["start"] for a,b in zip(group,group[1:]))
    out.mkdir(exist_ok=True,parents=True)
    table(out/"workers.csv",jobs)
    table(out/"waves.csv",waves)
    period=intervals([(j["start"],j["end"]) for j in jobs])
    total=sum(j["worker_s"] for j in jobs)/3600
    summary=dict(roots=list(map(str,roots)),stages=stages,**period,worker_gpu_h=total,
                 failed_gpu_h=sum(j["worker_s"] for j in jobs if not j["passed"])/3600,
                 occupancy=total*3600/(period["elapsed_s"]*8),
                 attempted=len(jobs),failed=sum(1-j["passed"] for j in jobs),
                 accepted_job_answer_rows=sum(j["passed"]*j["answer_rows"] for j in jobs),
                 module=digest(__file__),outputs={n:digest(out/n) for n in ("workers.csv","waves.csv")})
    write_json(out/"account.json",summary)
    print(json.dumps(summary,sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stages",nargs="+")
    a=p.parse_args()
    account(a.runs,a.out,a.stages)
