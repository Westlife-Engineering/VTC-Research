"""Publish a compact, immutable index from the original job and evidence receipts."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import shlex
import shutil
from common_eff import *
from matrix import attempts, BUDGET, NODES, THERMAL
from quality_eff import csv_out
from review import verified, decisions, records


def utc(value):
    return datetime.fromtimestamp(value,timezone.utc).isoformat(timespec="milliseconds")


def csv_maybe(folder,name,cols,entries):
    with (folder/(name+".csv")).open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=cols,lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)


def traces(folder):
    """Scope and FLOPs are from the isolated, post-timing analysis only."""
    import numpy as np
    record=load(U/"cost.json")
    path=U/"attempts"/record["run"]
    req,done,end,ready=verified(path)
    assert done["profiler"] and not done["latency_eligible"] and req["stage"]=="flops"
    values=list(records(record["raw"]["path"]))
    assert len(values)==500
    observed=Counter((x["id"],x["method"]) for x in values)
    assert observed==Counter((i["id"],m) for i in load(TIMER)["real"]["defect"]["timed"] for m in ARM)
    shapes=Counter()
    table=[]
    by_group=defaultdict(list)
    for row in values:
        assert row["cost"]==row["predicted"]
        k=row["cost"]
        m=row["method"]
        core={"prepare","prepare_attn","prefill","prefill_attn","projection"}
        assert core.issubset(k)
        unit=dict(vision=k["prepare"]+k["prepare_attn"],
                  retrieval=sum(v for i,v in k.items() if i not in core),
                  lm=k["prefill"]+k["prefill_attn"],projection=k["projection"],
                  vision_attention=k["prepare_attn"],lm_attention=k["prefill_attn"],
                  patch=k.get("patch_search",0),merger=k.get("merger_search",0),
                  gram=k.get("features",0)+k.get("residual",0),total=sum(k.values()))
        assert sum(unit[z] for z in ("vision","lm","retrieval","projection"))==unit["total"]
        assert (unit["retrieval"]>0)==(m!="D")
        for d in ("pool",row["source"]):
            for b in ("all",row["branch"]):
                by_group[m,d,b].append(unit)
        for shape,n in row["calls"].items():
            shapes[m,shape]+=n
    shape_rows=[dict(method=m,operation=key,count=count) for (m,key),count in sorted(shapes.items())]
    csv_out(folder,"shapes",shape_rows)
    for (m,d,b),parts in by_group.items():
        for label in parts[0]:
            v=np.array([r[label] for r in parts],dtype=np.int64)
            table.append(dict(method=m,dataset=d,branch=b,field=label,n=len(v),min=int(v.min()),
                p50=float(np.median(v)),p95=float(np.percentile(v,95)),mean=float(np.mean(v)),max=int(v.max())))
    csv_out(folder,"flops",table)
    trace_stats=[]
    for arm,t in done["traces"].items():
        for family in ("operators","kernels"):
            for key,n in t[family].items():
                trace_stats.append(dict(method=arm,category=family,event=key,count=n))
    csv_out(folder,"kernels",trace_stats)
    return table


def timeline(folder):
    jobs=[]
    pairs=[]
    flags=[]
    other_health=[]
    unique={}
    tasks=[]
    all_decisions=decisions()
    coverage=[]
    assert load(U/"matrix.json")["results"]==[r for seq in all_decisions.values() for r in seq]
    for key,values in all_decisions.items():
        observed=values[-1]["status"]=="accepted"
        assert len(values)<=3 and (observed or len(values)==3)
        m,kind,n=key
        count=400 if kind=="main" else 200
        warm=80 if n else (40 if kind=="main" else 20)
        coverage.append(dict(method=m,stage=kind,fixed=n,attempts=len(values),
                             status="accepted" if observed else "exhausted",
                             accepted_run=values[-1]["run"] if observed else "",
                             last_run=values[-1]["run"],last_outcome=values[-1]["status"],
                             last_reason=values[-1]["reason"],expected=count,expected_warm=warm,
                             eligible=count if observed else 0,eligible_warm=warm if observed else 0))
        for i,rec in enumerate(values):
            assert rec["attempt"]==i+1
            assert key==(rec["method"],rec["stage"],rec["fixed"])
            if i:
                assert rec["parent"][str(rec["fixed"])]==values[i-1]["run"]
    assert len(all_decisions)==20
    assert sum(r["expected"] for r in coverage)==7200 and sum(r["expected_warm"] for r in coverage)==1200
    csv_out(folder,"coverage",coverage)
    eligible=sum(r["status"]=="accepted" for r in coverage)
    for p in attempts(U):
        request=load(p/"request.json")
        end=load(p/"exit.json")
        stage=request["stage"]
        job=request["job"]
        good=end["exit_code"]==0
        status="passed" if good else "failed"
        done=load(p/"done.json") if good else {}
        ready=load(p/"ready.json") if (p/"ready.json").exists() else {}
        if good:
            verified(p)
        health=load(p/"health.json")["decisions"] if (p/"health.json").exists() else []
        accepted=[v["fixed"] for v in health if v["status"]=="accepted"]
        rejected=[v["fixed"] for v in health if v["status"]!="accepted"]
        if rejected and good:
            status="partial" if accepted else "rejected"
        if stage in ("segments","main"):
            assert len(health)==len(job["lengths"])
        gpu=request["index"]
        assert request["devices"][str(gpu)]==unique.setdefault(gpu,request["devices"][str(gpu)])
        entry=dict(run=p.name, parent=request["parent"], stage=stage,
            method=job["labels"][1] if job else "all",shard=request["shard"],shards=request["parts"],
            requested=" ".join(map(str,job["lengths"])) if job else "",
            accepted=" ".join(map(str,accepted)),rejected=" ".join(map(str,rejected)),
            retry_of=json.dumps(request["retry_of"],sort_keys=True) if request["retry_of"] else "",
            state=status,exit=end["exit_code"],launcher_exit=end.get("launcher_exit"),
            end_is_upper_bound=end.get("end_is_upper_bound",False),pid=end["pid"],card=gpu,uuid=unique[gpu],node=NODES[gpu],
            cores=" ".join(map(str,end["affinity"])),start_utc=utc(end["start"]),end_utc=utc(end["end"]),
            process_s=end["end"]-end["start"],gpu_h=end["gpu_h"],
            n_including_warm_or_checks=done.get("n",sum(v["rows"] for v in health if v.get("incomplete")) or None),model_load_s=ready.get("loaded_s"),
            host_copy_hash_s=ready.get("host",{}).get("seconds"),
            loop_s=done["end"]-done["start"] if good else None,
            task_command=shlex.join(request["command"]),request_sha256=end["request"],
            lock_sha256=request["lock"]["sha256"],raw_sha256=done["raw"]["sha256"] if good else end.get("original",{}).get("sha256",""),
            log_sha256=end["log"]["sha256"],poll_sha256=end["poll"]["sha256"])
        jobs.append(entry)
        tasks.append(dict(stage=stage,start=end["start"],end=end["end"],card=gpu,gpu_h=end["gpu_h"]))
        polls=[json.loads(l) for l in (p/"poll.jsonl").read_bytes().splitlines()]
        if good and stage not in ("main","segments"):
            checks=list(records(done["raw"]["path"]))
            series=[x[k] for x in checks for k in ("before","after")]
            assert all(x["pids"]==[end["pid"]] for x in series)
            for tag,vals in (("endpoint",series),("poll",polls)):
                codes=Counter(r["reasons"] for r in vals if r["reasons"] & 232)
                other_health.append(dict(run=p.name,stage=stage,card=gpu,source=tag,samples=len(vals),
                                         flags=sum(codes.values()),codes=json.dumps(codes,sort_keys=True),
                                         used_for_latency=False))
        for rec in health:
            n=rec["fixed"]
            one={k:rec.get(k) for k in ("method","stage","fixed","attempt","run","status","reason","card","pid",
                "uuid","rows","warm","polls","flags","sw_cap_samples","max_temp","min_sm","max_sm","max_load")}
            one.update(prior=rec["parent"].get(str(n),""),start_utc=utc(rec["start"]) if "start" in rec else "",
                       end_utc=utc(rec["end"]) if "end" in rec else "",codes=json.dumps(rec.get("codes",{}),sort_keys=True))
            for k in (*THERMAL,"sw_power_cap"):
                one["job_"+k+"_us"]=rec.get("job_counter_us",{}).get(k)
            pairs.append(one)
            if not good and not rec.get("incomplete"):
                continue
            def event(w,edge,phase="",iteration="",arm="",warm=""):
                if w["reasons"]&232 or w["pids"]!=[end["pid"]]:
                    flags.append(dict(method=entry["method"],stage=stage,fixed=n,run=p.name,card=gpu,utc=utc(w["utc"]),
                         source=edge,phase=phase,iteration=iteration,arm=arm,warm=warm,reason=w["reasons"],
                         rejected_bits=w["reasons"]&232,temperature=w["temperature"],sm=w["sm"],power_mw=w["power_mw"]))
            for row in records(rec["raw"]["path"]):
                if row["fixed"]==n:
                    for k in ("before","after"):
                        event(row[k],k,row["phase"],row["iteration"],row["arm"],row["warm"])
            for w in polls:
                if rec["start"]<=w["utc"]<=rec["end"]:
                    event(w,"poll")
    assert len({r["pid"] for r in jobs})==len(jobs)
    end_of_timing=max(t["end"] for t in tasks if t["stage"] in ("main","segments"))
    assert min(t["start"] for t in tasks if t["stage"]=="flops")>end_of_timing
    assert min(t["start"] for t in tasks if t["stage"] in ("main","segments"))>load(U/"accepted.json")["utc"]
    csv_out(folder,"runs",jobs)
    csv_out(folder,"health",pairs)
    csv_out(folder,"non_timing_health",other_health)
    csv_maybe(folder,"excluded",list(pairs[0]),[v for v in pairs if v["status"]!="accepted"])
    csv_maybe(folder,"alerts",["method","stage","fixed","run","card","utc","source","phase","iteration","arm",
                               "warm","reason","rejected_bits","temperature","sm","power_mw"],flags)
    h=Counter()
    budget=[]
    groups=defaultdict(list)
    for t in tasks:
        groups[t["stage"]].append(t)
        h[t["card"]]+=t["gpu_h"]
    for s,subset in groups.items():
        unions=[]
        for t in sorted(subset,key=lambda q:q["start"]):
            if unions and unions[-1][1]>=t["start"]:
                unions[-1][1]=max(unions[-1][1],t["end"])
            else:
                unions.append([t["start"],t["end"]])
        budget.append(dict(stage=s,processes=len(subset),cards=" ".join(map(str,sorted({t["card"] for t in subset}))),
                           begin_utc=utc(unions[0][0]),end_utc=utc(unions[-1][1]),
                           active_wall_s=sum(b-a for a,b in unions),gpu_h=sum(t["gpu_h"] for t in subset)))
    csv_out(folder,"gpu",budget)
    return dict(gpu_h=sum(h.values()),by_card_gpu_h=dict(h),attempts=len(jobs),accepted=eligible,
                missing=20-eligible,eligible_requests=sum(r["eligible"] for r in coverage),
                eligible_warm=sum(r["eligible_warm"] for r in coverage),
                excluded=len(pairs)-eligible,raw_alerts=len(flags),devices=unique,complete=time(),
                wall_through_gpu_h=(max(t["end"] for t in tasks)-datetime.fromisoformat(BUDGET["begin"]).timestamp())/3600,
                first_gpu_utc=utc(min(t["start"] for t in tasks)),last_gpu_utc=utc(max(t["end"] for t in tasks)))


def evidence(folder):
    root_files={"assets.json","historical.json","replay.json","native.json","accepted.json","smoke.json",
                "bootstrap.json","bootstrap.npy","cost.json","matrix.json"}
    branches={"attempts","groups","locks","initial","checks","historical","replays","build","restore","relocation"}
    emitted=[]
    for p in sorted(U.rglob("*")):
        relative=p.relative_to(U)
        leading=relative.parts[0]
        if leading not in branches and leading not in root_files and not (
                p.parent==U and p.name.endswith((".log",".log.exitcode")) and p.name.startswith(
                ("check-assets-","history_eff-","replay-","prefix-","dispatch_eff-","test_","lock_eff-",
                 "bootstrap_eff-","quality_eff-","hold-restore"))):
            continue
        if not p.is_file():
            continue
        # Only historical change snapshots, never model, raw predictions or complete logs, enter the index.
        v=ref(p)
        emitted.append(dict(path=relative.as_posix(),bytes=v["bytes"],sha256=v["sha256"]))
    assert root_files<={r["path"] for r in emitted}
    csv_out(folder,"evidence",emitted)
    return dict(root="ssh://gpu41"+str(U)+"/",files=len(emitted),bytes=sum(r["bytes"] for r in emitted),
                sha256=hashfile(folder/"evidence.csv"))


def footprint():
    # Upper bound includes the pre-existing PLAN and README. No pre-existing historical banks are charged.
    g=sum(int(command("du","-sb",str(p)).split()[0]) for p in (F,U))
    allocated=sum(int(command("du","-sB1",str(p)).split()[0]) for p in (F,U))
    return dict(apparent_bytes=g,allocated_bytes=allocated,free_bytes=shutil.disk_usage(U).free)


def stage_receipts(folder):
    """Link CPU attempts to the exact terminal logs and preserve failures."""
    rows=[]
    for name in ("assets","historical","replay","native","bootstrap"):
        f=U/(name+".json")
        rec=load(f)
        assert rec["run_id"]==U.name
        rows.append(dict(name=name,kind="cpu",state="passed",path=f.name,sha256=hashfile(f),
                         seconds=rec.get("seconds"),command=shlex.join(rec["command"])))
    for f in sorted(U.glob("test_*.log")):
        ok=f.read_text().strip().endswith("OK")
        rows.append(dict(name=f.stem.rsplit("-",1)[0],kind="cpu",state="passed" if ok else "failed",
                         path=f.name,sha256=hashfile(f),seconds=None,
                         command=shlex.join([sys.executable,"-B","-u",str(F/(f.stem.rsplit("-",1)[0]+".py"))])))
    for p in sorted((U/"locks").iterdir()):
        f=p/"lock.json" if (p/"lock.json").exists() else next(p.glob("test*.log"))
        rows.append(dict(name="lock",kind="cpu",state="passed" if f.name=="lock.json" else "failed",
                         path=str(f.relative_to(U)),sha256=hashfile(f),seconds=None,
                         command=shlex.join([sys.executable,"-B","-u",str(F/"lock_eff.py")])))
    for f in sorted((U/"relocation").glob("*/handover.json")):
        state=load(f)
        rows.append(dict(name="dispatch_revision",kind="dispatcher",state=state["outcome"],
                         path=str(f.relative_to(U)),sha256=hashfile(f),seconds=None,
                         command=shlex.join(state["launcher_command"])))
    for name in ("smoke","accepted","matrix","cost"):
        f=U/(name+".json")
        r=load(f)
        state="passed"
        if name=="matrix" and sum(x["status"]=="accepted" for x in r["results"])<20:
            state="partial"
        rows.append(dict(name=name,kind="receipt",state=state,path=f.name,sha256=hashfile(f),
                         seconds=None,command=shlex.join(r["command"])))
    csv_out(folder,"stages",rows)


def archive(folder):
    # Re-read the exact files already present before this work began.
    for name in ("tracked.sha256","archive.sha256"):
        command("sha256sum","--quiet","-c",str(U/"initial"/name))
    diffs={"initial.diff":["git","diff","--binary"],"initial-staged.diff":["git","diff","--cached","--binary"]}
    for name,argv in diffs.items():
        assert subprocess.check_output(argv)==(U/"initial"/name).read_bytes()
    files=load(U/"assets.json")
    assert files["git"]==command("git","rev-parse","HEAD")
    assert files["branch"]==command("git","branch","--show-current")
    old={n:len((U/"initial"/n).read_text().splitlines()) for n in ("tracked.sha256","archive.sha256")}
    return dict(**old, git_diff_sha256=hashfile(U/"initial/initial.diff"),not_staged=True)


def write_json(path,record):
    with path.open("x") as f:
        json.dump(record,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def register(folder,stats,evidence,preexisting,audit):
    data=load(U/"assets.json")
    freeze=sorted((U/"locks").glob("*/lock.json"))
    locks=[load(f) for f in freeze]
    assert len({q["science"] for q in locks})==1
    cfg=locks[0]["config"]
    assert digest(cfg)==locks[0]["science"]
    write_json(folder/"config.json",cfg)
    smoke=load(U/"smoke.json")
    accepted=load(U/"accepted.json")
    base=load(U/"replay.json")
    hold=load(U/"restore/verified.json")
    assert hold["status"]=="running" and hold["minutes"]==240 and set(hold["by_gpu"])=={"2","3","7"}
    assert all(hold["by_gpu"][str(card)]["state"]["uuid"]==uuid for card,uuid in stats["devices"].items())
    modules=[dict(file=p.name,bytes=p.stat().st_size,sha256=hashfile(p)) for p in sorted(F.iterdir())
             if p.suffix in (".py",".sh",".cpp")]
    csv_out(folder,"source",modules)
    kernels=load(U/"cost.json")
    status=dict(code="core-path-verified",resources="ready",execution_milestone="bounded-repro-verified",
                latest_run="passed",scope="E006 efficiency matrix, archived quality signatures and new measurements")
    if stats["missing"]:
        status.update(latest_run="failed",matrix="partial",scope="verified accepted pairs and quality, see coverage.csv for missing pairs")
    else:
        status.update(matrix="complete")
    assert (audit["counts"]["requests"],audit["counts"]["warm"])==(stats["eligible_requests"],stats["eligible_warm"])
    storage=footprint()
    elapsed=(time()-datetime.fromisoformat(BUDGET["begin"]).timestamp())/3600
    accounting=dict(**stats,wall_at_export_h=elapsed,wall_remaining_h=BUDGET["wall_hours"]-elapsed,
                    gpu_remaining_h=BUDGET["GPU_h"]-stats["gpu_h"], storage_at_export=storage,
                    disk_remaining_bytes=BUDGET["disk_bytes"]-max(storage["allocated_bytes"],storage["apparent_bytes"]))
    assert 0<elapsed<24 and stats["gpu_h"]<=72 and accounting["disk_remaining_bytes"]>0
    input_refs={p.name:hashfile(p) for p in sorted(folder.glob("*")) if p.is_file() and p.name!="execution.json"}
    write_json(folder/"execution.json",dict(experiment_id="E006",phase="efficiency",run_id=U.name,
        priority="P61-160510", status=status, exported_utc=utc(time()), claim="local-measurement",
        host=platform.node(), branch=data["branch"],head=data["git"], source_repository=command("git","remote","get-url","origin"),
        plan=locks[0]["plan"], baseline=BASE, measurement=E4_REV, model=REV,
        s2prune=dict(revision=S2_REV,patch=data["snapshot"]["patch"]), packages=data["snapshot"]["packages"],
        engine=ENGINE,asset_lock=data["asset_lock"],data={k:v["archive"] for k,v in data["data"]["archives"].items()},
        roles=data["data"]["distinct"], timing=TIME_SHA, hardware=stats["devices"],
        code_before=preexisting, locks=[ref(p) for p in freeze], config_sha256=locks[0]["science"],
        permitted=BUDGET, smoke=dict(n=smoke["n"],dry=smoke["extra_dry_runs"],estimate=smoke["estimate"]),
        acceptance=dict(n=accepted["n"],actions=accepted["actions"],images=accepted["images"],
                        status=accepted["status"], receipt=ref(U/"accepted.json")),
        historical=dict(status=base["status"], raw_sources=ref(U/"historical.json"),
                        replay=ref(U/"replay.json"),cal=base["calibration"],test=base["test"],dev=base["dev"]),
        bootstrap=ref(U/"bootstrap.json"),raw=evidence,profile_run=kernels["run"],
        totals=accounting,audit=audit, files=input_refs,restore=hold))


def budgets(folder):
    """Snapshots include concurrent jobs. Never sum elapsed time across overlapping jobs."""
    rows=[]
    for path in sorted((U/"groups").glob("*")):
        start=load(path/"start.json")
        close=load(path/"end.json") if (path/"end.json").exists() else None
        for event,r in [("start",start["resources"])]+([("end",close["resources"])] if close else []):
            rows.append(dict(group=path.name, stage=start["stage"],event=event,utc=utc(r["t"]),
                             devices=" ".join(str(q[0]) for q in start["tasks"]),
                             gpu_h=r["gpu_h"],gpu_remaining_h=r["gpu_remaining_h"],
                             wall_h=r["elapsed_h"],wall_remaining_h=r["wall_remaining_h"],
                             disk_bytes=r["disk"],disk_remaining_bytes=r["disk_remaining"],
                             free_disk_bytes=r["free_disk"],soft=r["warning"],hard=r["hard_limit"],
                             dispatcher=shlex.join(start["command"])))
    rows.sort(key=lambda r:r["utc"])
    csv_out(folder,"budget",rows)


def validation(folder):
    rows=[]
    for tag in ("smoke","accepted"):
        receipt=load(U/(tag+".json"))
        counts=Counter()
        for source in receipt["sources"]:
            for r in records(source["raw"]["path"]):
                counts[source["run"],source["gpu"],r["method"],r["path"],r["fixed"],r["route"]["action"]]+=1
        assert sum(counts.values())==receipt["n"]+receipt["extra_dry_runs"]
        for (p,i,m,t,n,a),total in sorted(counts.items()):
            rows.append(dict(stage=tag,run=p,card=i,method=m,mode=t,fixed=n,action=a,count=total))
    csv_out(folder,"checks",rows)
