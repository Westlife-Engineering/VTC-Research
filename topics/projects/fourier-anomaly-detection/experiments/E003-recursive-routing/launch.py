"""Freeze, dispatch and recover one registered wave of E003 work on gpu41.

A logical run owns one or many UUID-bound shards. No CUDA initialization here.
The foreground investigator checks the returned event before selecting a new run.
"""
from __future__ import annotations
import research_limit as window
import argparse
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import tarfile
import time
import traceback

from control import (E, R, ROOT, HOLD, FLOOR, SESSION, append, cmd, digest, disks, ensure_hold,
                     environment_ok, event, get, hold_processes, holding, lock, now, occupied,
                     put, sha, smi, switch)

CONTROL = R/"state"
TASKS = R/"runs"
TOOLPY = os.environ["TOOLPY"]
HEAD = "97e377afaa98635fcd0a0c9694c2cdb6bda0baeb"
BASE = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
SPLIT = E/"configs/split/lock.json"
SPLIT_SHA = "f5b8a9cf714217b91d8785e3502b909f80a236503e2044a1b4fc9e137fe6147c"
FROZEN = R/"queue"
ENTRY = {"support":"support.py", "inference":"worker.py", "latency":"timing.py", "resize":"resize_worker.py",
         "audit":"audit_gpu.py","row_audit":"row_probe.py","width_audit":"width_probe.py",
         "corner_audit":"corner_probe.py", "mosaic":"mosaic_worker.py",
         "partition":"partition_worker.py", "directed":"directed_worker.py", "origin":"origin_worker.py",
         "geometry":"geometry_worker.py", "overlap":"overlap_worker.py",
         "budget":"budget_worker.py",
         "budget_rgb":"budget_rgb_worker.py",
         "mask_audit":"mask_audit_worker.py",
         "carrier":"carrier_worker.py",
         "resolution_bank":"resolution_bank_worker.py",
         "resolution":"resolution_worker.py",
         "angular":"angular_worker.py",
         "propagation":"propagation_worker.py",
         "anchor_mix":"anchor_mix_worker.py",
         "anchor_dose":"anchor_dose_worker.py",
         "depth":"depth_worker.py",
         "phase_grid":"phase_worker.py",
         "packed_exchange":"packed_swap_worker.py",
         "packed_query":"packed_worker.py",
         "confirmation":"confirmation_worker.py"}
ALLOWED = {"support","scale","latency_A","latency_warm","smoke","regression","calibration","A","normal_dev"}
NORMAL_LOCK_SHA = "66779ac596ad2470e7298de29e22f85803a0e6c4f55645945d152cf5686b843b"
STOP = CONTROL/"stop"
ACTIVE = CONTROL/"active.json"


def manifest(key,scope=None):
    if scope and key in ("B","latency_B"):
        from confirmation_gate import path_for
        return path_for(key,scope)
    if key not in ALLOWED:
        raise ValueError("sealed/unknown partition: "+key)
    path = R/"manifests"/(key+".jsonl")
    if sha(SPLIT) != SPLIT_SHA:
        raise ValueError("split spec drift")
    if key=="normal_dev":
        extra = SPLIT.parent/"normal_dev.json"
        if sha(extra)!=NORMAL_LOCK_SHA or get(extra)["split_lock_sha256"]!=SPLIT_SHA:
            raise ValueError("normal source lock drift")
        info = get(extra)["files"][path.name]
    else:
        info = get(SPLIT)["files"][path.name]
    if sha(path) != info["sha256"]:
        raise ValueError(f"sample drift: {key}")
    return path


def code_list(cfg):
    names = ["env.sh","control.py","launch.py","research_limit.py",ENTRY[cfg["stage"]],*cfg["code"]]
    if "study.py" in cfg["code"]:
        names.append("confirmation_gate.py")
    if cfg["stage"]!="latency":
        names.append("partial_hold.py")
    return sorted({E/p for p in names})


def allocation(cfg):
    assert environment_ok() and __debug__
    key = cfg["name"]
    assert re.fullmatch(r"[A-Za-z0-9_-]+",key) and cfg["batch"] and cfg["round"]
    if set(cfg["samples"])-ALLOWED:
        from confirmation_gate import check as gate
        gate(cfg)
    else:
        assert cfg["samples"]
    assert cfg["stage"]!="support" or cfg["samples"]==["support"]
    if "normal_dev" in cfg["samples"]:
        assert cfg["stage"]=="origin" and cfg["samples"]==["normal_dev"]
    if cfg["stage"]=="inference":
        assert not (cfg.get("cache_run") and cfg["audit"])
        assert not any(a.startswith("resize") for a in cfg["arms"])
        assert cfg["k"] in (192,72)
        if "shuffle" in cfg["arms"]:
            assert cfg["shuffle"] in cfg["assets"]
        if cfg.get("reuse_index"):
            assert cfg["cache_run"]==cfg["reuse_index"]["source"]==get(FROZEN/"R01.json")["run_id"]
            assert cfg["reuse_index"]["path"] in cfg["assets"] and not cfg["audit"]
            assert "reuse.py" in cfg["code"]
            target=cfg["reuse_index"]
            assert cfg["k"]==192 and target["tag"] in cfg["cpu_parents"]
            ref=get(FROZEN/"R01.json")
            assert all(cfg[z]==ref["config"][z] for z in ("k","model","size","backend","dtype","tf32","readout"))
            assert sha(E/"frontend.py")==ref["code"]["frontend.py"]
            assert sha(R/"provenance/assets.json")==ref["environment"]
            assert sha(R/target["path"])==target["sha"]
            index=get(R/"analyses"/(target["tag"]+".json"))
            assert R/target["path"]==TASKS/index["run_id"]/"out/readouts.sqlite"
            assert get(TASKS/index["run_id"]/"receipt.json")["outputs"]["out/readouts.sqlite"]["sha256"]==target["sha"]
    if cfg["stage"]=="audit":
        from map_store import choose,STAGES
        from study import path_for
        assert cfg["focus"]=="references" and cfg["map_pool"] in STAGES
        assert not cfg.get("cache_run") and not cfg.get("write_cache") and not cfg.get("reuse_index")
        assert cfg["audit"]==(cfg["map_pool"]!="full")
        assert cfg["prompt_source"]==get(FROZEN/"R01.json")["run_id"]
        assert "R01" in cfg["requires"] and "R00a1" in cfg["requires"]
        assert set(cfg["cpu_parents"])=={"D01","D09"}
        assert cfg["orders"] in cfg["assets"] and R/cfg["orders"]==path_for("D01","out/orders.json")
        assert {"worker.py","study.py","map_store.py","patch_minima.py","patch_shortlist.py",
                "patch_signals.py","records/R10.md","records/Q09.md"}<=set(cfg["code"])
        assert len(choose(cfg))>=cfg["max_workers"]
        prior=cfg["repeat_parent"]
        pos=list(STAGES).index(cfg["map_pool"])
        if pos:
            assert prior and prior in cfg["requires"]
            assert get(FROZEN/(prior+".json"))["config"]["map_pool"]==list(STAGES)[pos-1]
        else:
            assert prior is None
    if cfg["stage"]=="row_audit":
        from row_verify import validate
        validate(cfg)
    if cfg["stage"]=="width_audit":
        from width_verify import validate as validate_width
        validate_width(cfg)
    if cfg["stage"]=="corner_audit":
        from corner_verify import validate as validate_corner
        validate_corner(cfg)
    if cfg["stage"]=="mosaic":
        from mosaic_verify import validate as validate_mosaic
        validate_mosaic(cfg)
    if cfg["stage"]=="partition":
        from partition_verify import validate as validate_partition
        validate_partition(cfg)
    if cfg["stage"]=="directed":
        from directed_verify import validate as validate_directed
        validate_directed(cfg)
    if cfg["stage"]=="origin":
        from origin_verify import validate as validate_origin
        validate_origin(cfg)
    if cfg["stage"]=="geometry":
        from geometry_verify import validate as validate_geometry
        validate_geometry(cfg)
    if cfg["stage"]=="overlap":
        from overlap_check import validate as validate_overlap
        validate_overlap(cfg)
    if cfg["stage"]=="budget":
        from budget_verify import validate as validate_budget
        validate_budget(cfg)
    if cfg["stage"]=="budget_rgb":
        from budget_rgb_verify import validate as validate_budget_rgb
        validate_budget_rgb(cfg)
    if cfg["stage"]=="mask_audit" or (cfg["stage"]=="latency" and "mask_clock.py" in cfg["code"]):
        from mask_audit_verify import validate as validate_mask
        validate_mask(cfg)
    if cfg["stage"]=="carrier":
        from carrier_verify import validate as validate_carrier
        validate_carrier(cfg)
    if cfg["stage"]=="resolution_bank":
        from resolution_assets import validate as validate_bank
        validate_bank(cfg)
    if cfg["stage"]=="resolution":
        from resolution_verify import validate as validate_resolution
        validate_resolution(cfg)
    if cfg["stage"]=="angular":
        from angular_verify import validate as validate_angular
        validate_angular(cfg)
    if cfg["stage"]=="propagation":
        from propagation_verify import validate as validate_propagation
        validate_propagation(cfg)
    if cfg["stage"]=="anchor_mix":
        from anchor_mix_verify import validate as validate_mix
        validate_mix(cfg)
    if cfg["stage"]=="anchor_dose":
        from anchor_dose_verify import validate as validate_dose
        validate_dose(cfg)
    if cfg["stage"]=="depth":
        from depth_verify import validate as validate_depth
        validate_depth(cfg)
    if cfg["stage"]=="packed_exchange":
        from packed_swap_verify import validate as validate_packed_swap
        validate_packed_swap(cfg)
    if cfg["stage"]=="phase_grid":
        from phase_verify import validate as validate_phase
        validate_phase(cfg)
    if cfg["stage"]=="latency" and "depth_clock.py" in cfg["code"]:
        from stage_depth_clock import validate as validate_depth_clock
        validate_depth_clock(cfg)
    if cfg["stage"]=="packed_query" or (cfg["stage"]=="latency" and "packed_clock.py" in cfg["code"]):
        from packed_verify import validate as validate_packed
        validate_packed(cfg)
    if cfg["stage"]=="confirmation":
        from confirmation_verify import validate as validate_confirmation
        validate_confirmation(cfg)
    if cfg["stage"]=="resize":
        assert cfg["k"]==0 and cfg["arms"] and set(cfg["arms"])<={"resize532","resize616"}
        assert not cfg.get("cache_run") and not cfg["write_cache"] and cfg["scale_parent"] in cfg["requires"]
    if cfg["stage"]=="latency":
        assert not cfg.get("cache_run") and not cfg.get("reuse_index")
        assert cfg["pool"] in ("scale","latency_A","latency_B") and not cfg["write_cache"]
        if cfg["pool"]=="latency_B":
            from confirmation_gate import check as gate
            gate(cfg)
        assert all(x+".py" in cfg["code"] for x in cfg.get("extensions",{}).values())
        assert cfg["warmup"]==10 and cfg["passes"]==2
    if cfg.get("device_priority") is not None:
        uuids=cfg["device_priority"]
        assert cfg["stage"]=="latency" and uuids and all(k.startswith("GPU-") for k in uuids)
        assert len(set(uuids))==len(uuids) and {"health.py","timing_devices.py"}<=set(cfg["code"])
    assert "runio.py" in cfg["code"] and set(cfg["requires"])<=set(cfg["parents"])
    assert cfg["stage"] in ENTRY and cfg["max_workers"] in range(1,9)
    assert cfg["stage"] != "latency" or cfg["max_workers"] == 1
    assert type(cfg["reserve_bytes"]) is int and cfg["reserve_bytes"] > 0
    assert Path(sys.executable) == Path(os.environ["PY"])
    cpu_links={}
    for tag in cfg.get("cpu_parents",[]):
        st=get(R/"analyses"/(tag+".json"))
        parent=TASKS/st["run_id"]
        link=get(E/"results/runs"/(parent.name+".json"))
        assert link==get(parent/"register.json") and link["phase"]==tag
        assert st["status"]==link["status"]=="passed"
        assert sha(parent/"receipt.json")==link["acceptance"]["receipt"]==st["receipt"]
        cpu_links[tag]=dict(run_id=parent.name,receipt=st["receipt"])
    samples = {s:sha(manifest(s,cfg)) for s in cfg["samples"]}
    sources = {str(p.relative_to(E)):sha(p) for p in code_list(cfg)}
    assert all(E in p.resolve().parents for p in code_list(cfg))
    paths = {str(R/p):sha(R/p) for p in cfg.get("assets",[])}
    if cfg.get("name") in ("CB01q","CB01t","CB01tr"):
        from confirmation_gate import verify_assets
        verify_assets(cfg,paths)
    assert cmd("git","rev-parse","HEAD",cwd=ROOT)==HEAD
    assert not cmd("git","diff","--name-only","HEAD","--",
                   "topics/projects/industrial-visual-routing","topics/projects/efficient-industrial-vtc",cwd=ROOT)
    assert cmd("git","branch","--show-current",cwd=ROOT)=="codex/e003-recursive-routing"
    assert get(R/"provenance/assets.json")["model"] == BASE
    return dict(samples=samples, code=sources, assets=paths, cpu=cpu_links, model=BASE, split=SPLIT_SHA, head=HEAD,
                key=digest([cfg["batch"],cfg["round"],digest(cfg),digest(samples),cfg["stage"]]),
                config_hash=digest(cfg), environment=sha(R/"provenance/assets.json"))


def freeze(path):
    window.admit(R,window.GPU_RESERVE)
    cfg = get(path)
    disks(cfg["reserve_bytes"],enforce=True)
    frozen = allocation(cfg)
    name = cfg["name"]
    assert not (FROZEN/f"{name}.json").exists(), "logical job already registered"
    if any(get(p)["key"]==frozen["key"] for p in FROZEN.glob("*.json")):
        raise ValueError("duplicate task")
    parent_ids = [get(FROZEN/(x+".json"))["run_id"] for x in cfg["parents"]]
    parent_ids.extend(r["run_id"] for r in frozen["cpu"].values())
    assert len(parent_ids)==len(set(parent_ids))
    assert (E/cfg["decision"]).is_file()
    runid = cmd(TOOLPY,"-B",str(ROOT/"tools/register_run.py"),"--new-id","--host","gpu41")
    root = TASKS/runid
    root.mkdir(exist_ok=False)
    gitdiff = sp.check_output(["git","diff","HEAD","--binary"],cwd=ROOT)
    (root/"worktree.patch").write_bytes(gitdiff)
    (root/"git.txt").write_text(cmd("git","status","--short","--branch","--untracked-files=all",cwd=ROOT)+"\n")
    with tarfile.open(root/"sources.tar.gz","x:gz") as tar:
        for p in sorted({*code_list(cfg),SPLIT,E/cfg["decision"],E/"PLAN.md",Path(path).resolve()}):
            tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    state = dict(**frozen, config=cfg, run_id=runid, utc=now(), parent_run_ids=parent_ids,
                 snapshot=sha(root/"sources.tar.gz"), decision_hash=sha(E/cfg["decision"]),
                 command=f"source env.sh && \"$PY\" -B -u launch.py dispatch {name}")
    put(root/"frozen.json",state,new=True)
    put(root/"state.json", dict(status="ready",utc=now(),run_id=runid))
    put(FROZEN/(name+".json"),state,new=True)
    event("frozen",name_id=name,run=runid,config_hash=frozen["config_hash"])
    return state


def precheck(name, *, before=False):
    window.admit(R,window.GPU_RESERVE)
    f = get(FROZEN/(name+".json"))
    root = TASKS/f["run_id"]
    cfg = f["config"]
    assert f==get(root/"frozen.json") and name==cfg["name"]
    assert sha(root/"sources.tar.gz")==f["snapshot"] and sha(E/cfg["decision"])==f["decision_hash"]
    if get(root/"state.json")["status"]!="ready":
        raise RuntimeError("this run is already running, completed, failed, or requires reconciliation")
    assert all(f[k]==v for k,v in allocation(cfg).items()), "changed sources/inputs"
    for p in cfg["requires"]:
        parent = get(FROZEN/(p+".json"))
        parent_state=get(TASKS/parent["run_id"]/"state.json")
        if (parent_state["status"] != "verified" or
                parent_state["receipt"]!=sha(TASKS/parent["run_id"]/"review.json")):
            raise RuntimeError("missing verified parent "+p)
    if STOP.exists():
        raise RuntimeError("researcher stop signal")
    disks(cfg["reserve_bytes"],enforce=True)
    if before:
        assert occupied("watcher") and time.time()-get(CONTROL/"watch.json")["time"]<65
    return f


def free_cards():
    # Multiple samples after the operator's stop avoid a releasing CUDA context.
    last = None
    for _ in range(20):
        observations = smi()
        fresh = [g for g in observations if not g["pids"] and g["used"]<400 and g["free"]>=23500]
        if fresh and last is not None and (len(fresh)==len(observations) or _>=9):
            stable = [g for g in fresh if g["uuid"] in last]
            if stable and (len(stable)==len(observations) or _>=9):
                return sorted(stable,key=lambda g:(g["temp"], g["index"]))
        last = {g["uuid"] for g in fresh}
        time.sleep(.25)
    raise RuntimeError("no idle card")


def wait_jobs(tasks, *, poll=1, heartbeat=None, toy_timeout=None):
    t0 = last = time.monotonic()
    first = set()
    while True:
        live = {}
        for i,j in enumerate(tasks):
            proc = j["proc"]
            if proc.poll() is None:
                live[i] = j
                if toy_timeout and time.monotonic()-t0>toy_timeout:
                    # Only synthetic child processes use this timeout.
                    proc.terminate()
            elif "rc" not in j:
                j.update(rc=proc.returncode, end=now(), seconds=time.monotonic()-j["start"])
                if heartbeat:
                    event("worker-exit",shard=i,rc=j["rc"],seconds=j["seconds"])
            if i not in first and (j["work"]/"first.json").exists():
                first.add(i)
                if heartbeat:
                    event("first-output",shard=i,record=get(j["work"]/"first.json"))
        if not live:
            break
        if heartbeat and time.monotonic()-last>=10:
            heartbeat(live)
            last=time.monotonic()
        time.sleep(poll)
    return all(j["rc"]==0 and (j["work"]/"done.json").exists() for j in tasks) and len(first)==len(tasks)


def telemetry(root, cfg, live):
    usage = disks(cfg["reserve_bytes"])
    cards = smi()
    interference = []
    last_outputs = {}
    for i,t in live.items():
        device = next(x for x in cards if x["uuid"]==t["card"]["uuid"])
        if set(device["pids"])-{t["proc"].pid}:
            interference.append(device)
        file=t["work"]/"progress.json"
        if file.exists():
            last_outputs[i]=get(file)
    record=dict(utc=now(),disks=usage,devices=cards,live=list(live),progress=last_outputs,
                interference=interference)
    put(root/"heartbeat.json",record)
    append(root/"telemetry.jsonl",record)
    if interference:
        append(root/"interference.jsonl",record)
    for i,t in live.items():
        delay=(time.time()-(t["work"]/"progress.json").stat().st_mtime
               if i in last_outputs else time.monotonic()-t["start"])
        if delay>cfg.get("stall_alert_seconds",240):
            event("stall-alert",run_id=root.name,worker=i,seconds=delay)
    if min(d["projected"] for d in usage.values()) < FLOOR:
        event("space-pause",disks=usage)


def dispatch(name):
    assert environment_ok()
    timing=get(FROZEN/(name+".json"))["config"]["stage"]=="latency"
    with lock("timing",shared=not timing) as isolation,lock("scheduler"),lock("workers",shared=True) as lease:
        if timing and any(get(p)["status"]=="running" for p in (R/"analyses").glob("*.json")):
            raise RuntimeError("unreconciled CPU studies before timing")
        if occupied("recovery"):
            raise RuntimeError("recovery in progress")
        # A shared flock is inherited across exec by our workers. Also check the
        # exclusive scheduler pre-entry probe and on-disk orphan state below.
        f=precheck(name,before=True)
        cfg=f["config"]; root=TASKS/f["run_id"]
        for old in FROZEN.glob("*.json"):
            other=get(old)["run_id"]
            if get(TASKS/other/"state.json")["status"]=="running":
                raise RuntimeError("reconcile in-flight leases before dispatch")
        with lock("registration",wait=True):
            active = dict(name=name,run_id=f["run_id"],started=now(),scheduler=os.getpid(),
                          reserve_bytes=cfg["reserve_bytes"],status="running",before=disks(cfg["reserve_bytes"],enforce=True))
            put(ACTIVE,active)
            put(root/"state.json",active)
        tasks=[]; valid=False; detail=None
        try:
            if STOP.exists():
                raise RuntimeError("stop signaled")
            window.admit(R,window.GPU_RESERVE)
            switch("stop")
            cards=free_cards()
            if cfg.get("device_priority") is not None:
                from timing_devices import arrange
                cards=arrange(cards,cfg["device_priority"])
            cards=cards[:cfg["max_workers"]]
            assert not holding() and not hold_processes()
            for i,card in enumerate(cards):
                window.admit(R,window.GPU_RESERVE)
                if STOP.exists():
                    raise RuntimeError("stop signaled")
                disks(cfg["reserve_bytes"],enforce=True)
                w=root/f"attempt-001/shard-{i:02d}"
                w.mkdir(parents=True)
                n=card["index"]
                numa=0 if n<4 else 64
                begin=numa+8*(n%4)
                # One local CPU block per shard. No binding or clocks changed for the system.
                args=["taskset","-c",f"{begin}-{begin+7}",sys.executable,"-B","-u",
                      str(E/ENTRY[cfg["stage"]]),str(root/"frozen.json"),str(i),str(len(cards))]
                metadata = dict(utc=now(), command=args, card=card, cwd=str(E),shards=len(cards),
                                env={"CUDA_VISIBLE_DEVICES":card["uuid"]},shard=i)
                put(w/"launch.json",metadata,new=True)
                start=time.monotonic()
                with (w/"stdout.log").open("xb") as fp:
                    p=sp.Popen(args,env={**os.environ,**metadata["env"],"E003_LEASE_FD":str(lease.fileno())},
                               cwd=E,stdout=fp,stderr=sp.STDOUT,pass_fds=(lease.fileno(),isolation.fileno()),start_new_session=True)
                tasks.append(dict(proc=p,work=w,card=card,start=start))
                put(w/"pid.json",dict(pid=p.pid,utc=now(),shard=i),new=True)
                event("launch",job=name,pid_worker=p.pid,shard=i,index=n,uuid=card["uuid"])
            valid=wait_jobs(tasks,poll=.5,heartbeat=lambda live:telemetry(root,cfg,live))
        except BaseException:
            detail=traceback.format_exc()
            event("dispatch-exception",detail=detail)
        finally:
            # No jobs may remain in our control before handing back. Failures do
            # not terminate other workers, even on a predicted disk shortage.
            for t in tasks:
                if "rc" not in t:
                    t.update(rc=t["proc"].wait(),end=now(),seconds=time.monotonic()-t["start"])
            try:
                switch("start")
                ensure_hold()
            except Exception:
                valid=False
                detail=(detail or "")+"\nHandover error: "+traceback.format_exc()
                try:
                    ensure_hold()
                except Exception:
                    detail+="\n"+traceback.format_exc()
            if cfg["stage"]=="latency" and (root/"interference.jsonl").exists():
                valid=False; detail="latency card interference"
            summary=[dict(pid=t["proc"].pid,**{k:t[k] for k in ("card","rc","seconds","end")}) for t in tasks]
            status=dict(**{k:v for k,v in active.items() if k!="status"},finished=now(),after=disks(),
                        status="needs-review" if valid else "failed", workers=summary,detail=detail,
                        gpu_hours=sum(t["seconds"] for t in tasks)/3600,
                        holding=holding(),benchmark=hold_processes())
            put(root/"state.json",status)
            put(ACTIVE,status)
            event("return-to-agent",job=name,run=root.name,status=status["status"],gpu_hours=status["gpu_hours"])
        return valid


def main():
    q=argparse.ArgumentParser()
    q.add_argument("action",choices=["freeze","dispatch","check","info"])
    q.add_argument("name",nargs="+")
    args=q.parse_args()
    if args.action=="freeze":
        with lock("registration",wait=True):
            for path in args.name:
                freeze(Path(path))
    elif args.action=="dispatch":
        assert len(args.name)==1
        if occupied("workers"):
            raise RuntimeError("in-flight workers detected")
        if not dispatch(args.name[0]):
            raise SystemExit(1)
    elif args.action=="info":
        for name in args.name:
            print(get(TASKS/get(FROZEN/(name+".json"))["run_id"]/"state.json"))
    else:
        for name in args.name:
            print(name,precheck(name,before=True)["key"])


if __name__=="__main__":
    main()
