"""Register a CPU-only study before scoring, deriving counterfactuals or checking a design."""
from __future__ import annotations
import research_limit as window
import confirmation_gate as cb
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
import sys
import tarfile
import time
import traceback

from control import ROOT,R,E,now,get,put,disks,digest,sha,lock,cmd
from launch import FROZEN,TASKS,TOOLPY,HEAD,manifest
from verify_run import state_for,uri,common,register_record

INDEX=R/"analyses"
INDEX.mkdir(exist_ok=True)


def registered(root,tag,receipt,filename):
    reg=get(E/"results/runs"/(root.name+".json"))
    assert reg==get(root/"register.json") and reg["phase"]==tag and reg["status"]=="passed"
    assert reg["run_id"]==root.name and receipt==sha(root/filename)
    assert any(r["uri"]==uri(root/filename) and r["sha256"]==receipt for r in reg["evidence"])
    return reg


def info(tag,*,scope=None):
    """All inputs are identified by a registered Run, not by a glob across experiments."""
    bound=cb.parent_input(tag,scope) if tag in cb.ROLES else None
    if (FROZEN/(tag+".json")).exists():
        root,f,s=state_for(tag)
        if bound:
            assert (root,s)==bound
        assert s["status"]=="verified" and sha(root/"review.json")==s["receipt"]
        registered(root,tag,s["receipt"],"review.json")
        meta=get(root/"review.json")["details"]
        assert meta["files_hash"]==sha(root/"audit_files.json")
        checks=get(root/"audit_files.json")
        files=[]
        for log,hashvalue in checks.items():
            if not log.endswith("/done.json"):
                continue
            assert sha(root/log)==hashvalue
            obj=get(root/log)
            assert obj["run_id"]==root.name
            for name,row in obj["files"].items():
                if Path(name).name in ("predictions.jsonl","timings.jsonl"):
                    if bound:
                        expected="predictions.jsonl" if tag=="CB01q" else "timings.jsonl"
                        assert Path(name)==(root/log).with_name(expected)
                        assert root.resolve() in Path(name).resolve().parents
                    assert sha(name)==row["sha256"]
                    files.append(name)
        return root,f,s,sorted(files)
    assert bound is None
    record=get(INDEX/(tag+".json"))
    root=TASKS/record["run_id"]
    cfg=get(root/"study.json")
    assert record["status"]=="passed" and sha(root/"receipt.json")==record["receipt"]
    registered(root,tag,record["receipt"],"receipt.json")
    evidence=get(root/"receipt.json")["outputs"]
    paths=[]
    for file,meta in evidence.items():
        if file.endswith("predictions.jsonl") or file.endswith("timings.jsonl"):
            assert sha(root/file)==meta["sha256"]
            paths.append(str(root/file))
    return root,cfg,record,paths


def path_for(tag,member):
    if tag in cb.ROLES:
        raise PermissionError("sealed confirmation output: use the terminal exporter")
    ref=get(INDEX/(tag+".json"))
    assert ref["status"]=="passed"
    root=TASKS/ref["run_id"]
    registered(root,tag,ref["receipt"],"receipt.json")
    assert sha(root/member)==get(root/"receipt.json")["outputs"][member]["sha256"]
    return root/member


def select_paths(tags,basename="predictions.jsonl",*,scope=None):
    out=[]
    for tag in tags:
        _,_,_,paths=info(tag,scope=scope) if scope is not None else info(tag)
        relevant=[p for p in paths if Path(p).name==basename]
        assert relevant,tag
        out+=relevant
    return out


def check_stop():
    window.remaining()
    if (R/"state/stop").exists():
        raise RuntimeError("researcher stop signal")


def cpu_new(path):
    window.admit(R,window.CPU_RESERVE)
    check_stop()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    cfg=get(path); name=cfg["name"]
    assert re.fullmatch(r"[A-Za-z0-9_-]+",name)
    assert not (FROZEN/(name+".json")).exists() and cfg["parents"]
    assert cfg["kind"] in ("score-only","analysis","replay")
    assert cfg["reserve_bytes"]>0
    assert cmd("git","rev-parse","HEAD",cwd=ROOT)==HEAD
    parent_ids=[]; receipts={}
    for tag in cfg["parents"]:
        if tag in cb.ROLES:
            # Before the study claim, inspect signed metadata only.
            parent,meta=cb.parent_input(tag,cfg,metadata=True)
        else:
            parent,_,meta,_=info(tag)
        parent_ids.append(parent.name)
        receipts[tag]=meta["receipt"]
    assert len(parent_ids)==len(set(parent_ids))
    assert set(cfg.get("pred",[])+cfg.get("timing",[]))<=set(cfg["parents"])
    common_code={"confirmation_gate.py","research_limit.py","study.py","verify_run.py","env.sh","control.py","launch.py","runio.py"}
    sources=sorted({Path(path).resolve(),E/cfg["decision"],E/cfg["program"],
                    *(E/k for k in cfg.get("code",[])),*(E/k for k in common_code)})
    if cfg.get("design"):
        sources.append(E/cfg["design"])
    assert all(E in p.resolve().parents and p.exists() for p in sources)
    code={str(p.relative_to(E)):sha(p) for p in sources}
    samples={k:sha(manifest(k,cfg)) for k in cfg["samples"]}
    cfg_hash=digest([cfg,samples,code,receipts])
    with lock("registration",wait=True):
        window.admit(R,window.CPU_RESERVE)
        additional=0
        if (R/"state/active.json").is_file():
            live=get(R/"state/active.json")
            additional=live["reserve_bytes"] if live["status"]=="running" else 0
        before=disks(additional+cfg["reserve_bytes"],enforce=True)
        assert not (INDEX/(name+".json")).exists()
        run=cmd(TOOLPY,"-B",str(ROOT/"tools/register_run.py"),"--new-id","--host","gpu41")
        root=TASKS/run
        root.mkdir()
        args=[sys.executable,"-B","-u",str(E/cfg["program"])]
        if cfg["program"] in ("paired.py","offsets.py"):
            assert "A" in samples and "calibration" in samples
            args+=["--eval",str(manifest("A")),"--cal",str(manifest("calibration")),
                   "--pred",*select_paths(cfg["pred"]),"--out",str(root/"out")]
            if cfg["program"]=="paired.py":
                args+=["--design",str(E/cfg["design"])]
                if cfg.get("allow_extra",False):
                    args+=["--allow-extra-arms"]
                if cfg.get("timing"):
                    assert "latency_A" in samples
                    args+=["--timing-manifest",str(manifest("latency_A")),
                           "--timing",*select_paths(cfg["timing"],"timings.jsonl")]
        else:
            args+=[str(root/"study.json")]
        with tarfile.open(root/"sources.tar.gz","x:gz") as tar:
            for file in sources:
                tar.add(file,arcname=str(file.relative_to(ROOT)),recursive=False)
        snap=sha(root/"sources.tar.gz")
        state=dict(name=name,run_id=run,utc=now(),head=HEAD,config_hash=cfg_hash,config=cfg,
                   snapshot=snap,parents=parent_ids,receipts=receipts,command=args,code=code,samples=samples,
                   environment=sha(R/"provenance/assets.json"),before=before)
        put(root/"study.json",state,new=True)
        (root/"worktree.patch").write_bytes(sp.check_output(["git","diff","HEAD","--binary"],cwd=ROOT))
        put(INDEX/(name+".json"),dict(run_id=run,status="running",started=now(),pid=os.getpid()),new=True)
    return state


def execute(path):
    info0=cpu_new(path)
    name=info0["name"];root=TASKS/info0["run_id"]
    cfg=info0["config"]
    print(now(),name,root,flush=True)
    started=time.monotonic()
    status="failed";error=None;outputs={};rc=None
    try:
        with (root/"stdout.log").open("xb") as out:
            check_stop()
            window.admit(R,window.CPU_RESERVE)
            rc=sp.run(info0["command"],stdout=out,stderr=sp.STDOUT,cwd=E,timeout=window.remaining()).returncode
        if rc:
            raise RuntimeError(f"returncode {rc}")
        base=root/"out"
        assert all((base/x).is_file() for x in cfg["outputs"])
        if cfg["program"] in ("paired.py","offsets.py"):
            audit=get(base/"audit.json")
            for x in audit["inputs"]+audit["outputs"]:
                assert sha(x["path"])==x["sha256"]
        if cfg["program"]=="paired.py":
            assert audit["scorer"]["sha256"]==info0["code"][cfg["program"]]
            result=get(base/"summary.json")
            assert result["split"]=="A" and result["resamples"]==2000 and result["seed"]==42
            assert result["design"]==get(E/cfg["design"])
            assert {r["dataset"] for r in result["quality"]}=={"VisA","MVTec"}
        assert all(sha(E/s)==h for s,h in info0["code"].items())
        assert all(sha(manifest(s,cfg))==h for s,h in info0["samples"].items())
        outputs={str(p.relative_to(root)):{"sha256":sha(p),"bytes":p.stat().st_size}
                 for p in sorted(base.rglob("*")) if p.is_file()}
        status="passed"
    except BaseException:
        error=traceback.format_exc()
        print((root/"stdout.log").read_text()[-1800:],error,flush=True)
    receipt=dict(status=status,run_id=root.name,utc=now(),seconds=time.monotonic()-started,
                 error=error,rc=rc,output_log=sha(root/"stdout.log"),config_hash=info0["config_hash"],
                 outputs=outputs,after=disks())
    put(root/"receipt.json",receipt,new=True)
    reg=dict(**common(info0,root),kind=cfg["kind"],status=status,phase=name,
             parent_run_ids=info0["parents"],working_tree_hash=info0["snapshot"],snapshot_uri=uri(root/"sources.tar.gz"),
             command="source env.sh && "+shlex.join(info0["command"]),config_hash=info0["config_hash"],
             hardware="gpu41 AMD EPYC 7742 CPU",gpu_hours=0,split=list(info0["samples"]),samples=info0["samples"],
             evaluator_revision=digest(info0["code"]),
             acceptance=dict(elapsed_s=receipt["seconds"],receipt=sha(root/"receipt.json"),exit_code=rc,
                             files=len(outputs),summary=outputs.get("out/summary.json"),reason=error),
             evidence=[dict(uri=uri(root/x),retention="key",state="available",sha256=sha(root/x),
                            size_bytes=(root/x).stat().st_size) for x in ("study.json","receipt.json","stdout.log","sources.tar.gz")])
    with lock("registration",wait=True):
        register_record(root,reg)
        put(INDEX/(name+".json"),dict(run_id=root.name,status=status,finished=now(),receipt=sha(root/"receipt.json")))
    print(now(),status,round(receipt["seconds"],2),len(outputs),flush=True)
    if status!="passed":
        raise SystemExit(1)
    return root


if __name__=="__main__":
    for item in sys.argv[1:]:
        check_stop()
        with lock("timing",shared=True):
            execute(Path(item))
