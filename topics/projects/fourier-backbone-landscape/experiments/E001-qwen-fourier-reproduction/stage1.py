"""Supervise native CLI subprocesses and enforce the pre-registered MME gate."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from summarize import read_run

D=Path("/root/autodl-tmp/vtc-lmms-clean")
E=Path("/root/vtc-lmms-clean")
logs=D/"logs"
deadline=1796241942 + 3*3600  # 2026-12-02 20:05:42 UTC preflight
baseline=17301471232
def budget():
    used=[int(s.split()[0]) for s in subprocess.check_output(["du","-sB1",E,D],text=True).splitlines()]
    if time.time()+40 >= deadline or used[0]>=8*2**30-64*2**20 or used[1]-baseline>=15*2**30-256*2**20:
        raise RuntimeError("Resource stop: "+repr(used))
def run(args):
    proc=subprocess.Popen(args,cwd=D,start_new_session=True)
    try:
        while proc.poll() is None:
            budget()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: pass
        if proc.returncode: raise RuntimeError(str(args))
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL)
def pair(tags, n):
    import collections
    out=[]
    for tag in tags:
        row,trace=read_run(tag)
        assert row["questions"]==n and row["peak_allocated_bytes"]>0
        current=collections.Counter((r["image"],tuple(r["grid"])) for r in trace)
        if out: assert current==prev and all(r["actual"]<r["original"] for r in trace)
        else: assert all(r["actual"]==r["original"] for r in trace)
        prev=current
        out.append(row)
    return out

if __name__=="__main__":
    while not (logs/"mme-w1/end").exists():
        workers=[]
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal(): continue
            try:
                argv=(entry/"cmdline").read_bytes().split(b"\0")
                if argv[1:3]==[b"-m",b"lmms_eval"] and (entry/"cwd").resolve()==D/"datasets":
                    workers.append(int(entry.name))
                if argv[1:2]==[b"src/run.sh"] and argv[2:3] in ([b"mme-w0"],[b"mme-w1"]):
                    workers.append(int(entry.name))
            except (FileNotFoundError,ProcessLookupError): pass
        try: budget()
        except RuntimeError:
            for pid in workers:
                try: os.kill(pid,signal.SIGTERM)
                except ProcessLookupError: pass
            raise
        if not workers and not (logs/"mme-w1/end").exists():
            raise RuntimeError("MME native process ended before both arms completed")
        time.sleep(15)
    budget()
    report=pair(["smoke-w0-r2","smoke-w1"],6)+pair(["mme-w0","mme-w1"],2374)
    scores=[sum(row["official_raw"][f"mme_{key}_score,none"] for key in ("perception","cognition")) for row in report[-2:]]
    mismatch=abs(scores[0]-2138.3)>40 or abs(scores[1]-2110.8)>40 or scores[1]>=scores[0]
    (logs/"stage1-gate.json").write_text(json.dumps({"mme_chat":scores,"simple_diagnostic":mismatch,"textvqa_permitted":not mismatch}))
    (logs/"stage1-summary.json").write_text(json.dumps(report,indent=2))
    if mismatch:
        tags=["simple-w0","simple-w1"]
        for tag,arm in zip(tags,["W0","W1"]):
            run(["bash","src/run.sh",tag,"mme",arm,"simple"])
        report+=pair(tags,2374)
    else:
        run(["/root/vtc-lmms-clean/env/bin/python","src/stage_data.py","textvqa"])
        tags=["textvqa-w0","textvqa-w1"]
        for tag,arm in zip(tags,["W0","W1"]):
            run(["bash","src/run.sh",tag,"textvqa_val",arm,"chat"])
        report+=pair(tags,5000)
    (logs/"stage1-summary.json").write_text(json.dumps(report,indent=2))
