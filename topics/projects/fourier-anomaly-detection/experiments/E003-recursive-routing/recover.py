"""Inspect a stalled controller and reconcile only if all child leases are gone.

A process lost without a recorded exit code cannot be retroactively accepted. A
fresh retry receives a distinct ID pointing to this attempt. No PID is signalled.
"""
import argparse
import datetime as dt
import os
from pathlib import Path
import sys
import time
from control import R,lock,occupied,now,ensure_hold,get,put,smi,event,sha
from launch import TASKS,FROZEN,ACTIVE


def reconcile(name,mark):
    folder=TASKS/get(FROZEN/(name+".json"))["run_id"]
    with lock("recovery"),lock("scheduler"),lock("workers"):
        state=get(folder/"state.json")
        assert state["status"]=="running" and state["run_id"]==folder.name
        devices=smi()
        pids={p for card in devices for p in card["pids"]}
        found=[]
        for path in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                if path.stat().st_uid==os.getuid() and str(folder/"frozen.json").encode() in path.read_bytes().split(b"\0"):
                    found.append(path.parent.name)
            except (ProcessLookupError,FileNotFoundError,PermissionError):
                continue
        assert not found,"live worker "+str(found)
        ensure_hold()
        logs=[]
        for launch in sorted(folder.glob("attempt-*/shard-*/launch.json")):
            loc=launch.parent
            pid=get(loc/"pid.json")["pid"] if (loc/"pid.json").exists() else None
            assert pid not in pids
            done=loc/"done.json"
            obs="complete-no-exit-code" if done.exists() else "missing-receipt"
            if done.exists():
                for filename,signature in get(done)["files"].items():
                    if not Path(filename).exists() or sha(filename)!=signature["sha256"]:
                        obs="checksum-failed"
            init=dt.datetime.fromisoformat(get(launch)["utc"]).timestamp()
            latest=max((f.stat().st_mtime for f in loc.iterdir() if f.is_file()),default=init)
            logs.append(dict(pid=pid,card=get(launch)["card"],rc=None,observation=obs,
                      observed_seconds=max(0,latest-init),path=str(loc)))
        print(logs,flush=True)
        if mark:
            state.update(status="incomplete",reason="controller orphan; no conclusive exit evidence",workers=logs,
                         gpu_hours=sum(t["observed_seconds"] for t in logs)/3600,
                         usage_note="lower bound by per-shard logged time; final exit unknown",finished=now())
            witness = R/"provenance"/(name+"-orphan-end.json")
            if witness.is_file():
                bound = get(witness)
                assert bound["active"]["run_id"] == folder.name and bound["holding"]
                assert bound["launch"] == [sha(x) for x in sorted(folder.glob("attempt-*/shard-*/launch.json"))]
                assert state["started"] <= bound["utc"] <= state["finished"]
                state["worker_release_bound"] = dict(sha256=sha(witness), utc=bound["utc"],
                        note="Lease release only bounds end times. No successful exit is inferred.",
                        receipts={str(p.relative_to(folder)):sha(p) for p in sorted(folder.glob("attempt-*/shard-*/done.json"))})
            put(folder/"state.json",state)
            put(ACTIVE,state)
            event("orphan-sealed",name_id=name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--mark-incomplete",action="store_true")
    a=p.parse_args()
    reconcile(a.name,a.mark_incomplete)
