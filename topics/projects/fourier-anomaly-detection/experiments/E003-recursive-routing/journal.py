"""Write a compact, atomic, restartable decision. The immutable past lives alongside it."""
import argparse
from pathlib import Path
from control import R,now,get,put,sha,disks,holding,occupied,hold_processes,smi,lock
from launch import FROZEN,TASKS


def live():
    return {k:get(TASKS/get(p)["run_id"]/"state.json")["status"]
            for p in sorted(FROZEN.glob("*.json")) for k in (p.stem,)}


def write(stamp,decision,negative,open_questions,next_step,candidates=(),stalled=0):
    with lock("journal"):
        b=R/"state/opened-B.json"
        status=live()
        record=dict(utc=now(),stamp=stamp,decision=decision,candidates=list(candidates),
                    negative=negative,questions=open_questions,todo=next_step,stagnation=stalled,
                    roles="A retrospective; B conditional once; no C",
                    sealed=not b.exists(),opened_record=sha(b) if b.exists() else None,
                    jobs=status,active=[n for n,x in status.items() if x=="running"],disks=disks(),
                    gpu_occupancy=smi(),scheduler=occupied("scheduler"),job_lock=occupied("workers"),
                    benchmark=holding(),benchmark_processes=hold_processes())
        put(R/"state/history"/(stamp+".json"),record,new=True)
        put(R/"state/decision.json",record)


if __name__=="__main__":
    q=argparse.ArgumentParser()
    for k in ("stamp","decision","negative","open_questions","next_step"):
        q.add_argument(k)
    q.add_argument("--candidates",nargs="+",default=[])
    q.add_argument("--stalled",type=int,default=0)
    write(**vars(q.parse_args()))
