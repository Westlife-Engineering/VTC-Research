"""Recover an E002-triggered fast-turnover stop in the owner's existing supervisor."""
import json
import os
from pathlib import Path
import threading
import time

from . import deep_gpu as gpu


def caused_by_handoffs(history,records,card,uid,pid):
    ends = [s for s in history if f" END gpu{card} " in s]
    recent = [j for j in records if j["event"]=="acquired" and j["card"]==card][-5:]
    return (len(ends)>=5 and all(" rc=143 after " in s for s in ends[-5:]) and
            len(recent)==5 and all(j["uuid"]==uid and j["benchmark_pid"]==pid and
            j["restored_as"]=="benchmark" and len(j["previous"])==1 for j in recent) and
            len({j["previous"][0] for j in recent})==5)


def resume_if_ours(lease,start):
    card,uid = lease.card,lease.uid
    bench = gpu.BENCH
    flag = bench/f"gpu{card}.giveup"
    if not lease.worker or not flag.is_file() or flag.is_symlink():
        return False
    pid,stamp = lease.worker
    owner = os.getuid()
    metadata = flag.stat()
    if not (metadata.st_uid==owner and metadata.st_size==0 and metadata.st_mtime>=start
            and not Path(f"/proc/{pid}").exists() and lease.recovery.is_file()
            and json.loads(lease.recovery.read_text())==dict(card=card,uuid=uid,pid=pid,start=stamp)):
        return False
    marker = bench/f"gpu{card}.pgid"
    if marker.exists() and (marker.is_symlink() or marker.stat().st_uid!=owner or int(marker.read_text())!=pid):
        return False
    with (bench/"benchmark.log").open("rb") as f:
        f.seek(max(0,f.seek(0,2)-200000))
        lines = f.read().decode(errors="replace").splitlines()
    log = [line for line in lines if f" gpu{card} " in line]
    if not log or not log[-1].endswith(f"GIVEUP gpu{card} five start-up failures in a row"):
        return False
    folder = lease.root/"logs"
    records = [json.loads(s) for s in (folder/"gpu-dispatch.jsonl").read_text().splitlines() if s.endswith("}")]
    if not caused_by_handoffs(log,records,card,uid,pid):
        return False
    supervisor = any((p:=gpu.process(d.name)) and p[0]==["bash",gpu.BENCH_SCRIPT,"run"] and p[2] not in ("T","Z")
                     for d in Path("/proc").iterdir() if d.name.isdigit())
    if not supervisor:
        return False
    current,free,apps = gpu.snapshot()[card]
    if current!=uid or apps or free<20500 or gpu.parent(card,uid) or flag.stat()!=metadata:
        return False
    archive = folder/f"fast-return-{card}-{pid}-{time.time_ns()}.giveup"
    flag.rename(archive)
    gpu.note(lease.root,"resume-supervisor",card=card,uuid=uid,old=pid,marker=archive.name)
    return True


def release(lease):
    """Run only while restoring this lease. Never start or signal another user's process."""
    stop = threading.Event()
    start = time.time()-1
    def guard():
        while not stop.wait(.75):
            try:
                if resume_if_ours(lease,start):
                    break
            except (OSError,ValueError,KeyError) as exc:
                gpu.note(lease.root,"resume-check-error",card=lease.card,reason=str(exc))
                break
    watch = threading.Thread(target=guard,daemon=True)
    watch.start()
    try:
        lease.restore()
    finally:
        stop.set()
        watch.join()
