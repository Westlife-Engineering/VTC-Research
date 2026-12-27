"""Read-only per-card closure evidence for the user-specified gpu41 occupancy script."""
from pathlib import Path
import json
import os
from datetime import datetime

from control import HOLD,SCRIPT,SESSION,disks,environment_ok,holding,hold_processes,now,occupied,smi


def arguments(pid):
    path=Path("/proc")/str(pid)
    try:
        if path.stat().st_uid!=os.getuid():
            return []
        return (path/"cmdline").read_bytes().decode(errors="replace").strip("\0").split("\0")
    except (PermissionError,FileNotFoundError,ProcessLookupError):
        return []


def current_log(path,block=32768):
    """Locate the latest actual supervisor start even after many measure cycles."""
    with path.open("rb") as stream:
        pos=stream.seek(0,2)
        chunk=b""
        while pos:
            n=min(pos,block)
            pos-=n
            stream.seek(pos)
            chunk=stream.read(n)+chunk
            lines=chunk.decode(errors="replace").splitlines()
            # Ignore a partial first line until its beginning is known.
            candidates=[i for i,s in enumerate(lines) if (pos==0 or i>0) and " START gpus=" in s]
            if candidates:
                result=lines[candidates[-1]:]
                assert " START gpus=0,1,2,3,4,5,6,7 " in result[0]
                assert not any(" STOP" in msg for msg in result)
                return result
    raise ValueError("no occupancy START found")


def supervisor_start(pid):
    boot,=[int(s.split()[1]) for s in Path("/proc/stat").read_text().splitlines() if s.startswith("btime ")]
    state=(Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()
    assert state[0] not in ("Z","T","X")
    return boot+int(state[19])/os.sysconf("SC_CLK_TCK")


def polling(pid):
    """Only the card_free loop (or its eight-card supervisor) sleeps five seconds."""
    path=Path("/proc")/str(pid)/"task"/str(pid)/"children"
    try:
        for child in path.read_text().split():
            if arguments(int(child)) in (["sleep","5"],["/usr/bin/sleep","5"]):
                return True
    except (FileNotFoundError,PermissionError,ProcessLookupError):
        pass
    return False


def status():
    assert environment_ok() and holding()
    assert not occupied("workers") and not occupied("scheduler")
    holders={pid:arguments(pid) for pid in hold_processes()}
    live=[pid for pid,a in holders.items() if str(SCRIPT) in a and a[-1]=="run"]
    assert len(live)==1
    messages=current_log(HOLD/"benchmark.log")
    started=datetime.strptime(messages[0][:19],"%Y-%m-%d %H:%M:%S").timestamp()
    assert abs(started-supervisor_start(live[0]))<10
    # The supervisor's default is to poll every GPU even when a busy card has no worker.
    env=(Path("/proc")/str(live[0])/"environ").read_bytes().split(b"\0")
    assert all(v==b"GPUS=0,1,2,3,4,5,6,7" for v in env if v.startswith(b"GPUS="))
    cards=[]
    for info in sorted(smi(),key=lambda x:x["index"]):
        i=info["index"]
        assert not (HOLD/f"gpu{i}.giveup").exists()
        pg=HOLD/f"gpu{i}.pgid"
        worker=int(pg.read_text()) if pg.is_file() else None
        if worker:
            assert holders[worker][-4:]==[str(SCRIPT),"card",str(i),info["uuid"]]
        app=[pid for pid,argv in holders.items() if any(v.endswith("/measure.py") for v in argv)
             and any(v.startswith(str(HOLD/f"gpu{i}")+"/") for v in argv)]
        active=[pid for pid in app if pid in info["pids"]]
        assert len(active)<=1 and len(app)<=1
        last=[s for s in messages if f" gpu{i} " in s]
        if worker:
            assert any(f" WORKER gpu{i} started" in s for s in last)
        if active:
            assert any(f" LAUNCH gpu{i} " in s for s in last)
            assert worker and os.getpgid(active[0])==worker
            why="holding"
        elif app:
            why="starting"
        elif info["pids"] and polling(worker or live[0]):
            why="worker_waiting" if worker else "supervisor_waiting"
        else:
            why="handover"
        cards.append(dict(index=i,uuid=info["uuid"],worker=worker,measure=app,status=why,
                          poll_pid=(worker or live[0]) if why.endswith("_waiting") else None,
                          others=len(info["pids"])-len(active),used_MiB=info["used"],
                          latest=last[-1] if last else None))
    assert [r["index"] for r in cards]==list(range(8)) and holding()
    return dict(utc=now(),session=SESSION,supervisor=live[0],watcher=occupied("watcher"),
                verified=all(r["status"] in ("holding","worker_waiting","supervisor_waiting") for r in cards),
                last_start=messages[0],cards=cards,disks=disks(enforce=True))


if __name__=="__main__":
    print(json.dumps(status(),sort_keys=True))
