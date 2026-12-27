"""Close an observed, unregistered interruption. This path cannot accept model results."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import socket
import sys
import time

import dispatch as d


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("--observed-at",required=True,help="UTC upper bound, worker already absent at this observation")
    ap.add_argument("--wrapper-exit",type=int,default=None,help="Optional observed supervisor shell result, never the worker code")
    a = ap.parse_args()
    assert __debug__ and socket.gethostname().split(".")[0]=="gpu39"
    assert re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-gpu39-[a-f0-9]{32}",a.run)
    out = d.ROOT/"runs"/a.run
    cfg = json.loads((out/"config.json").read_bytes())
    assert cfg["run_id"]==a.run and cfg["env"]["IED_OUT"]==str(out)
    assert cfg["cwd"]==str(d.HERE) and cfg["command"][0]==str(d.PY)
    assert not (d.HERE/"results/runs"/(a.run+".json")).exists()
    for name in ("attempt.json","artifacts.json","run.json","interruption.json"):
        assert not (out/name).exists()
    assert (out/"stdout.log").is_file() and cfg["source"]==d.digest(out/"source.json")
    assert all(d.digest(out/"source"/p)==h for p,h in json.loads((out/"source.json").read_bytes()).items())
    # Exclude a worker using the snapshot even if the supervisor has been reparented.
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        if path.parent.name==str(os.getpid()):
            continue
        try:
            cmd = path.read_bytes().split(b"\0")
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
        assert not any(s.startswith(str(out/"source").encode()+b"/") for s in cmd)
    t = dt.datetime.fromisoformat(a.observed_at)
    assert t.utcoffset()==dt.timedelta(0)
    start = dt.datetime.fromisoformat(cfg["start"])
    upper = (t-start).total_seconds()
    assert 0<upper<=1800 and t.timestamp()<=time.time()
    last = max(p.stat().st_mtime for p in out.rglob("*") if p.is_file())
    assert last<=t.timestamp()
    assert abs((time.monotonic()-float(cfg["env"]["IED_STOP_AT"])+1630)-(time.time()-start.timestamp()))<1
    tag = "unknown" if a.wrapper_exit is None else str(a.wrapper_exit)
    reason = ("dispatcher disappeared before registration (wrapper exit "+tag+
              ", worker exit unknown). Wall and GPU time are upper bounds at observed absence. Outputs excluded.")
    d.write(out/"interruption.json",dict(observed_until=t.isoformat(),recovered=d.utc(),wall_upper_s=upper,
            wrapper_exit=a.wrapper_exit,worker_exit=None,reason=reason,last_worker_file_mtime=last,
            close_command=sys.argv,close_sha=d.digest(Path(__file__)),dispatch_sha=d.digest(Path(d.__file__))))
    try:
        d.finalize(out,cfg,upper,None,reason,t.isoformat())
    except SystemExit as e:
        if e.code!=1 or not (d.HERE/"results/runs"/(a.run+".json")).exists():
            raise
    assert json.loads((out/"run.json").read_bytes())["status"]=="incomplete"


if __name__=="__main__":
    main()
