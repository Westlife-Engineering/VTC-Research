"""Close the interrupted first retry using the surviving bytes and external exit observation."""
from collections import Counter
import gzip
import zlib
from common_eff import *
from matrix import attempts
from review import review, flags
from dispatch_eff import nv, snapshot, now

# Observed by the calling session. This is an upper bound, not an invented worker exit timestamp.
GONE_BY = 1797681010
LAUNCHER_RC = 143


def main():
    nv.nvmlInit()
    assert platform.node()=="gpu41" and not os.environ["CUDA_VISIBLE_DEVICES"]
    change, = (U/"relocation").iterdir()
    parent, = [p for p in attempts(U) if not (p/"exit.json").exists()]
    assert parent.name=="20261219T112941Z-gpu41-42ec4a07197946c286de74f20191820e"
    start=load(parent/"spawn.json")
    req=load(parent/"request.json")
    assert start["pid"]==2463116 and not (Path("/proc")/str(start["pid"])).exists()
    assert not (parent/"done.json").exists() and not snapshot(3)["pids"]
    original=parent/"raw.jsonl.gz"
    decoder=zlib.decompressobj(31)
    retained=decoder.decompress(original.read_bytes())
    assert not decoder.eof and retained.endswith(b"\n")
    rows=[json.loads(l) for l in retained.splitlines()]
    assert Counter(r["fixed"] for r in rows)=={0:440,1:480,64:341}
    polls=list(map(json.loads,(parent/"poll.jsonl").read_bytes().splitlines()))
    assert rows[-1]["after"]["utc"]<polls[-1]["utc"]<=GONE_BY<=time()
    # New, explicitly identified derivative. Never complete or rewrite the broken gzip stream.
    prefix=change/"surviving-prefix-only.jsonl.gz"
    with gzip.open(prefix,"xb",compresslevel=1) as out:
        out.write(retained)
    assert gzip.open(prefix,"rb").read()==retained
    verdicts=[]
    for n in req["job"]["lengths"]:
        series=[r for r in rows if r["fixed"]==n]
        a,b=series[0]["before"]["utc"],series[-1]["after"]["utc"]
        sub=[t for t in polls if a<=t["utc"]<=b]
        points=sub+[r[k] for r in series for k in ("before","after")]
        assert "instant" in flags(points,start["pid"])
        verdicts.append(dict(run=parent.name,parent=req["retry_of"],method=req["job"]["labels"][1],stage="main",
            fixed=n,attempt=req["rounds"][str(n)],card=3,uuid=req["devices"]["3"],pid=start["pid"],
            start=a,end=b,rows=len(series),warm=sum(r["warm"] for r in series),polls=len(sub),
            flags=sum(bool(p["reasons"]&232) for p in points),sw_cap_samples=sum(bool(p["reasons"]&4) for p in points),
            max_temp=max(p["temperature"] for p in points),min_sm=min(p["sm"] for p in points),
            max_sm=max(p["sm"] for p in points),max_load=max(p["load1"] for p in points),
            codes=dict(Counter(str(p["reasons"]) for p in points)),status="rejected",
            reason="instant,session_interrupted,no_final_counters",raw=ref(prefix),original=ref(original),
            incomplete=True))
    put(parent/"exit.json",dict(**start,exit_code=None,launcher_exit=LAUNCHER_RC,observed_worker_exit=False,
        end=GONE_BY,end_is_upper_bound=True,observed_utc=now(),gpu_h=(GONE_BY-start["start"])/3600,
        state=snapshot(3),poll=ref(parent/"poll.jsonl"),log=ref(parent/"process.log"),
        original=ref(original),recovered=ref(prefix)),pretty=True)
    put(parent/"health.json",dict(decisions=verdicts,exit=ref(parent/"exit.json"),utc=now()),pretty=True)
    companion=next(p for p in attempts(U) if p.name=="20261219T112941Z-gpu41-f635cacb053c4bea8447280caffca6a4")
    closed=review(companion)
    assert len(closed)==1 and closed[0]["status"]=="rejected" and closed[0]["reason"]=="instant"
    put(companion/"health.json",dict(decisions=closed,exit=ref(companion/"exit.json"),utc=now()),pretty=True)
    group,=[p for p in (U/"groups").iterdir() if not (p/"end.json").exists()]
    call=load(group/"start.json")
    assert call["stage"]=="main" and set(str(t[0]) for t in call["tasks"])=={"2","3"}
    receipt(change/"handover.json",dict(outcome="interrupted_before_exit_receipt",
        launcher_command=call["command"],group=ref(group/"start.json"),script=ref(__file__),
        log=ref(U/"dispatch_eff-105733.log"),launcher_exit=143,worker_exit=None,upper_bound_utc=GONE_BY,
        observed_rows=len(rows),interrupted=ref(parent/"health.json"),completed_peer=ref(companion/"health.json"),
        unaltered_raw=ref(original),preserved_prefix=ref(prefix),policy=ref(change/"policy.json")))
    print("closed",len(rows),[(v["fixed"],v["flags"]) for v in verdicts],closed[0]["flags"])


if __name__=="__main__":
    main()
