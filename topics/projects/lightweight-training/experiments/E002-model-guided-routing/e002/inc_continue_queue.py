"""Prepare a NEW E002 child wave. Inputs from the sealed discovery parent only."""
import argparse
from pathlib import Path

from . import inc_dispatch as dispatch
from .config import digest, run_dir
from .inc_resume import history
from .runlog import write_json


def paused(root, wave, reason):
    """Account explicitly for a stopped queue without editing the dispatch log."""
    path = root/"logs"/(wave+"-dispatch.log")
    assert reason and path.is_file()
    import json
    events = [json.loads(t) for t in path.read_text().splitlines() if t.startswith("{")]
    assert events[-1]["event"] == "wave-end" and events[-2]["complete"]
    queue = dispatch.read(root/"config"/(wave+".queue.json"))
    launched = {x["name"] for x in events if x["event"]=="start"}
    unstarted = sorted({j["name"] for j in queue["jobs"]}-launched)
    assert unstarted and set(unstarted) <= set(events[-1]["missing"])
    out = root/"logs"/(wave+"-pause.json")
    assert not out.exists()
    write_json(out,dict(stage=wave,reason=reason,dispatch=digest(path),
                        errors=events[-1]["errors"],unstarted=unstarted))


def entries(root, wave):
    x = history(root)
    assert root != x and digest(root/"config/all.json") == digest(x/"config/all.json")
    ids = dispatch.read(root/"config/all.json")
    assert len(ids)==len(set(ids))==360
    source = root/"dataset"
    supports = ("R1","R2")
    if wave in ("sender01","sender01b"):
        from . import inc_sender as w
        graph = w.data.design.index(x)
        names = [i for i,s in graph if s=="R1"]
        assert len(set(names))==len(names)==351 and set(names)<set(ids)
        assert len(w.data.index(x))==4212 and len(w.b8.index(x)[0])==2880
        for m in w.MODELS:
            for s in supports:
                yield "send"+m+s,"e002.inc_sender",source,[i for i in names if w.c2.anchor(i)==s],8,["--model",m,"--support",s]
    elif wave=="compete01":
        for s in supports:
            yield "compete"+s,"e002.inc_compete",source,ids,8,["--support",s]
    elif wave=="normalaxis01":
        from . import inc_normalaxis as a
        names = a.base.design.eligible_ids(x)
        assert len(set(names))==len(names)==351
        for m in a.base.MODELS:
            for s in supports:
                yield "axis"+m+s,"e002.inc_normalaxis",source,names,8,["--model",m,"--support",s]
    elif wave=="periphery01":
        from . import inc_periphery as p
        names = p.order(root)
        for m in p.MODELS:
            for s in p.SUPPORTS:
                yield "per"+m+s,"e002.inc_periphery",source,names,8,["--model",m,"--support",s]
    elif wave in ("history01","history01b"):
        for m in ("ad","qwen"):
            for s in supports:
                yield "prefix"+m+s,"e002.inc_history",source,ids,8,["--model",m,"--support",s]
    elif wave in ("spacing01","spacing01b"):
        from . import inc_spacing as w
        w.accepted(root)
        for m in ("ad","qwen"):
            for s in supports:
                yield "space"+m+s,"e002.inc_spacing",source,ids,8,["--model",m,"--support",s]
    else:
        raise ValueError(wave)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wave")
    p.add_argument("--pause-reason")
    args = p.parse_args()
    root = run_dir()
    if args.pause_reason:
        paused(root,args.wave,args.pause_reason)
        return
    assert dispatch.permitted()
    spec = dispatch.prepare(root,args.wave,list(entries(root,args.wave)))
    print(args.wave,len(spec["jobs"]),spec["source_hash"])


if __name__ == "__main__":
    main()
