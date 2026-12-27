"""D63b. Replay all benchmark and warm-up events and reconstruct ordered outputs."""
import numpy as np
from common import expired,parent_file,read_jsonl
from contrast.score import P
from evidence.verify import groups
from represent.live import paths
from represent.score import make
from represent.geometry import SIZES
from productmix.upper import load_csv
from reexpand.audit import verify,truth,fractions,complexity,output,account
from reservoir.audit_live import records,results
from reviewpath.audit import reconstruct
from scorecard import parents,read
from accelerated.verify import exclusive


def main():
    live,prior=parents()[:2]
    uuid,samples=exclusive(live)
    fixed={(int(r["k"]),r["template"]):r for r in load_csv(prior,"global_phases")
            if r["mode"]=="paired" and r["phase"]=="0" and r["rule"]=="T16"}
    info=read(live)
    choices=paths(info["jobs"])
    routes={r.name:r for r in choices}
    keys=tuple(routes)
    assert list(keys)==info["keys"] and info["jobs"]==read(prior)["jobs"]
    assert not info["probe"] and info["batch"]==1 and info["warm"]==10
    events=read_jsonl(parent_file(live,"latency.jsonl"))
    assert len(events)==info["events"]==1072*len(keys)
    off=0
    logs=[];items=[];hardware=[];measures={}
    for p in P:
        expired()
        rows,h,_,refs=groups(p)
        dev=rows[16:]
        ids=[r["id"] for r in rows+h]
        refids=[r["id"] for r in refs]
        baseline=truth(p,choices,ids,refids)
        meta=read(live,p+".json")
        assert meta["train"]==ids[:16] and meta["refs"]==refids and meta["ids"]==ids[16:len(rows)]
        for k in keys:
            np.testing.assert_array_equal(meta["setup"][k],baseline[k][0][:16])
        outputs=reconstruct(p,live)
        cache={};seen=set()
        hardware.append(dict(product=p,unique_lists=len(outputs),resident_mib=meta["resident_mib"],
                fit_ms=1000*meta["fit"]["seconds"],build_ms=1000*meta["build"]["seconds"]))
        def audit(k,v,i):
            verify(v,baseline[k],i)
            return account(v,routes[k])
        off,data=records(events,off,dev,keys,p,audit)
        for i,r in enumerate(dev):
            mask=fractions(r)
            for k in keys:
                logs.append(output(p,r,k,data[k,i],mask,outputs,cache,seen))
        assert seen==set(outputs)
        measures[p]={k:{} for k in keys}
        items+=dev
        print(p,off,len(seen),flush=True)
    assert off==len(events)
    complexity(keys,logs)
    refs=tuple(make(k,"parity").name for k in SIZES)
    for r in choices:
        old=fixed[r.k,r.template]
        batch=[d for d in logs if d["arm"]==r.name]
        for key,crit in (("tp",lambda d:d["positive"]),("fp",lambda d:not d["positive"]),("micro",lambda d:d["tiny"]),
                         ("half",lambda d:d.get("cover2048",0)>=.5)):
            assert sum(int(crit(d)) for d in batch if d["alert"])==float(old[key])
    results("DINO63b",live,info,uuid,samples,items,logs,hardware,measures,refs,
            delivery="RGB to alarm and ordered int32[2048] on alert. All positive outputs reconstructed. Shared resident banks.")


if __name__=="__main__":
    main()
