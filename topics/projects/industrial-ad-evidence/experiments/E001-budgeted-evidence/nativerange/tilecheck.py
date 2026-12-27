"""D53d. Replay all benchmark and warm-up events and reconstruct ordered outputs."""
import numpy as np
from common import expired,parent_file,read_jsonl
from contrast.score import P
from evidence.verify import groups
from nativerange.dense import TARGET
from reexpand.audit import verify,fractions,complexity,output
from reservoir.audit_live import records,results
from reviewpath.audit import reconstruct
from scorecard import parents,read
from accelerated.verify import exclusive


from nativerange.verify_time import account
from nativerange.interleave import order,references,MENU,NEW,OLD
from smalltower.stream import cycle


def chronological(events,off,p,dev,keys):
    mapping={}
    start=off
    for phase,r,i in order(p,len(dev)):
        v=events[off]
        off+=1
        assert (v["product"],v["id"],v["arm"],v["phase"])==(p,dev[i]["id"],r.name,phase)
        key=phase,r.name,i
        assert key not in mapping
        mapping[key]=v
    for i in range(len(dev)):
        for phase in ("forward","reverse"):
            x=mapping[phase,NEW.name,i]
            y=mapping[phase,OLD,i]
            for key in ("id","score","cut","flag","ix","center","neighborhood","tap","style","digest"):
                assert x[key]==y[key]
    sorted_block=[mapping[phase,k,i] for phase,arms,items in cycle(dev,keys,p) for k in arms for i in items]
    assert len(sorted_block)==len(mapping)==off-start
    return sorted_block


def main():
    cost=parents()[0]
    lock=read(cost)
    live=lock["source"]
    uuid,samples=exclusive(live)
    assert uuid==lock["uuid"]
    info=read(live)
    choices=MENU
    routes={r.name:r for r in choices}
    keys=tuple(routes)
    assert list(keys)==info["keys"]==lock["keys"]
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
        baseline=references(info["jobs"],p,rows,h,refs)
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
            return account(v,routes[k],5 if k==NEW.name else None)
        block=chronological(events,off,p,dev,keys)
        count,data=records(block,0,dev,keys,p,audit)
        off+=count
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
    refs=(TARGET.name,NEW.name)
    results("DINO53d",live,info,uuid,samples,items,logs,hardware,measures,refs,
            delivery="RGB to alarm and ordered int32[2048] on alert. All positive outputs reconstructed. Shared resident banks.")


if __name__=="__main__":
    main()
