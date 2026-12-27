"""D53b. Replay all benchmark and warm-up events and reconstruct ordered outputs."""
import numpy as np
from common import expired,parent_file,read_jsonl
from contrast.score import P
from evidence.verify import groups
from nativerange.dense import TARGET,TILE_ALL
from nativerange.live import paths
from reexpand.audit import verify,truth,fractions,complexity,output
from reservoir.audit_live import records,results
from reviewpath.audit import reconstruct
from scorecard import parents,read
from accelerated.verify import exclusive


def account(v,r,tile_override=None):
    n=(r.side//14)**2
    tile=TILE_ALL[r.side] if tile_override is None else tile_override
    assert tile>0 and v["rounds"] in (1,2,3)
    work={1:64,2:320,3:320+n}[v["rounds"]]+18*int(v["flag"])
    early=3136*32 if r.begin else 0
    lookup=8*n*(work+4*tile**2)
    depth=r.end-r.begin
    positions=n*(r.stop-depth)+(784+3*r.k)*depth
    attention=(n+1)**2*(r.stop-depth)+(785+3*r.k)**2*depth
    assert (r.side,n,8,False)==(v["side"],v["queries"],v["size"],v["called"])
    assert (tile,work,early,lookup)==(v["tile"],v["work"],v["early"],v["lookup"])
    assert (positions,attention)==(v["layer_positions"],v["attention_pairs"])
    full=v["rounds"]==3
    return dict(patches=n,full_queries=work,dots=lookup+early,fp16_queries=0,recovered=0,
                fallback_full=int(full),full=int(full),rounds=v["rounds"],
                local_dots=4*n*8*tile**2+early)


def main():
    cost=parents()[0]
    lock=read(cost)
    live=lock["source"]
    uuid,samples=exclusive(live)
    assert uuid==lock["uuid"]
    info=read(live)
    choices=paths(info["jobs"])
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
    refs=(TARGET.name,"s784.b11")
    results("DINO53b",live,info,uuid,samples,items,logs,hardware,measures,refs,
            delivery="RGB to alarm and ordered int32[2048] on alert. All positive outputs reconstructed. Shared resident banks.")


if __name__=="__main__":
    main()
