"""DINO47b. Replay requests, independently reconstruct all returned pixels and count paid queries."""
import csv
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl,save
from contrast.score import P
from evidence.verify import groups
from mergeheads.live import choices,load_gold,check
from reexpand.audit import fractions,output
from reexpand.stage import Route
from reservoir.audit_live import records,results
from reviewpath.audit import reconstruct
from scorecard import parents,read,table
from smalltower.service import TILES


def account(v,opt):
    rule,x,y=opt
    n=(y.side//14)**2
    tile=TILES[y.side]
    assert tile>0
    call=rule=="avg" or (rule=="12" and v["flag"])
    assert call==v["called"] and (tile,8,y.side,1+int(call))==(v["tile"],v["size"],v["side"],v["reads"])
    assert 1<=v["end_rounds"]<=3 and (1<=v["earlier_rounds"]<=3 if call else not v["earlier_rounds"])
    cost={0:0,1:64,2:320,3:320+n}
    steps=(v["end_rounds"],v["earlier_rounds"])
    work=sum(cost[a] for a in steps)+18*int(v["flag"])
    extra=3136*32*bool(y.begin)
    bound=4*tile**2*8*n*v["reads"]
    dots=8*n*work+bound
    assert (dots+extra,dots,extra,work,n)==(v["dots"],v["lookup"],v["early"],v["work"],v["queries"])
    compressed=784+3*y.k
    span=y.end-y.begin
    positions=n*(y.stop-span)+compressed*span
    attention=(n+1)**2*(y.stop-span)+(1+compressed)**2*span
    assert (positions,attention)==(v["layer_positions"],v["attention_pairs"])
    return dict(patches=n,full_queries=work,dots=dots+extra,fp16_queries=0,recovered=0,
                fallback_full=int(3 in steps),full=int(3 in steps),rounds=sum(steps),local_dots=bound+extra)


def expected(source,keys):
    stats={p:{} for p in P}
    with parent_file(source,"by.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["fold"]) or r["arm"] not in keys:
                continue
            data={k:float(r["T_"+k]) for k in ("tp","fp","micro","half512","half2048")}
            data.update({"joint"+b:float(r["T_hit"+b]) for b in ("512","2048")})
            data.update({k:float(r[k]) for k in ("m14","m14_half","m14_cover","roc05","roc05_half","win","tie")})
            stats[r["product"]][r["arm"]]=data
    assert all(set(v)==set(keys) for v in stats.values())
    return stats


def main():
    run,score=parents()[:2]
    uuid,nobs=exclusive(run)
    cfg=read(run)
    opts=choices()
    keys=tuple(opts)
    assert cfg["keys"]==list(keys) and cfg["inputs"][1]==score and cfg["warm"]==10 and cfg["batch"]==1
    probe=cfg["probe"]
    products=P[:1] if probe else P
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==cfg["events"]==len(keys)*(30 if probe else 1072)
    stats=expected(score,keys)
    items=[];logs=[];hardware=[];off=0
    for p in products:
        expired()
        rows,h,_,refs=groups(p)
        dev=rows[16:26] if probe else rows[16:]
        meta=read(run,p+".json")
        assert meta["ids"]==[r["id"] for r in dev] and meta["train"]==[r["id"] for r in rows[:16]]
        assert meta["refs"]==[r["id"] for r in refs] and meta["checks"]==102
        gold=load_gold(cfg["source"],p,rows,h,refs)
        for r,a in gold.items():
            np.testing.assert_array_equal(meta["setup"][r.name],a[0][:16])
        outputs=reconstruct(p,run)
        hardware.append(dict(product=p,resident_mib=meta["resident_mib"],unique_lists=len(outputs),
            build_ms=meta["build"]["seconds"]*1.e3,fit_ms=meta["fit"]["seconds"]*1.e3,checks=meta["checks"]))
        def replay(k,v,i):
            check(v,gold,k,i)
            return account(v,opts[k])
        off,data=records(events,off,dev,keys,p,replay)
        cache={};seen=set()
        for i,r in enumerate(dev):
            mask=fractions(r)
            for k in keys:
                obs=data[k,i]
                record=output(p,r,k,obs,mask,outputs,cache,seen)
                record.update({a:obs[-1][a] for a in ("reads","end_rounds","earlier_rounds")})
                logs.append(record)
        assert seen==set(outputs)
        items.extend(dev)
        print(p,off,len(outputs),flush=True)
    assert off==len(events)
    work=[]
    for k in keys:
        sub=[v for v in logs if v["arm"]==k]
        cost={a:np.mean([v[a] for v in sub]) for a in ("layer_positions","attention_pairs","dots","reads",
                                  "early","lookup","full_queries","end_rounds","earlier_rounds")}
        for group,condition in (("alert",True),("quiet",False)):
            t=[.5*(v["forward"]+v["reverse"]) for v in sub if bool(v["alert"])==condition]
            cost[group+"_count"]=len(t)
            cost[group+"_ms"]=np.mean(t) if t else None
        work.append(dict(arm=k,**cost))
    table("work.csv",work)
    if probe:
        save("summary.json",dict(inputs=parents(),uuid=uuid,samples=nobs,events=off,probe=True))
        return
    base=Route(784,11,3,11,392,"mean").name
    results("DINO47b",run,cfg,uuid,nobs,items,logs,hardware,stats,
            (base,"s784.b11","s588.b12","mean392.late.avgto11","mean392.open.avgto11","native.avgto11"),
            delivery="RGB to host alarm and positive int32[2048]. Verified order and pixels against dense D43a and D47a fold 0, threshold T. Calls mean additional B11 bank reads.")


if __name__=="__main__":
    main()
