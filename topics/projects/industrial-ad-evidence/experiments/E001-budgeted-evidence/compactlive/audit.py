"""DINO44c. Check every scored event and every materialized pixel delivery."""
import numpy as np
from accelerated.verify import exclusive
from common import expired, parent_file, read_jsonl
from compactlive.paths import BASE, KEYS, OPTIONS, expected, sources
from contrast.score import P
from evidence.verify import groups
from reexpand.audit import account, complexity, fractions, output
from reexpand.service import verify
from reservoir.audit_live import records, results
from reviewpath.audit import reconstruct
from scorecard import parents, read, table
from smalltower.pairs import summarize


def counts(k,v):
    r,mode=OPTIONS[k]
    if mode=="EE":
        return account(v,r)
    short=r.k*4+(784-r.k)
    bounded=mode=="bound"
    assert (v["side"],v["queries"],v["size"],v["called"])==(784,short,8,False)
    assert v["rounds"] in ((1,2,3) if bounded else (1,))
    full=not bounded or v["rounds"]==3
    extra=0
    if v["flag"] and not full:
        extra=48 if r.k==98 else 18
    work=({1:64,2:320,3:320+short}[v["rounds"]] if bounded else short)+extra
    local=49*64*128 if bounded else 0
    lookup=work*short*8+local
    early=784*4*8*4
    assert (v["tile"],v["full"],v["work"],v["early"],v["lookup"])==(4*int(bounded),full,work,early,lookup)
    assert v["layer_positions"]==3136*3+short*(r.stop-3)
    assert v["attention_pairs"]==3137**2*3+(1+short)**2*(r.stop-3)
    return dict(patches=short,full_queries=work,dots=lookup+early,fp16_queries=0,recovered=0,
                fallback_full=int(full and bounded),full=int(full),rounds=v["rounds"],local_dots=local+early)


def measure(p,rows,g,baseline,jobs):
    score=jobs[1]
    _,compact=sources(jobs)
    out={}
    for k,(r,mode) in OPTIONS.items():
        ee=mode=="EE"
        src=score if ee else compact[r][1]
        prefix=r.name if ee else "CC.raster"
        s,ix,pt=baseline[k][:3]
        with np.load(parent_file(src,p+".npz")) as z:
            for name,value in [("s",s),("ix",ix),("point" if ee else "pt",pt)]:
                np.testing.assert_array_equal(z[prefix+"."+name],value)
            data=z[prefix+".quality"][:,1] if ee else z[prefix+".q"]
        info,a,_,mass=summarize(s,g,rows)
        tiny=np.asarray([v["tiny"] for v in rows[16:]],bool)
        for i,size in enumerate((512,2048)):
            for j,key in enumerate(("joint","half","capture")):
                value=data[tiny,i,j]
                info[key+str(size)]=(a[16:len(rows)][tiny]@value)/(tiny.sum() if j==2 else 1.)
                info["m14_"+("hit","half","cover")[j]+str(size)]=mass@value/len(value)
        out[k]=info
    return out


def breakdown(logs):
    by=[]
    for k in KEYS:
        for p in (*P,"all"):
            d=[a for a in logs if a["arm"]==k and (p=="all" or a["product"]==p)]
            ms=np.asarray([[r["forward"],r["reverse"]] for r in d])
            y=np.asarray([r["alert"] for r in d],bool)
            n=len(d)
            for role,mask in [("all",np.ones(n,bool)),("alert",y),("silent",~y)]:
                if not mask.any():
                    continue
                z=ms[mask]
                by.append(dict(arm=k,product=p,group=role,items=mask.sum(),mean_ms=z.mean(),
                          forward=z[:,0].mean(),reverse=z[:,1].mean(),p95=np.percentile(z,95),
                          cpu_ms=np.array([v["cpu_ms"] for v in d])[mask].mean(),
                          dots=np.array([v["dots"] for v in d])[mask].mean(),
                          local_dots=np.array([v["local_dots"] for v in d])[mask].mean(),
                          **{"round"+str(j):np.sum(np.array([v["rounds"] for v in d])[mask]==j) for j in (1,2,3)}))
    table("breakdown.csv",by)


def main():
    run=parents()[0]
    uuid,nobs=exclusive(run)
    info=read(run)
    assert not info["probe"] and info["batch"]==1 and info["warm"]==10 and info["keys"]==list(KEYS)
    assert info["options"]=={k:[r.name,h] for k,(r,h) in OPTIONS.items()}
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==1072*len(KEYS)
    logs=[];items=[];hardware=[];measures={};off=0
    for p in P:
        expired()
        rows,h,g,refs=groups(p)
        ids=[r["id"] for r in rows+h]
        refids=[r["id"] for r in refs]
        dev=rows[16:]
        meta=read(run,p+".json")
        assert meta["train"]==ids[:16] and meta["refs"]==refids and meta["ids"]==ids[16:len(rows)]
        baseline=expected(p,ids,refids,info["jobs"])
        measures[p]=measure(p,rows,g,baseline,info["jobs"])
        for k in KEYS:
            np.testing.assert_array_equal(meta["setup"][k],baseline[k][0][:16])
        outputs=reconstruct(p,run)
        cache={};seen=set()
        hardware.append(dict(product=p,unique_lists=len(outputs),resident_mib=meta["resident_mib"],
                    fit_ms=1000*meta["fit"]["seconds"],build_ms=1000*meta["build"]["seconds"]))
        def audit(k,v,i):
            verify(v,baseline[k],i)
            return counts(k,v)
        off,data=records(events,off,dev,KEYS,p,audit)
        for i,r in enumerate(dev):
            mask=fractions(r)
            for k in KEYS:
                logs.append(output(p,r,k,data[k,i],mask,outputs,cache,seen))
            for keep in (98,392):
                a=data[str(keep)+".CC",i][-1]
                b=data[str(keep)+".bound",i][-1]
                for name in ("score","ix","cut","center","flag","style","digest","tap","neighborhood"):
                    assert a[name]==b[name]
        assert seen==set(outputs)
        items+=dev
        print(p,off,len(seen),flush=True)
    assert off==len(events)
    complexity(KEYS,logs)
    breakdown(logs)
    refs=(BASE.name,"98.EE","392.EE","98.CC","392.CC")
    results("DINO44c",run,info,uuid,nobs,items,logs,hardware,measures,refs,
        delivery="Live RGB to alert plus ordered 2048 int32s on positive. Full and bound CC exact. Shared process peak.")


if __name__=="__main__":
    main()
