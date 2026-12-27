"""DINO37e/f. Replay every request, check exact score, layout work and returned pixels."""
import csv
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl
from contrast.score import P
from evidence.verify import groups,mask_pixels
from reexpand.service import index,truth,verify
from reservoir.audit_live import records,logentry,results
from reviewpath.audit import reconstruct,pairs
from scorecard import parents,read,table
from smalltower.service import TILES
from subpatch.fixed import BUDGET


def account(v,r):
    n=(r.side//14)**2
    tile=0 if r.side==504 else TILES[r.side]
    assert v["rounds"] in ((1,2,3) if tile else (1,))
    full=not tile or v["rounds"]==3
    work={1:64,2:320,3:320+n}[v["rounds"]]+18*int(v["flag"]) if tile else n
    early=3136*32 if r.begin else 0
    lookup=8*n*(work+4*tile**2)
    depth=r.end-r.begin
    positions=n*(r.stop-depth)+(784+3*r.k)*depth
    attention=(n+1)**2*(r.stop-depth)+(785+3*r.k)**2*depth
    assert (r.side,n,8,False)==(v["side"],v["queries"],v["size"],v["called"])
    assert (tile,work,early,lookup)==(v["tile"],v["work"],v["early"],v["lookup"])
    assert (positions,attention)==(v["layer_positions"],v["attention_pairs"])
    return dict(patches=n,full_queries=work,dots=lookup+early,fp16_queries=0,recovered=0,
                fallback_full=int(full and tile>0),full=int(full),rounds=v["rounds"],
                local_dots=4*n*8*tile**2+early)


def decode(score):
    values={p:{} for p in P}
    with parent_file(score,"by.csv").open() as f:
        for row in csv.DictReader(f):
            if row["shape"]!="inverse":
                continue
            k=row["route"]
            d=values[row["product"]]
            assert k not in d and row["arm"]==k+".inverse"
            d[k]={name:float(x) for name,x in row.items()
                   if name.startswith(("m14","roc","win","tie","auc","cut","half","capture"))
                   or name in ("tp","fp","micro")}
            for area in BUDGET:
                d[k]["joint"+str(area)]=float(row["hit"+str(area)])
    return values


def fractions(r):
    if not r["tiny"]:
        return None
    y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
    assert len(y)==r["mask_pixels"]>0 and r["label"]
    return 1024*y+x


def output(p,r,k,entries,mask,outputs,cache,seen):
    v=entries[-1]
    z=None
    if v["flag"]:
        assert v["digest"] in outputs
        pixels=pairs(v,outputs,cache)
        seen.add(v["digest"])
        if mask is not None:
            hits=np.isin(pixels,mask,assume_unique=True).cumsum()
            z=hits[np.asarray(BUDGET)-1]/len(mask)
    rec=logentry(p,r,k,entries,z)
    rec.update({a:v[a] for a in ("layer_positions","attention_pairs","lookup","early")})
    return rec


def complexity(keys,logs):
    out=[]
    for k in keys:
        d=[v for v in logs if v["arm"]==k]
        fields=("layer_positions","attention_pairs","early","lookup","dots","full_queries")
        out.append(dict(arm=k,**{a:np.mean([v[a] for v in d]) for a in fields},
             **{"round"+str(j):sum(v["rounds"]==j for v in d) for j in (1,2,3)}))
    table("complexity.csv",out)


def main():
    run,score=parents()[:2]
    uuid,nobs=exclusive(run)
    info=read(run)
    choices=index(info["jobs"])
    routes={r.name:r for r in choices}
    keys=tuple(routes)
    assert list(keys)==info["keys"] and len(keys)==len(choices)
    assert not info["probe"] and info["batch"]==1 and info["warm"]==10
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==1072*len(keys)
    measures=decode(score)
    off=0
    logs=[];items=[];hardware=[]
    for p in P:
        expired()
        rows,h,_,refs=groups(p)
        dev=rows[16:]
        ids=[r["id"] for r in rows+h]
        refids=[r["id"] for r in refs]
        baseline=truth(p,choices,ids,refids)
        meta=read(run,p+".json")
        assert meta["train"]==ids[:16] and meta["refs"]==refids and meta["ids"]==ids[16:len(rows)]
        for k in keys:
            np.testing.assert_array_equal(meta["setup"][k],baseline[k][0][:16])
        outputs=reconstruct(p,run)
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
        items+=dev
        print(p,off,len(seen),flush=True)
    assert off==len(events)
    complexity(keys,logs)
    refs=("s588.b12","s672.b12","s784.b11","s784.b12")
    results("DINO37e",run,info,uuid,nobs,items,logs,hardware,measures,refs,
            delivery="RGB to alarm and ordered int32[2048] on alert. Rebuilt all positive outputs. Shared resident banks.")


if __name__=="__main__":
    main()
