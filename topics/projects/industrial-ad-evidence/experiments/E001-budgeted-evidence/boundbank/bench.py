"""DINO15a. Interleaved paired changes to upper-bound construction only."""
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import stamp,timed
from boundbank.bank import Shared,METHODS,SEED,LIMITS,KEYS
from common import OUT,save,expired
from contrast.score import P
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.encoder import Small
from smalltower.resize import Tiles
from smalltower.search import summarize,feature,MARGIN
from smalltower.score import load as maps
from timing import observe,stat

ARMS=(*METHODS,*(k+".cheap" for k in METHODS[1:]))


def measure(bank,x,cheap):
    torch.cuda.reset_peak_memory_stats()
    base=torch.cuda.memory_allocated()
    start=stamp()
    v,w,n,k=bank.run(x,cheap)
    score=float(summarize(v))
    ms=(stamp()-start)*1.e-6
    peak=torch.cuda.max_memory_allocated()-base
    return dict(raw=score,ms=ms,work=w,rounds=n,last=k,extra_peak=peak),v


def product(tower,p,side,curve,prior,out):
    rows,h,g,refs=groups(p)
    ids=[r['id'] for r in rows]
    parent=read(prior,p+".json")
    run=read(curve)["index"][p][str(side)]
    design=read(run,"design.json")
    assert ids==parent["order"] and design["ids"]==ids+[r['id'] for r in h]
    assert design["refs"]==[r['id'] for r in refs]
    truth=maps(run,"half",side)[:len(rows),-1,2]
    images=list(map(load_rgb,refs))
    extract=lambda:torch.stack([feature(tower,side,im) for im in images])
    ref,cost=timed(extract)
    banks={};setup=[]
    for name in METHODS:
        base=torch.cuda.memory_allocated()
        b,d=timed(lambda:Shared(ref,name))
        banks[name]=b
        full,extra=b.storage()
        setup.append(dict(product=p,arm=name,setup_ms=d["seconds"]*1000,
            full=full,extra=extra,peak_over_base=d["peak_mib"]*2**20-base))
    indices={k:b.indices.tolist() for k,b in banks.items() if hasattr(b,"indices")}
    assert all(len(set(v))==KEYS and min(v)>=0 and max(v)<len(b.keys) for v in indices.values())
    assert banks["t4"].tile[4][-1].shape[-1]==KEYS
    scored={k:[] for k in ARMS}
    dev=[];worst=worst_gap=0.
    for i,r in enumerate(rows):
        expired()
        x=feature(tower,side,load_rgb(r))
        observed={}
        offset=i%len(ARMS)
        order=ARMS[offset:]+ARMS[:offset]
        for phase in (("fit",) if i<16 else ("forward","reverse")):
            events=[]
            for k in order:
                bank=banks[k.split(".")[0]]
                event,y=measure(bank,x,k.endswith(".cheap"))
                event.update(id=r["id"],product=p,arm=k,index=i,phase=phase)
                events.append((event,y))
            for e,y in events:
                k=e["arm"]
                ix=torch.argsort(y,descending=True,stable=True)[:2]
                e.update(loc=ix.tolist(),values=y.index_select(0,ix).tolist())
                if k in observed:
                    assert all(e[t]==observed[k][t] for t in ("raw","loc","values","work","rounds","last"))
                else:
                    observed[k]=e
                    scored[k].append(e["raw"])
                print(json.dumps(e,allow_nan=False),file=out)
                if i>=16:
                    dev.append(e)
            order=order[::-1]
        q=F.normalize(x.float().view(-1,384),dim=-1)
        old=torch.tensor(truth[i].copy(),device=q.device).view(-1)
        dense=banks["all"].whole(q)
        worst=max(worst,float((dense-old).abs().max()))
        for k,b in banks.items():
            if k!="all":
                worst_gap=max(worst_gap,float((dense-b.bound(q,4)).max()))
            worst=max(worst,abs(scored[k][-1]-parent["scores"]["all"][i]))
        assert worst<2e-6 and worst_gap<MARGIN
        if i%50==0:
            print(p,i,len(rows),worst,worst_gap,flush=True)
    save(p+".json",dict(ids=ids,reference=[r["id"] for r in refs],source=run,cost=cost,
        indices=indices,setup=setup,scores=scored,error=worst,gap=worst_gap))
    return dev,setup,worst,worst_gap


@torch.inference_mode()
def main():
    asset,curve,pixels,bounds,prior=parents()[:5]
    side=int(sys.argv[1])
    assert side in (784,896) and side in read(pixels)["usable"] and read(bounds)["curves"]==curve
    old=read(prior)
    assert old["side"]==side and old["curve"]==curve and old["asset"]==asset
    assert old["margin"]==MARGIN and tuple(old["schedule"]["t4"][1])==LIMITS
    pool=Tiles(4)
    dev=[];setup=[];audit=[]
    try:
        with observe(),(OUT/"timing.jsonl").open("x") as out:
            tower=Small(asset)
            tower.resize=pool
            for p in P:
                events,bank,worst,gap=product(tower,p,side,curve,prior,out)
                dev+=events;setup+=bank;audit.append((worst,gap))
    finally:
        pool.close()
    assert len(dev)==len(ARMS)*1012
    summary=[]
    for k in ARMS:
        group=[e for e in dev if e["arm"]==k]
        summary.append(dict(arm=k,**stat([e["ms"] for e in group]),
            mean_refine=np.mean([e["work"] for e in group]),first=sum(e["last"]==64 for e in group),
            second=sum(e["last"]==256 for e in group),full=sum(e["last"]==(side//14)**2 for e in group)))
        print(k,summary[-1],flush=True)
    table("summary.csv",summary)
    table("setup.csv",setup)
    save("summary.json",dict(asset=asset,side=side,prior=prior,curve=curve,arms=ARMS,
        max_error=max(e for e,_ in audit),gap=max(g for _,g in audit),seed=SEED,limits=LIMITS,
        margin=MARGIN,keys=KEYS,products=P,requests=len(dev),batch=1,warmfit=16,
        scope="Synchronized GPU features to host score. Per image rotated order and reverse. IDs checked outside timer."))


if __name__=="__main__":
    main()
