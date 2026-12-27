"""DINO29f1. Numeric replay plus matched resident-feature retrieval costs."""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from roles.data import load_rgb
from reservoir.bank import Packed
from reservoir.screen import panel
from scorecard import parents,read,table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.service import upload
from smalltower.stream import request,cycle
from subpatch.online import center,grid,local
from timing import stat,observe


def variants(side):
    big={280:2,392:2,588:3,784:4}[side]
    return {"eight":(8,8,big) if side>=588 else (8,0,0),
            "medium":(32,32,big),"large":(64,64,big),"cell":(64,64,1),
            "tiny":(64,8,big),"seed":(64,8,0),"dense":(64,0,0)}


def encode(prog,r):
    f,=upload(prog,device_rgb(load_rgb(r)))
    return F.normalize(f.float().view(-1,384),dim=-1)


def pack(prog,refs,options):
    values=torch.stack([encode(prog,r).view(-1,4,384) for r in refs])
    banks={}
    for k in (8,32,64):
        tiles=sorted({t for s,init,t in options.values() if init==k and t})
        banks[k]=Packed(values[:k].contiguous(),prog.side,tiles)
    return banks


def readout(q,banks,option,rule,lookup,mu,sd):
    size,init,t=option
    bank=banks[size]
    z,ix,work,rounds,full=bank.solve(q,rule,banks.get(init),t)
    raw=local(bank,q,ix,lookup)[0]
    v=torch.cat([z[None],ix.double(),raw.flatten().double()]).cpu().numpy()
    pair=v[1:3].astype(int)
    near=v[3:].reshape(2,9)
    pos=center(pair,bank.side//14,(near-mu)/sd)
    return dict(score=float(v[0]),ix=pair.tolist(),center=pos,work=work,rounds=rounds,full=full),near


def validate(job,low,p,prog,options,probe,log):
    rows,h,g,cfg,cube=panel(job,p)
    side=cfg["side"]
    n=side//14
    assert prog.side==side
    rule="g2" if side<588 else "far32"
    from reservoir.distances import extension
    refs=groups(p)[3]+extension(cfg["pool"],p)
    banks,setup=timed(lambda:pack(prog,refs,options))
    assert read(low,p+".json")["ids"]==cfg["ids"]
    with np.load(parent_file(low,p+".npz")) as a:
        ref={k:a[k] for k in a.files if k.startswith(("block8.0.","block32.0.","block64.0."))}
    lookup=grid(side)
    tab=lookup[0].cpu().numpy()
    sizes=(8,32,64)
    target={s:ref[f"block{s}.0.raw"] for s in sizes}
    norms={s:(np.mean(z[:16]),np.std(z[:16])) for s,z in target.items()}
    fields={s:cube[64:,:s].min(1) for s in sizes}
    dev=rows[16:26] if probe else rows[16:]
    encoded=[]
    for r in dev:
        expired()
        encoded.append(encode(prog,r))
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(setup=setup,ids=[r["id"] for r in dev],norms=norms,base_mib=base,
        sizes={k:dict(keys=b.keys.numel()*4,tile=b.bytes()) for k,b in banks.items()}))
    seen={}
    recorded={k:[] for k in options}
    for phase,order,perm in cycle(dev,tuple(options),p):
        for k in order:
            size,init,t=options[k]
            which="block"+str(size)+".0."
            for j in perm:
                expired()
                (v,near),cost=request(lambda q:readout(q,banks,options[k],rule,lookup,*norms[size]),encoded[j])
                assert v==seen.setdefault((k,j),v)
                i=16+j
                pair=ref[which+"ix"][i]
                diff=near-fields[size][i,tab[v["ix"]]]
                row=dict(product=p,id=dev[j]["id"],arm=k,phase=phase,index=j,**v,**cost,
                    err=abs(v["score"]-target[size][i]),near=float(abs(diff).max()),
                    pair=int(not np.array_equal(pair,v["ix"])),
                    center_diff=int(not np.array_equal(ref[which+"center"][i],v["center"])),
                    alarm_diff=int((v["score"]>target[size][:16].max())!=(target[size][i]>target[size][:16].max())),
                    above_mib=cost["peak_mib"]-base)
                print(json.dumps(row,allow_nan=False),file=log)
                if phase!="warm":
                    recorded[k].append(row)
            log.flush()
        print(side,p,phase,flush=True)
    return recorded


def collect(records,p,side):
    out=[]
    for k,values in records.items():
        size,init,t=variants(side)[k]
        out.append(dict(arm=k,product=p,side=side,size=size,init=init,tile=t,
            mean_q=np.mean([v["work"] for v in values]),full=sum(v["full"] for v in values)//2,
            pair=sum(v["pair"] for v in values)//2,centers=sum(v["center_diff"] for v in values)//2,
            alarms=sum(v["alarm_diff"] for v in values)//2,err=max(v["err"] for v in values),
            near=max(v["near"] for v in values),extra_mib=max(v["above_mib"] for v in values),
            mean_forward=np.mean([v["ms"] for v in values if v["phase"]=="forward"]),
            mean_reverse=np.mean([v["ms"] for v in values if v["phase"]=="reverse"]),
            **stat([v["ms"] for v in values])))
    return out


@torch.inference_mode()
def main():
    asset,low=parents()[:2]
    source=read(low)
    job=source["job"]
    side=source["side"]
    assert read(job)["asset"]==asset
    opts=variants(side)
    probe="--probe" in sys.argv
    products=P[:1] if probe else P
    merged={k:[] for k in opts}
    by=[]
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        prepare(side)
        prog=Several(Small(asset),side,(12,))
        for p in products:
            records=validate(job,low,p,prog,opts,probe,log)
            by+=collect(records,p,side)
            for k in opts:
                merged[k]+=records[k]
    macro=collect(merged,"all",side)
    table("by.csv",by)
    table("macro.csv",macro)
    save("summary.json",dict(side=side,source=low,job=job,asset=asset,options=opts,probe=probe,
        rows=sum(d["n"] for d in macro),peak_mib=max(d["extra_mib"] for d in macro),
        shifted=sum(d["centers"] for d in macro),flips=sum(d["alarms"] for d in macro),
        boundary="Normalized features resident. Search, dense checks for 18 neighbors on all queries, host center. No RGB timing.",
        protocol="One product at a time, B1. Warm 10 queries per arm per product then two mirrored passes."))


if __name__=="__main__":
    main()
