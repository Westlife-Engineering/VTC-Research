"""DINO29f2. Independently check every proposed bound and every host output."""
import json,sys
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare
from evidence.verify import groups
from reservoir.check import encode,pack,readout
from reservoir.distances import extension
from reservoir.screen import panel
from reservoir.witness import Witness
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.bounds import MARGIN
from smalltower.stream import request,cycle
from subpatch.online import center
from timing import stat,observe


def options(side):
    step={392:2,588:3,784:4}[side]
    return {"fp32.cell":(1,0),"fp32.tile":(step,0),
            "half.cell32":(1,32),"half.cell64":(1,64),"half.cell128":(1,128),
            "half.tile32":(step,32),"half.tile64":(step,64),"half.tile128":(step,128)}


def search(detector,q,t,k,norm):
    if not k:
        result,near=readout(q,{64:detector.bank},(64,64,t),detector.rule,detector.lookup,*norm)
        result["work"]+=18
        return result,near
    z,ix,raw,work,rounds=detector.search(q,t,k)
    v=torch.cat([z[None],ix.double(),raw.flatten().double()]).cpu().numpy()
    pair=v[1:3].astype(int)
    near=v[3:].reshape(2,9)
    mu,sig=norm
    return dict(score=float(v[0]),ix=pair.tolist(),center=center(pair,detector.bank.side//14,(near-mu)/sig),
                work=work+18,rounds=rounds,full=work>338),near


def evaluate(job,screen,p,prog,probe,log):
    rows,h,g,cfg,cube=panel(job,p)
    side=cfg["side"]
    opts=options(side)
    refs=groups(p)[3]+extension(cfg["pool"],p)
    field=cube[64:,:64].min(1)
    with np.load(parent_file(screen,p+".npz")) as f:
        target,positions,centers=[f["block64.0."+key] for key in ("raw","ix","center")]
    norm=target[:16].mean(),target[:16].std()
    variants={key:(64,64,t) for key,(t,k) in opts.items()}
    detector,setup=timed(lambda:Witness(pack(prog,refs,variants)[64]))
    tab=detector.lookup[0].cpu().numpy()
    dev=rows[16:26] if probe else rows[16:]
    encoded=[]
    for r in dev:
        expired()
        encoded.append(encode(prog,r))
    resident=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(setup=setup,ids=[r["id"] for r in dev],resident_mib=resident,norm=norm))
    output={name:[] for name in opts}
    seen={}
    for phase,order,perm in cycle(dev,tuple(opts),p):
        for name in order:
            t,k=opts[name]
            for j in perm:
                expired()
                (v,near),cost=request(lambda q:search(detector,q,t,k,norm),encoded[j])
                assert v==seen.setdefault((j,name),v)
                i=j+16
                assert v["score"]==target[i] and np.array_equal(v["ix"],positions[i]),(p,j,name,v)
                assert np.array_equal(v["center"],centers[i])
                assert np.array_equal(near,field[i,tab[v["ix"]]])
                rec=dict(arm=name,product=p,id=dev[j]["id"],index=j,phase=phase,**v,**cost,
                         accepted=bool(k and not v["rounds"]),above_mib=cost["peak_mib"]-resident)
                print(json.dumps(rec,allow_nan=False),file=log)
                if phase!="warm":
                    output[name].append(rec)
            log.flush()
        print(p,phase,flush=True)
    # Outside timing re-evaluate all refined upper maps, including nonwinners.
    checks=[]
    for name,(t,k) in opts.items():
        if not k:
            continue
        worst=[];width=[];count=[]
        for j,q in enumerate(encoded):
            expired()
            pair,bound=detector.refine(q,t,k)
            u=bound.index_select(0,detector.lookup_index).cpu().numpy()
            delta=u-field[j+16]
            assert delta.min()>=-MARGIN and np.isfinite(delta).all()
            worst.append(float(delta.min()))
            width.append(float(delta.mean()))
            count.append(int((delta<0).sum()))
        checks.append(dict(arm=name,product=p,side=side,values=len(dev)*field.shape[1],
                    min_slack=min(worst),avg_slack=np.mean(width),negative=sum(count),bad=0))
    return output,checks


def summarize(side,p,record):
    out=[]
    for name,rows in record.items():
        t,k=options(side)[name]
        out.append(dict(arm=name,product=p,side=side,tile=t,proposal=k,
            accepted=sum(v["accepted"] for v in rows)//2,recovery=sum(k>0 and not v["accepted"] for v in rows)//2,
            full=sum(v["full"] for v in rows)//2,mean_queries=np.mean([v["work"] for v in rows]),
            peak=max(v["above_mib"] for v in rows),mean_forward=np.mean([v["ms"] for v in rows if v["phase"]=="forward"]),
            mean_reverse=np.mean([v["ms"] for v in rows if v["phase"]=="reverse"]),**stat([v["ms"] for v in rows])))
    return out


@torch.inference_mode()
def main():
    asset,screen,prior=parents()[:3]
    job=read(screen)["job"]
    side=read(job)["side"]
    assert read(prior)["source"]==screen and not read(prior)["probe"] and read(job)["asset"]==asset
    probe="--probe" in sys.argv
    products=P[:1] if probe else P
    merged={k:[] for k in options(side)}
    by=[];checks=[]
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        prepare(side)
        prog=Several(Small(asset),side,(12,))
        for p in products:
            records,audit=evaluate(job,screen,p,prog,probe,log)
            by+=summarize(side,p,records)
            checks+=audit
            for k in merged:
                merged[k]+=records[k]
    macro=summarize(side,"all",merged)
    table("macro.csv",macro)
    table("by.csv",by)
    table("bounds.csv",checks)
    save("summary.json",dict(source=screen,prior=prior,asset=asset,job=job,side=side,probe=probe,margin=MARGIN,
        options=options(side),mismatches=0,measurements=sum(r["n"] for r in macro),
        positions_checked=sum(r["values"] for r in checks),min_slack=min(r["min_slack"] for r in checks),
        boundary="B1 normalized features to host centers with 18 full rows. FP16 nominations only. Verify all outputs."))


if __name__=="__main__":
    main()
