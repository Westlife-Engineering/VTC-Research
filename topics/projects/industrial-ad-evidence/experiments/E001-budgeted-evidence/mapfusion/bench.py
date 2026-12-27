"""DINO23e. Single RGB request through a decision and the two review centers.

On early positive decisions a location-only high pass needs no high
scalar alarm read. On contested requests resolve both objectives when
reporting a different pair from the one used by the alarm read.
"""
import json,sys
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,expired,save,sha
from contrast.score import P
from fastpixels import prepare,device_rgb
from fastpixels.probe import runtime
from mapfusion.live import TwoMaps,oracle
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.stream import request,cycle
from smalltower.views import Forward,design,views
from timing import observe

PRE=("280b12","504b12","588b12","672b12","784b12f","280b12.336b12.mean.all",
     "280b12.784b12f.r15.need","280b12.784b12f.r15.all")
POST=("mean.high.need","mean.shape25.need","mean.shape50.need","mean.shape25.positive",
      "mean.shape50.positive","mean.shape50.uniform","mean.shape50.all","shape25.shape25.need")
LIST=PRE+POST


def choose(p,base,rows):
    """One seeded permutation of additions among original stops. Count exact."""
    x=base["x"][16:len(rows)]
    t=max(base["mean.bound.s"][:16])
    stopped=np.flatnonzero(((x-1.5>t)|(x+1.5<=t)))
    num=int((x-1.5>t).sum())
    rank=sorted(stopped,key=lambda i:sha(f"23e/42/{p}/{i}".encode()))
    flip=np.zeros(len(x),bool)
    flip[rank[:num]]=True
    assert not (flip&base["mean.bound.call"][16:len(rows)]).any()
    return flip.tolist()


def infer(model,im,arm,force):
    score,report,mode=arm.split(".")
    t=model.cut[score+".bound"]
    rgb=device_rgb(im)
    x,ix,d=model.begin(rgb)
    required=x-1.5<=t<x+1.5
    call=required or mode=="all" or (mode=="positive" and x>t) or (mode=="uniform" and force)
    flag=x>t
    out=dict(head=x,first=ix,cut=t,called=call,required=required)
    if call:
        # In the full-cost control, always calculate the complete bounded score.
        both=required or mode=="all"
        keys=("high",report) if score=="mean" and both and report!="high" else (report,)
        tail,q,r=model.read(rgb,d,keys)
        if both:
            val=.5*(x+tail["high"][0]) if score=="mean" else tail[score][0]
            s=min(x+1.5,max(x-1.5,val))
            if not required:
                assert flag==(s>t)
            flag=s>t
            out["score"]=s
        ix=tail[report][1]
        out.update(tail=tail,work=q,rounds=r)
    return dict(**out,flag=flag,ix=ix,side=model.high if call else model.low)


def classic(model,im,arm,method):
    flag,obs=model.score(im,arm,method)
    side=method.x.side if len(obs)==1 else method.y.side
    return dict(flag=flag,obs=obs,cut=model.cut[arm],called=len(obs)==2,ix=obs[-1][2][0],side=side)


def compare(record,arm,i,base,old,ver,forced):
    j=16+i
    if arm in PRE:
        r=old[arm]
        assert record["flag"]==(r["scores"][j]>r["cut"])
        assert record["called"]==(j in r["call"])
        return
    scoring,report,mode=arm.split(".")
    key=scoring+".bound"
    required=bool(base[key+".call"][j])
    flag=bool(base[key+".alarm"][j])
    call=required or mode=="all" or (mode=="positive" and flag) or (mode=="uniform" and forced)
    assert (required,flag,call)==(record["required"],record["flag"],record["called"])
    assert abs(record["cut"]-ver["cut"][key])<1.e-9 and abs(record["head"]-base["x"][j])<2.e-4
    assert record["first"]==base["first"][j].tolist()
    pos=base[report+".pos"][j] if call else base["first"][j]
    assert record["ix"]==pos.tolist()
    if "score" in record:
        assert abs(record["score"]-base[key+".s"][j])<2.e-4
    for k,(s,ix) in record.get("tail",{}).items():
        assert abs(base[k+".always.s"][j]-s)<2.e-4 and ix==base[k+".pos"][j].tolist()


def bench(p,programs,job,verified,control,probe,log):
    rows,h,g,refs,base=oracle(job,p)
    old=read(control,p+".json")
    ver=read(verified,p+".json")
    assert old["ids"]==ver["ids"]==[r["id"] for r in rows+h]
    inputs=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    early,build=timed(lambda:TwoMaps(programs,280,784,inputs))
    fit,prep=timed(lambda:early.fit(train))
    plan={k:design()[k] for k in PRE}
    ref,setup=timed(lambda:Forward({(s,(12,)):v for s,v in programs.items()},inputs,train,plan))
    del inputs,train
    dev=rows[16:26] if probe else rows[16:]
    ims=[load_rgb(r) for r in dev]
    forced=choose(p,base,rows)
    base_mib=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in dev],train=[r["id"] for r in rows[:16]],
          refs=[r["id"] for r in refs],fit=fit,build=build,prep=prep,prior=setup,forced=forced,
          resident_mib=base_mib,old_fit={key.name:v for key,v in ref.fit.items()},old_cut=ref.cut))
    seen={}
    count=0
    for phase,order,indices in cycle(ims,LIST,p):
        for name in order:
            for i in indices:
                expired()
                if name in PRE:
                    fn=lambda im:classic(ref,im,name,plan[name])
                else:
                    fn=lambda im:infer(early,im,name,forced[i])
                result,cost=request(fn,ims[i])
                assert seen.setdefault((name,i),result)==result
                compare(result,name,i,base,old["records"],ver,forced[i])
                event=dict(product=p,phase=phase,arm=name,index=i,id=dev[i]["id"],**result,
                           above_mib=cost["peak_mib"]-base_mib,**cost)
                print(json.dumps(event,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,len(indices),count,flush=True)
    assert len(seen)==len(ims)*len(LIST)
    return count


@torch.inference_mode()
def main():
    verified,control,audit=parents()[:3]
    info=read(verified)
    assert (info["low"],info["high"])==(280,784) and read(audit)["source"]==info["parent"]
    asset,job=info["asset"],info["parent"]
    probe="--probe" in sys.argv
    products=P[:1] if probe else P
    sizes=sorted({v.side for v in views({k:design()[k] for k in PRE})})
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,model=timed(lambda:Small(asset))
        _,init=timed(lambda:prepare(sizes))
        programs={};prepare_times={}
        for side in sizes:
            programs[side],prepare_times[side]=timed(lambda:Several(tower,side,(12,)))
        count=sum(bench(p,programs,job,verified,control,probe,log) for p in products)
    assert count==len(LIST)*(30 if probe else 2*506+6*10)
    save("summary.json",dict(verified=verified,control=control,report=audit,asset=asset,parent=job,model=model,
        pixels=info["pixels"],sizes=sizes,resize=init,programs=prepare_times,env=runtime(),batch=1,warm=10,
        products=products,probe=probe,total=count,arms=LIST,pre=PRE,post=POST,
        scope="PIL RGB to host binary decision and two centers. Does not rasterize review region or decode file.",
        cost="Fully resident models and banks. Includes executed view IDs, high read and search, and host gates."))


if __name__=="__main__":
    main()
