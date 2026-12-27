"""DINO20b. Each program has a matched normal bank. Score half precision features in FP32."""
import json
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from common import OUT,save,expired
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare,resize
from fastpixels.probe import runtime
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.search import Bank,MARGIN
from smalltower.stream import request,cycle
from smalltower.service import upload
from thincontext.layers import Sparse,PLANS
from timing import observe,stat

LIMITS=(64,256)


def peaks(x):
    # Keep stable ties in raster order at both positions.
    ix=torch.argsort(x,descending=True,stable=True)[:2]
    return x.index_select(0,ix).double().mean().item(),ix.tolist()


class Detector:
    def __init__(self,program,refs):
        self.program=program
        self.bank=Bank(torch.stack([upload(program,device_rgb(im)).clone() for im in refs]),(4,))

    def full(self,im):
        x=upload(self.program,device_rgb(im))
        whole=self.bank.whole(F.normalize(x.float().view(-1,384),dim=-1))
        return whole.view(-1,4).amax(-1).cpu().numpy()

    def compact(self,im):
        x=upload(self.program,device_rgb(im))
        v,w,r,last=self.bank.refine(x,4,LIMITS)
        s,ix=peaks(v)
        return dict(score=s,ix=ix,work=w,rounds=r,last=last)

    def setup(self,train):
        fit=[self.compact(im) for im in train]
        self.cut=max(z["score"] for z in fit)
        return fit

    def __call__(self,im):
        event=self.compact(im)
        event["alert"]=event["score"]>self.cut
        return event


def product(p,programs,curve,log):
    rows,h,_,refs=groups(p)
    native=read(curve,p+".json")
    assert native["ids"]==[r["id"] for r in rows+h]
    images=list(map(load_rgb,rows))
    ref=list(map(load_rgb,refs))
    detectors={};gold={};maps={};meta={}
    for k,runner in programs.items():
        expired()
        detector,build=timed(lambda:Detector(runner,ref))
        detectors[k]=detector
        fit,fit_stats=timed(lambda:detector.setup(images[:16]))
        y=np.stack([detector.full(im) for im in images])
        assert np.isfinite(y).all()
        maps[k]=y
        ix=np.argsort(-y,axis=1,kind="stable")[:,:2]
        s=np.take_along_axis(y,ix,axis=1).astype(float).mean(1)
        assert max(abs(x["score"]-s[i]) for i,x in enumerate(fit))<2.e-6
        assert all(x["ix"]==ix[i].tolist() for i,x in enumerate(fit))
        if runner.variant=="native":
            earlier=np.asarray(native["scores"][f"{runner.side}.half.b12.global.cell2"][:len(rows)])
            assert abs(s-earlier).max()<2.e-6
        gold[k]=(s,ix)
        b=detector.bank
        meta[k]=dict(build=build,fit_stats=fit_stats,fit=fit,cut=detector.cut,
            bank_bytes=b.keys.numel()*4+sum(b.bytes().values()))
    np.savez(OUT/(p+".npz"),**maps)
    save(p+".json",dict(meta=meta,ids=[r["id"] for r in rows],refs=[r["id"] for r in refs],
        resident_mib=torch.cuda.memory_allocated()/2**20))
    print(p,"setup",torch.cuda.memory_allocated()/2**20,flush=True)
    result=[];records=0
    for phase,order,pos in cycle(images[16:],programs,p):
        for k in order:
            expired()
            s,ix=gold[k]
            det=detectors[k]
            for i in pos:
                j=i+16
                base=torch.cuda.memory_allocated()
                e,stats=request(det,images[j])
                err=abs(e["score"]-s[j])
                assert err<2.e-6 and e["ix"]==ix[j].tolist()
                assert e["alert"]==bool(s[j]>s[:16].max())
                e.update(stats,arm=k,product=p,phase=phase,index=j,id=rows[j]["id"],
                         error=err,extra_mib=stats["peak_mib"]-base/2**20)
                records+=1
                print(json.dumps(e,allow_nan=False),file=log)
                if phase!="warm":
                    result.append(e)
        print(p,phase,len(result),flush=True)
    return records,result


@torch.inference_mode()
def main(plans=PLANS,maker=Sparse):
    asset,curve,pixels,pilot=parents()[:4]
    assert read(pilot)["plans"]=={k:list(v) for k,v in plans.items()}
    assert read(pixels)["changed"]==0
    save("environment.json",runtime())
    with observe(),(OUT/"timing.jsonl").open("x") as log:
        tower,load=timed(lambda:Small(asset))
        _,jit=timed(lambda:prepare((672,784,896)))
        programs={};graphs={}
        for k,(side,mode) in plans.items():
            programs[k],graphs[k]=timed(lambda:maker(tower,side,mode))
        print("graphs",torch.cuda.memory_allocated()/2**20,flush=True)
        all_events=[];count=0
        for p in P:
            n,events=product(p,programs,curve,log)
            count+=n
            all_events+=events
    assert len(all_events)==1012*len(plans) and count==1072*len(plans)
    scores=[]
    for k in plans:
        events=[e for e in all_events if e["arm"]==k]
        entry=dict(arm=k,**stat([e["ms"] for e in events]),max_error=max(e["error"] for e in events),
            extra_mib=max(e["extra_mib"] for e in events))
        scores.append(entry)
        print(k,entry["mean_ms"],entry["p95_ms"],entry["max_error"],flush=True)
    table("summary.csv",scores)
    save("summary.json",dict(asset=asset,curve=curve,pixels=pixels,pilot=pilot,plans=plans,
        schedule=list(plans),load=load,jit=jit,graphs=graphs,limits=LIMITS,margin=MARGIN,requests=count,
        batch=1,warm=10,scope="In-memory PIL RGB to synchronized host alarm, score and two peak cell IDs."))


if __name__=="__main__":
    main()
