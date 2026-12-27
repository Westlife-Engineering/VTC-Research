"""DINO5b. Reuse the program, never a previous query's activations.

Each request supplies HWC uint8 pixels. Capturing the normalization and tower
uses the same SDPA, interpolation, and native feature arithmetic as eager.
No host gates, dynamic shapes or fallback paths are captured.
"""
import json,time
import numpy as np
import torch
from accelerated.bench import stamp,timed
from accelerated.static import Capture
from common import OUT,expired,save
from contrast.score import P
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.resize import Tiles
from smalltower.search import Bank,SCHEDULE,summarize
from timing import observe

SIZES=(336,672,784,896)
ARMS={f"{side}.{mode}.{how}":(side,mode,how) for side in SIZES for mode in ("eager","graph")
       for how in (("all",) if side==336 else ("all","t4"))}


class Program:
    def __init__(self,tower,side):
        self.tower=tower
        self.side=side
        self.input=torch.zeros((side,side,3),device=tower.device,dtype=torch.uint8)
        self.capture=Capture(lambda:self.encode(self.input),torch.cuda.Stream())

    def encode(self,a):
        return self.tower.forward(self.tower.normalize(a),self.side,(12,))[12]

    def pixels(self,im):
        return torch.from_numpy(np.array(self.tower.resize(im,self.side),copy=True)).to(self.tower.device)

    def __call__(self,im,mode):
        a=self.pixels(im)
        if mode=="eager":
            return self.encode(a)
        assert mode=="graph"
        self.input.copy_(a)
        return self.capture()


class Scorer:
    def __init__(self,program,refs):
        self.program=program
        x=torch.stack([program(im,"eager") for im in refs])
        for im,test in zip(refs,x,strict=True):
            assert torch.equal(program(im,"graph"),test)
        self.bank=Bank(x)
        self.bank.tile={4:self.bank.tile[4]} if program.side!=336 else {}

    def __call__(self,img,mode,method):
        x=self.program(img,mode)
        z,work,n,k=self.bank.refine(x,*SCHEDULE[method])
        return float(summarize(z)),work,n,k


def request(fn,im):
    torch.cuda.reset_peak_memory_stats()
    t=stamp()
    tc=time.process_time_ns()
    event=fn(im)
    ms=(stamp()-t)*1.e-6
    cpu=(time.process_time_ns()-tc)*1.e-6
    return event,dict(ms=ms,cpu_ms=cpu,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                      reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def cycle(images,arms,p):
    j=(3*P.index(p))%len(arms)
    order=list(arms)[j:]+list(arms)[:j]
    for phase in ("warm","forward","reverse"):
        pos=list(range(len(images)))
        if phase=="warm":
            pos=pos[:10]
        if phase=="reverse":
            order.reverse()
            pos.reverse()
        yield phase,order[:],pos


def execute(p,programs,curve,log):
    rows,h,_,ref=groups(p)
    data=read(curve,p+".json")
    assert data["ids"]==[r["id"] for r in rows+h]
    train=[load_rgb(r) for r in rows[:16]]
    refs=[load_rgb(r) for r in ref]
    dev=rows[16:]
    meta={};scores={};raw={};target={};cut={}
    for s,prog in programs.items():
        obj,load=timed(lambda:Scorer(prog,refs))
        scores[s]=obj
        gold=data["scores"][f"{s}.half.b12.global.cell2"]
        raw[s]=np.asarray(gold)
        target[s]=raw[s]>max(gold[:16])
        meta[s]=dict(build=load,bank=obj.bank.keys.numel()*4,tile=obj.bank.bytes(),fit={})
    for k,(s,mode,how) in ARMS.items():
        expired()
        vals,fit=timed(lambda:[scores[s](im,mode,how)[0] for im in train])
        err=float(abs(vals-raw[s][:16]).max())
        assert err<2.e-6
        meta[s]["fit"][k]=dict(stats=fit,scores=vals,error=err)
        cut[k]=max(vals)
    images=[load_rgb(r) for r in dev]
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(meta=meta,ids=[r["id"] for r in dev],references=[r["id"] for r in ref],
         train=[r["id"] for r in rows[:16]],resident_mib=base,cut=cut))
    count=0;seen={}
    for phase,order,pos in cycle(images,ARMS,p):
        for k in order:
            expired()
            s,mode,how=ARMS[k]
            scorer=scores[s]
            def score(im):
                v,work,n,last=scorer(im,mode,how)
                return v>cut[k],v,work,n,last
            for j in pos:
                event,stats=request(score,images[j])
                assert seen.setdefault((k,j),event)==event
                alert,v,work,n,last=event
                err=abs(v-float(raw[s][j+16]))
                assert err<2.e-6 and alert==target[s][j+16],(k,p,j,err)
                d=dict(phase=phase,product=p,id=dev[j]["id"],index=j,arm=k,depth=12,
                       threshold=cut[k],alert=alert,raw=[v],error=err,work=work,calls=n,last=last,
                       above_mib=stats["peak_mib"]-base,**stats)
                print(json.dumps(d,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,len(pos),count,flush=True)
    assert len(seen)==len(images)*len(ARMS)
    return count


@torch.inference_mode()
def main():
    asset,curve,pixels=parents()[:3]
    micro={read(r)["side"]:r for r in parents()[3:7]}
    assert set(micro)==set(SIZES) and set(SIZES)<=set(read(pixels)["usable"])
    assert all(read(r)["flips"]==0 and read(r)["curve"]==curve for r in micro.values())
    pool=Tiles(4)
    try:
        with observe(),(OUT/"latency.jsonl").open("x") as log:
            tower,model=timed(lambda:Small(asset))
            tower.resize=pool
            programs={};prep={}
            for s in SIZES:
                programs[s],prep[s]=timed(lambda:Program(tower,s))
            total=sum(execute(p,programs,curve,log) for p in P)
    finally:
        pool.close()
    assert total==(2*506+6*10)*len(ARMS)
    save("summary.json",dict(asset=asset,curves=curve,pixels=pixels,micro=micro,sizes=SIZES,arms=ARMS,
        products=P,workers=4,batch=1,warm=10,total=total,dino=model,programs=prep,
        scope="PIL RGB to host binary decision. Same board, all arms and banks resident.",
        setup="Includes eager encoding of 8 normals and 8 graph passes for bitwise comparison."))


if __name__=="__main__":
    main()
