"""DINO10. Exact online scale choice with one current RGB upload.

Graph capture is confined to the identical tower from normalized uint8
input. An optional second resolution always starts from original pixels.
Spatially bounded search, host transfers and all branch logic are timed.
"""
from dataclasses import dataclass,asdict
import json,sys
import numpy as np
from PIL import Image
import torch
from common import OUT,expired,save,sha
from contrast.score import P
from accelerated.bench import timed
from evidence.verify import groups
from fastpixels import prepare,device_rgb,resize
from fastpixels.probe import runtime
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.pairs import RADII,SIZES
from smalltower.search import Bank,summarize
from smalltower.stream import Program,cycle,request
from timing import observe

TILES={280:0,336:0,392:0,504:2,588:3,672:4,784:4,896:4}
SEED=10042
PAIRS=((280,784,"r15"),(280,784,"r10"),(280,896,"r15"),(336,784,"r15"))


@dataclass(frozen=True)
class Arm:
    first:int
    last:int=0
    op:str="single"
    mode:str="fixed"

    @property
    def key(self):
        return f"D{self.first}.D{self.last}.{self.op}" if self.last else f"D{self.first}"

    @property
    def tag(self):
        return self.key+"."+self.mode if self.last else self.key


def plans():
    items=[Arm(s) for s in SIZES]
    items+=[Arm(x,y,o,mode) for x,y,o in PAIRS for mode in ("need","all","perm")]
    items+=[Arm(x,y,"mean","all") for x,y in ((280,336),(280,784),(280,896),(336,784))]
    return {a.tag:a for a in items}


def combine(x,y,op):
    if op=="single":
        return x
    if op=="mean":
        return (x+y)/2
    r=RADII[op]
    return min(x+r,max(x-r,(x+y)/2))


def need(x,t,op):
    r=RADII[op]
    return x-r<=t and x+r>t


def shuffle(p,n,calls):
    seed=lambda i:sha(f"DINO10/{SEED}/{p}/{i}".encode())
    keep=set(sorted(range(n),key=seed)[:calls])
    return [i in keep for i in range(n)]


def upload(program,rgb):
    program.input.copy_(resize(rgb,program.side))
    return program.capture()


class Stage:
    def __init__(self,program,ref,tile=None):
        self.program=program
        self.tile=TILES[program.side] if tile is None else tile
        self.bank=Bank(torch.stack([upload(program,x).clone() for x in ref]),
                       tiles=(self.tile,) if self.tile else ())

    def raw(self,rgb):
        feat=upload(self.program,rgb)
        values,q,rounds,_=self.bank.refine(feat,self.tile,(64,256) if self.tile else ())
        return float(summarize(values)),q,rounds

    def fit(self,train):
        raw=np.array([self.raw(x)[0] for x in train],dtype=float)
        self.mu=float(raw.mean())
        self.sd=float(raw.std())
        assert self.sd>1.e-8
        return dict(mu=self.mu,sd=self.sd,raw=raw.tolist(),z=((raw-self.mu)/self.sd).tolist(),
                    tile=self.tile,tile_bytes=self.bank.bytes(),full_bytes=self.bank.keys.numel()*4)

    def __call__(self,rgb):
        v,q,n=self.raw(rgb)
        return (v-self.mu)/self.sd,v,q,n


class Detector:
    def __init__(self,stages,settings,plan):
        self.stages=stages
        self.cut={}
        for name,a in plan.items():
            x=settings[a.first]["z"]
            y=settings[a.last]["z"] if a.last else x
            self.cut[name]=max(combine(v,w,a.op) for v,w in zip(x,y,strict=True))

    def score(self,im,name,a,forced=None):
        rgb=device_rgb(im)
        t=self.cut[name]
        x,r,q,n=self.stages[a.first](rgb)
        call=a.mode=="all" or (a.mode=="perm" and forced) or (a.mode=="need" and need(x,t,a.op))
        if not call:
            return x>t,(x,),(r,),(q,),(n,)
        y,s,u,m=self.stages[a.last](rgb)
        return combine(x,y,a.op)>t,(x,y),(r,s),(q,u),(n,m)


def setup(programs,ref,train,plan):
    stages={};settings={};time={}
    for s,pr in programs.items():
        st,build=timed(lambda:Stage(pr,ref))
        cfg,fit=timed(lambda:st.fit(train))
        stages[s]=st
        settings[s]=cfg
        time[s]=dict(build=build,fit=fit)
    return Detector(stages,settings,plan),settings,time


def prior(p,rows,plan,old):
    assert old["ids"][:len(rows)]==[r["id"] for r in rows]
    n=len(rows)-16
    hist={}
    for a in plan.values():
        if a.mode=="perm":
            calls=sum(16<=j<len(rows) for j in old["plans"][a.key]["call"])
            hist[a.tag]=shuffle(p,n,calls)
    return hist


def serve(p,programs,source,curve,plan,out,probe):
    rows,h,_,ref=groups(p)
    old=read(source,p+".json")
    baseline=read(curve,p+".json")
    assert old["ids"]==baseline["ids"]==[r["id"] for r in rows+h]
    hist=prior(p,rows,plan,old)
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    refs=[device_rgb(load_rgb(r)) for r in ref]
    for x in train+refs:
        pil=Image.fromarray(x.cpu().numpy())
        for s in programs:
            assert resize(x,s).cpu().numpy().tobytes()==pil.resize((s,s),Image.Resampling.BICUBIC).tobytes()
    model,fit,stats=setup(programs,refs,train,plan)
    del train,refs
    dev=rows[16:26] if probe else rows[16:]
    images=[load_rgb(q) for q in dev]
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(stats=stats,fit=fit,ids=[r["id"] for r in dev],cut=model.cut,forced=hist,
        references=[r["id"] for r in ref],train=[r["id"] for r in rows[:16]],resident_mib=base))
    seen={}
    count=0
    for phase,order,pos in cycle(images,plan,p):
        for name in order:
            expired()
            a=plan[name]
            for i in pos:
                forced=hist[name][i] if a.mode=="perm" else None
                event,tm=request(lambda im:model.score(im,name,a,forced),images[i])
                assert seen.setdefault((name,i),event)==event
                alert,z,raw,q,rounds=event
                called=len(z)>1
                errors=[abs(v-baseline["scores"][f"{s}.half.b12.global.cell2"][16+i])
                        for s,v in zip((a.first,a.last),raw)]
                assert max(errors)<2.e-6,(p,name,i,errors)
                if a.mode=="perm":
                    assert called==forced
                elif a.last:
                    ctrl=old["plans"][a.key]
                    assert alert==(ctrl["score"][i+16]>ctrl["cut"])
                    assert called==(a.mode=="all" or i+16 in ctrl["call"])
                else:
                    v=old["z"][a.key]
                    assert alert==(v[i+16]>max(v[:16]))
                d=dict(phase=phase,product=p,id=dev[i]["id"],index=i,arm=name,alert=alert,
                    called=called,z=z,raw=raw,work=q,rounds=rounds,threshold=model.cut[name],
                    error=max(errors),above_mib=tm["peak_mib"]-base,**tm)
                print(json.dumps(d,allow_nan=False),file=out)
                count+=1
            out.flush()
        print(p,phase,len(pos),count,flush=True)
    assert len(seen)==len(dev)*len(plan)
    return count


@torch.inference_mode()
def main():
    asset,source,pixels=parents()[:3]
    curve=read(source)["curves"]
    check=read(pixels)
    assert all(check["different"][str(s)]["gpu"]==0 for s in SIZES)
    plan=plans()
    probe="--probe" in sys.argv
    products=P[:1] if probe else P
    with observe(),(OUT/"latency.jsonl").open("x") as out:
        tower,model=timed(lambda:Small(asset))
        _,warm=timed(lambda:prepare(SIZES))
        programs={};prep={}
        for s in SIZES:
            programs[s],prep[s]=timed(lambda:Program(tower,s))
        total=sum(serve(p,programs,source,curve,plan,out,probe) for p in products)
    assert total==(30 if probe else 2*506+6*10)*len(plan)
    save("summary.json",dict(asset=asset,source=source,pixels=pixels,curves=curve,tiles=TILES,
          arms={k:asdict(a) for k,a in plan.items()},model=model,programs=prep,device_resize=warm,env=runtime(),
          products=products,seed=SEED,batch=1,warm=10,probe=probe,total=total,
          scope="One original in-memory RGB uploaded per request. Each stage resizes original. Towers in CUDA graphs.",
          costs="All 8 banks co-resident. Bank builds and trainfit exclude RGB decoding and initial upload."))


if __name__=="__main__":
    main()
