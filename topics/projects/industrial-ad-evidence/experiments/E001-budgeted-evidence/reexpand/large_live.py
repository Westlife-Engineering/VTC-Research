"""DINO48d. Compare compressed and native programs under the same wider lookup and delivery."""
import json
import sys
from functools import partial
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,expired,save,parent_file,sha
from contrast.score import P
from fastpixels import device_rgb,prepare
from fastpixels.probe import runtime
from mapfusion.subpixel import SUB
from reexpand.dense import head
from reexpand.large import DESIGNS,Wider,members
from reexpand.large_pair import code
from reexpand.propose import Tap
from reexpand.stage import Stage,Route
from reservoir.live import Model,validate
from reviewpath.cpu import Review
from reviewpath.live import style
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.service import upload
from smalltower.stream import cycle,request
from timing import observe

NATIVE={"s588":Route(588,12),"s784b11":Route(784,11),"s784b12":Route(784,12)}


def plan(size):
    assert size in (32,64)
    return {(r,0):s for r,s in NATIVE.items()} | {
        (k,f):DESIGNS[k] for k,f in (("m11",32),("m11",8 if size==32 else 64),("p98",32),("p392",32))}


def load_sources(jobs,size):
    native=read(jobs[0])["base"][0]
    jobs_by={}
    for job in jobs[1:]:
        src=read(job)
        assert not src["offset"] and not src["probe"]
        jobs_by[src["key"],src["size"]]=job
    assert set(jobs_by)==set(plan(size))-set((k,0) for k in NATIVE)
    return native,jobs_by


def target(p,ids,refs,jobs,size):
    native,jobs_by=load_sources(jobs,size)
    cfg=read(native)
    views={}
    s=str(size)
    tag=s+"x0"
    for key,v in zip(("s784b12","s588"),read(cfg["projection"])["sources"],strict=True):
        loc=read(v)["source"]
        file=read(read(loc)["source"])["high"]
        assert read(file,p+".json")["ids"]==read(loc,p+".json")["ids"]==ids
        assert read(file,p+".json")["refs"]==refs
        with np.load(parent_file(file,p+".npz")) as f,np.load(parent_file(loc,p+".npz")) as w:
            a="block"+s+".0."
            views[code(key,0,size)]=(f[a+"raw"],f[a+"ix"],w["hi."+tag+".VH"],None)
    j=cfg["source"]
    with np.load(parent_file(j,p+".npz")) as f:
        assert f["ids"].tolist()==ids and f["refs"].tolist()==refs
        i=read(j)["blocks"].index(tag)
        views[code("s784b11",0,size)]=(f[tag+".score"],f["sites"][:,i],f[tag+".loc"],None)
    for (k,front),source in jobs_by.items():
        m=read(source,p+".json")
        assert m["ids"]==ids and m["refs"]==refs
        with np.load(parent_file(source,p+".npz")) as f:
            views[code(k,front,size)]=(f[s+".s"],f[s+".ix"],f[s+".point"],f["support"][:size])
    return views


class Adapter:
    """Expose the live B3 activations to the same D29 lookup. Mask self for bank construction only."""
    def __init__(self,prog,images,tap):
        self.net=prog
        self.input=prog.input
        self.side=prog.side
        self.keep=[]
        self.setup=prog.route.begin!=0
        if self.setup:
            n=prog.size
            assert n<=len(images) and not prog.exclude.any()
            h=torch.stack([upload(tap,x)[0].clone() for x in images[:n]])
            prog.early.copy_(h.permute(1,0,2,3).reshape(784,4*n,384))

    def capture(self):
        prog=self.net
        if self.setup:
            i=len(self.keep)
            if i<prog.size:
                prog.exclude[i]=True
            z,self.third,kept,_=prog.capture()
            self.keep.append(kept.clone())
            if i<prog.size:
                prog.exclude[i]=False
        else:
            z,self.third=prog.capture()[:2]
        return z,


def chunked(keys,q):
    if len(q)<=256:
        return 1-(q@keys.T).amax(-1)
    return torch.cat([1-(block@keys.T).amax(-1) for block in q.split(256)])


class Live(Model):
    def __init__(self,prog,tap,size,images,w,review):
        self.review=review
        self.r=prog.route
        self.front=prog.size if self.r.begin else 0
        adaptor=Adapter(prog,images,tap)
        super().__init__({prog.side:adaptor},images,*w,sides=(prog.side,),counts=(size,))
        if size==64 and prog.side==784:
            # Bound workspace on offline fitting and any full fallback when seven services coexist.
            packed=self.bank[prog.side,size]
            packed.whole=partial(chunked,packed.keys)
        adaptor.setup=False
        self.kept=torch.stack(adaptor.keep).cpu().numpy() if self.front else None
        if self.front:
            assert self.kept.shape==(size,4*self.r.k) and not prog.exclude.any()
        self.key=prog.side,size,"tile" if size==32 else "hybrid"
        self.mib=self.memory[prog.side,size]+self.front*3136*384*4/2**20

    def run(self,img):
        v=self.fixed(img,self.key)
        pixels=None
        shape=None
        if v["flag"]:
            n=self.r.side//14*SUB
            shape=style(v["center"],n,"inverse")
            pixels=self.review(v["center"],n,shape)
        early=3136*4*self.front
        v.update(style=shape,layer_positions=self.r.depth_cost,attention_pairs=self.r.attention_cost,
                 early=early,lookup=v["dots"],dots=v["dots"]+early)
        return v,pixels


def verify(v,base,i):
    validate(v,{(v["side"],v["size"]):base[:3]},i+16)
    assert v["style"]==(style(v["center"],v["side"]//14*SUB,"inverse") if v["flag"] else None)
    assert bool(v["digest"])==v["flag"]


def bench(p,jobs,size,progs,tap,cfg,review,probe,log):
    rows,h,refs=members(cfg["pool"],p,0)
    ids=[r["id"] for r in rows+h]
    refids=[v["id"] for v in refs]
    truth=target(p,ids,refids,jobs,size)
    w=head(cfg["fit"],p)
    images=[device_rgb(load_rgb(r)) for r in refs[:size]]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    models={};meta={}
    for key,prog in progs.items():
        expired()
        service,build=timed(lambda:Live(prog,tap,size,images,w,review))
        fitted,fit=timed(lambda:service.fit(train))
        u=fitted[f"{prog.side}.{size}"]
        np.testing.assert_array_equal(u,truth[key][0][:16])
        if service.front:
            np.testing.assert_array_equal(service.kept,truth[key][3])
        models[key]=service
        meta[key]=dict(fit=fit,build=build,scores=u,bank_mib=service.mib)
    del images,train
    dev=rows[16:26] if probe else rows[16:]
    ims=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in dev],train=ids[:16],refs=refids[:size],resident_mib=mem,setup=meta))
    print(p,"ready",mem,flush=True)
    seen={};outputs={};count=0
    for phase,order,indices in cycle(dev,tuple(progs),p):
        for key in order:
            for i in indices:
                expired()
                (v,pixels),l=request(models[key].run,ims[i])
                v["digest"]=None
                if v["flag"]:
                    assert pixels.dtype==np.int32 and pixels.shape==(2048,)
                    v["digest"]=sha(pixels.tobytes())
                    outputs.setdefault(v["digest"],pixels)
                verify(v,truth[key],i)
                assert seen.setdefault((i,key),v)==v
                evt=dict(product=p,id=dev[i]["id"],index=i,phase=phase,arm=key,**v,**l,above_mib=l["peak_mib"]-mem)
                print(json.dumps(evt,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    assert len(seen)==len(progs)*len(dev)
    keys=sorted(outputs)
    save(p+".outputs.json",dict(digests=keys))
    np.save(OUT/(p+".outputs.npy"),np.stack([outputs[k] for k in keys]) if keys else np.empty((0,2048),np.int32))
    return count


@torch.inference_mode()
def main():
    size=int(sys.argv[1])
    probe="probe" in sys.argv
    jobs=parents()[:5]
    cfg=read(jobs[1])
    assert all(read(j)["pool"]==cfg["pool"] for j in jobs[1:])
    products=P[:1] if probe else P
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,init=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare([588,784]))
        progs={};prep={}
        tap,prep["B3"]=timed(lambda:Tap(tower,3))
        for (k,f),r in plan(size).items():
            name=code(k,f,size)
            progs[name],prep[name]=timed(lambda:Wider(tower,r,f) if f else Stage(tower,r))
        count=sum(bench(p,jobs,size,progs,tap,cfg,engine,probe,log) for p in products)
    assert count==len(progs)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,asset=cfg["asset"],pool=cfg["pool"],fit=cfg["fit"],products=products,
        size=size,keys=list(progs),probe=probe,batch=1,warm=10,events=count,programs=prep,resize=resize,model=init,
        compiler=engine.meta,env=runtime(),boundary="PIL RGB to alarm and positive ordered pixels. Excludes IO, setup, logging."))


if __name__=="__main__":
    main()
