"""DINO34b. B1 RGB to host alert, coordinates or an ordered actual 2048-pixel review."""
import json,sys
from copy import copy
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,expired,save,parent_file,sha
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from fastpixels.probe import runtime
from mapfusion.subpixel import SUB
from reservoir.adaptive import Adaptive,dense,validate_dual
from reservoir.distances import extension
from reservoir.live import truth,validate,sources,COUNTS
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.encoder import Small
from smalltower.pairs import formula
from smalltower.stream import request,cycle
from subpatch.service import Early
from timing import observe

SIDES=(280,588,784)
METHODS=("mix","guardVH","guardWide","farWide","wide","need","positive")
SHAPES=("center","circle","inverse")


def variants(size):
    opts={}
    for s in SIDES:
        algo="group" if s==280 else "hybrid" if size==64 else "tile"
        for rule in SHAPES:
            opts[f"s{s}.{rule}"]=(s,size,algo,s,rule)
    for high in (588,784):
        for mode in METHODS:
            shapes=SHAPES if mode in ("mix","guardWide") else ("circle","inverse") if mode=="farWide" else ("inverse",)
            for rule in shapes:
                opts[f"d{high}.{mode}.{rule}"]=(0,size,mode,high,rule)
    return opts


def style(center,n,rule):
    assert rule in ("circle","inverse")
    if rule=="inverse":
        a,b=center
        d2=(a//n-b//n)**2+(a%n-b%n)**2
        if d2*1024**2*np.pi>4096*n*n:
            return "axis"
    return "circle"


def serve(models,engine,setting,image):
    side,size,mode,high,rule=setting
    model=models[high if not side else 784]
    r=model.serve(image,(side,size,mode))
    if r["flag"] and rule!="center":
        n=SUB*(r["side"]//14)
        name=style(r["center"],n,rule)
        return r,name,engine(r["center"],n,name,2048)
    return r,None,None


def truths(index,jobs,p,ids,refs,size):
    fixed=truth(index,p,ids,refs)
    target={}
    for s,job in jobs.items():
        item=dense(job,p,ids)[size]
        with np.load(parent_file(read(job)["source"],p+".npz")) as f:
            z=f["lo."+str(size)+"x0.z"][:,:,4]
            item["gap"]=z[:,0]-z[:,1]
            assert np.all(item["gap"]>=0)
        target[s]=item
    return fixed,target


def verify(v,setting,i,fixed,target):
    side,size,mode,high,rule=setting
    j=i+16
    if side:
        validate(v,fixed,j)
    else:
        d=target[high]
        y,x=np.divmod(d["first"][j],20)
        far=bool(np.hypot(y[0]-y[1],x[0]-x[1])*1024/20>100.)
        if mode.startswith("guard"):
            assert abs(v["gap"]-d["gap"][j])<1.e-10 and (v["gap"]<=1)==(d["gap"][j]<=1)
        else:
            assert "gap" not in v
        original={"guardVH":"need","guardWide":"positive"}
        if mode=="farWide":
            ctrl="positive" if far else "rayTop"
        elif mode in original:
            ctrl=original[mode] if far and d["gap"][j]<=1. else "rayTop"
        else:
            ctrl="rayTop" if mode=="mix" else mode
        validate_dual(v,d,j,ctrl,high)
    if v["flag"] and rule!="center":
        n=SUB*(v["side"]//14)
        yy,xx=np.divmod(v["center"],n)
        dist=np.hypot(yy[0]-yy[1],xx[0]-xx[1])*1024/n
        axis=rule=="inverse" and dist>2*np.sqrt(2048/(2*np.pi))
        assert v["style"]==("axis" if axis else "circle") and len(v["digest"])==64
    else:
        assert v["style"] is None and v["digest"] is None


def train(model,images,size):
    data=model.fit(images)
    models={784:model,588:copy(model)}
    low=standard(data[f"280.{size}"])
    other=standard(data[f"588.{size}"])
    combo=formula(low,other,"r15")
    models[588].high=588
    models[588].decision={size:float(combo.max())}
    data[f"other.{size}"]=combo.tolist()
    return models,data


def bench(p,programs,index,pool,fit,jobs,size,engine,opts,probe,log):
    rows,h,_,old=groups(p)
    refs=old+extension(pool,p)
    ids=[r["id"] for r in rows+h]
    ref_ids=[r["id"] for r in refs]
    baseline,oracle=truths(index,jobs,p,ids,ref_ids,size)
    with np.load(parent_file(fit,p+".models.npz")) as f:
        w,bias=f["VH.weight"],f["VH.bias"]
    images=[device_rgb(load_rgb(r)) for r in refs[:size]]
    normal=[device_rgb(load_rgb(r)) for r in rows[:16]]
    model,build=timed(lambda:Adaptive(programs,images,w,bias,784,(size,)))
    (models,setup),cost=timed(lambda:train(model,normal,size))
    for side in SIDES:
        np.testing.assert_array_equal(setup[f"{side}.{size}"],baseline[side,size][0][:16])
    np.testing.assert_array_equal(setup[f"combined.{size}"],oracle[784]["s"][:16])
    np.testing.assert_array_equal(setup[f"other.{size}"],oracle[588]["s"][:16])
    del images,normal
    dev=rows[16:26] if probe else rows[16:]
    ims=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(build=build,fit=cost,setup=setup,ids=[r["id"] for r in dev],train=ids[:16],
           refs=ref_ids[:size],resident_mib=mem,packs={str(s):v for (s,_),v in model.memory.items()}))
    seen={};recorded={};count=0
    for phase,order,indices in cycle(dev,tuple(opts),p):
        for key in order:
            setting=opts[key]
            for i in indices:
                expired()
                (v,name,ids_out),l=request(lambda image:serve(models,engine,setting,image),ims[i])
                # Hash and log the already returned host array outside the timing boundary.
                digest=None
                if ids_out is not None:
                    assert ids_out.shape==(2048,) and ids_out.dtype==np.int32
                    digest=sha(ids_out.tobytes())
                    recorded.setdefault(digest,ids_out)
                v.update(style=name,digest=digest)
                assert seen.setdefault((i,key),v)==v
                verify(v,setting,i,baseline,oracle)
                event=dict(product=p,id=dev[i]["id"],arm=key,index=i,phase=phase,**v,**l,above_mib=l["peak_mib"]-mem)
                print(json.dumps(event,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    assert len(seen)==len(dev)*len(opts)
    keys=sorted(recorded)
    save(p+".outputs.json",dict(digests=keys))
    np.save(OUT/(p+".outputs.npy"),np.stack([recorded[k] for k in keys]) if keys else np.empty((0,2048),np.int32))
    return count


@torch.inference_mode()
def main():
    size=int(sys.argv[1])
    assert size in COUNTS
    probe="--probe" in sys.argv
    asset,first,last,pool,fit,other,check,report588,report784=parents()[:9]
    jobs={read(r)["last"]:r for r in (first,other)}
    assert sorted(jobs)==[588,784]
    assert all(read(read(r)["models"])["fit"]==fit for r in (first,last,other))
    assert all(read(r)["job"]==jobs[s] for r,s in ((report588,588),(report784,784)))
    index=sources([first,last])
    opts=variants(size)
    engine=Review()
    assert engine.meta["source"]==read(check)["compiler"]["source"]
    products=P[:1] if probe else P
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,init=timed(lambda:Small(asset))
        _,resize=timed(lambda:prepare(SIDES))
        programs={};prep={}
        for s in SIDES:
            programs[s],prep[s]=timed(lambda:Early(tower,s))
        count=sum(bench(p,programs,index,pool,fit,jobs,size,engine,opts,probe,log) for p in products)
    assert count==len(opts)*(30 if probe else 1072)
    save("summary.json",dict(asset=asset,source=[first,last],jobs=jobs,fit=fit,pool=pool,size=size,reports=[report588,report784],
        compiler=engine.meta,options=opts,products=products,keys=list(opts),probe=probe,batch=1,warm=10,events=count,
        programs=prep,resize=resize,model=init,env=runtime(),boundary="PIL RGB to host alarm and positive VH centers or host int32[2048]. No logging/IO."))


if __name__=="__main__":
    main()
