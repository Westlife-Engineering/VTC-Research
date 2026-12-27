"""DINO26b6. Measure center estimation from the pixels acquired so far.

Dispatch only upon an actual positive decision. The ordinary B12 path
never executes an intermediate output norm, and reads no prior request.
"""
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from fastpixels.probe import runtime
from mapfusion.subpixel import SUB,move
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.check_peaks import Several
from smalltower.stream import cycle,request
from subpatch.features import average,COORDS,quantize
from subpatch.online import System,SIZES,FIXED,DELTA,center,expected,actual
from timing import observe

GROUPS={"rich":("median","HR","VH","VHR"),"cheap":("median","HR","MG","plainMG")}
STAGES=FIXED+("shape50.need","shape50.positive","shape25.need","shape25.positive")


def designs(group):
    return tuple(k+"."+j for j in GROUPS[group] for k in STAGES)


def models(fit,cheap,p):
    params={}
    for j,names in ((fit,("HR","VH","VHR")),(cheap,("MG","plainMG"))):
        with np.load(parent_file(j,p+".models.npz")) as f:
            for name in names:
                params[name]=(f[name+".weight"],f[name+".bias"])
    return params


class Early:
    def __init__(self,tower,side):
        self.inner=Several(tower,side,(3,12))
        self.input=self.inner.input
        self.side=side

    def capture(self):
        self.third,end=self.inner.capture()
        return (end,)


def local_features(method,z,pixels,early):
    z=z.astype(float)
    med=average(np.maximum(z-np.median(z,axis=1,keepdims=True),0.),DELTA)
    reduced=method in ("MG","plainMG")
    pieces=[]
    if early is not None:
        pieces.append(early)
    if reduced:
        pieces.append(med)
    else:
        v=z-z[:,4:5]
        warm=average(np.exp(z-z.max(1,keepdims=True)),DELTA)
        pieces.extend((v/np.maximum(z.std(-1,keepdims=True),1.e-9),v,med,warm))
    if pixels is not None:
        a=pixels.astype(float)
        gy,gx=np.gradient(a,axis=(1,2))
        grad=np.sqrt((gy**2+gx**2).mean(-1)).reshape(-1,196)
        pieces.append(average(grad,COORDS))
        if not reduced:
            rgb=a.reshape(-1,196,3)
            pieces.append(average(abs(rgb-np.median(rgb,axis=1,keepdims=True)).mean(-1),COORDS))
    return np.hstack(pieces)


class Geometric(System):
    def __init__(self,programs,refs,params):
        super().__init__(programs[False],refs)
        self.modes=programs
        self.params=params
        # The 14x14 square at each raster patch. Avoid materializing a
        # reordered copy of the entire image for the two selected sites.
        self.origins={}
        self.inside={}
        for side in SIZES:
            p=torch.arange((side//14)**2,device="cuda")
            self.origins[side]=(p//(side//14))*14*side+(p%(side//14))*14
            k=torch.arange(14,device="cuda")
            self.inside[side]=(k[:,None]*side+k[None]).reshape(1,-1)

    def locate(self,ix,n,z):
        method=self.method
        if method=="median":
            return center(ix,n,z)
        side=14*n
        prog=self.programs[side]
        ids=torch.tensor(ix,device="cuda")
        pix=None;tokens=None
        if method!="VH":
            sel=self.origins[side].index_select(0,ids)[:,None]+self.inside[side]
            pix=prog.input.view(-1,3).index_select(0,sel.flatten()).view(2,14,14,3)
        if "V" in method:
            selected=self.lookups[side][1].index_select(0,ids)
            v=prog.third.view(-1,384).index_select(0,selected)
            tokens=F.normalize(v.float(),dim=-1).half()
        a=None if pix is None else pix.cpu().numpy()
        b=None if tokens is None else tokens.cpu().numpy().astype(float)
        features=local_features(method,z,a,b)
        weight,bias=self.params[method]
        delta=features@weight+bias
        return move(np.array([ix]),n,quantize(delta[None]))[0].tolist()

    def call(self,image,key):
        phase,method=key.rsplit(".",1)
        self.method=method
        self.programs=self.modes["V" in method]
        return self.infer(image,phase+".alert")


def labels(job,cheap,p):
    cfg=read(job)
    fixed=cfg["fixed"]
    with np.load(parent_file(fixed,p+".npz")) as f:
        ref={k:f[k] for k in f.files if k.endswith((".score",".ix"))}
    with np.load(parent_file(job,p+".loc.npz")) as f:
        loc={k:f[k] for k in f.files}
    with np.load(parent_file(cheap,p+".models.npz")) as f:
        par={k:f[k] for k in f.files}
    source=cfg["index"][p]
    with np.load(parent_file(source,p+".npz")) as f:
        for tag in read(source)["views"]:
            n=int(tag[:3])//14 if tag[0].isdigit() else 56
            c=loc[tag+".zero.ix"]
            ix=((c//(n*SUB))//SUB)*n+(c%(n*SUB))//SUB
            q=f[tag+".features"][:,:,[402,403,406,407]]
            for k in ("MG","plainMG"):
                v=q@par[k+".weight"]+par[k+".bias"]
                loc[tag+"."+k+".ix"]=move(ix,n,quantize(v))
    with np.load(parent_file(cheap,p+".pred.npz")) as f:
        for k in ("MG","plainMG"):
            np.testing.assert_array_equal(loc["280b12."+k+".ix"],f[k+".ix"])
    return ref,loc


def desired(key,j,ref,loc):
    stage,method=key.rsplit(".",1)
    alarm,call,side,ix,pos=expected(ref,stage+".alert",j)
    if alarm:
        tag=stage if stage in FIXED else (stage.split(".")[0] if call else "280b12")
        pos=loc[tag+"."+method+".ix"][j].tolist()
    return alarm,call,side,ix,pos


def bench(job,fit,cheap,p,programs,keys,probe,log,plan=None):
    rows,h,g,refs=groups(p)
    ref,loc=labels(job,cheap,p)
    ids=[r["id"] for r in rows+h]
    assert ids==read(job,p+".json")["ids"]
    images=[device_rgb(load_rgb(r)) for r in refs]
    training=[device_rgb(load_rgb(r)) for r in rows[:16]]
    params=models(fit,cheap,p)
    model,build=timed(lambda:Geometric(programs,images,params))
    setup,fit_time=timed(lambda:model.fit_all(training))
    del training,images
    dev=rows[16:26] if probe else rows[16:]
    ims=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(build=build,fit=fit_time,setup=setup,ids=[r["id"] for r in dev],
         train=ids[:16],refs=[r["id"] for r in refs],resident_mib=mem))
    seen={};count=0
    for phase,order,indices in cycle(dev,keys,p):
        for arm in order:
            for i in indices:
                expired()
                run_arm,target=(arm,arm) if plan is None else plan(arm,i)
                v,l=request(lambda image:model.call(image,run_arm),ims[i])
                assert v==seen.setdefault((arm,i),v)
                truth=desired(target,i+16,ref,loc)
                assert actual(v)==truth,(p,i,arm,truth,v)
                event=dict(product=p,id=dev[i]["id"],arm=arm,index=i,phase=phase,**v,**l,above_mib=l["peak_mib"]-mem)
                print(json.dumps(event,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    assert len(seen)==len(dev)*len(keys)
    return count


@torch.inference_mode()
def main():
    asset,job,cheap=parents()[:3]
    fit=read(job)["fit"]
    assert read(cheap)["fit"]==fit
    group=sys.argv[1]
    keys=designs(group)
    probe="--probe" in sys.argv
    products=P[:1] if probe else P
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,init=timed(lambda:Small(asset))
        _,resize=timed(lambda:prepare(SIZES))
        programs={False:{},True:{}}
        prep={}
        for early in (False,True):
            if early and group=="cheap":
                continue
            for s in SIZES:
                programs[early][s],prep[str((early,s))]=timed(lambda:Early(tower,s) if early else Several(tower,s,(12,)))
        count=sum(bench(job,fit,cheap,p,programs,keys,probe,log) for p in products)
    assert count==len(keys)*(30 if probe else 1072)
    save("summary.json",dict(asset=asset,source=job,fit=fit,cheap=cheap,group=group,keys=keys,products=products,
        batch=1,probe=probe,warm=10,events=count,sub=SUB,programs=prep,resize=resize,model=init,env=runtime(),
        boundary="Resident programs, banks, training and frozen location heads. Alert first. If positive, two 15x centers."))


if __name__=="__main__":
    main()
