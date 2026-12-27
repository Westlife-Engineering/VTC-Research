"""DINO29f3. Resident multi-size support. PIL RGB to alarm and optional two VH centers."""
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
from fastpixels.probe import runtime
from mapfusion.subpixel import move
from reservoir.bank import Packed
from reservoir.distances import extension
from reservoir.witness import Witness
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from smalltower.stream import request,cycle
from subpatch.features import quantize
from subpatch.online import grid,local
from subpatch.service import Early,local_features
from timing import observe

SIDES=(280,392,588,784)
COUNTS=(8,32,64)
STEP={280:0,392:2,588:3,784:4}


def variants():
    opts={}
    for s in SIDES:
        for size in COUNTS:
            modes=["group"] if s==280 else ["direct"] if s==392 and size==8 else ["tile"]
            if size==64 and s!=280:
                modes.extend(("cell","witness","hybrid"))
            for opt in modes:
                opts[f"s{s}.n{size}.{opt}"]=(s,size,opt)
    return opts


def feature(prog,rgb):
    f,=upload(prog,rgb)
    return F.normalize(f.float().view(-1,384),dim=-1)


def rule(side):
    return "g2" if side<588 else "far32"


def arrays(banks,half,pieces):
    seen={}
    for a in [b.keys for b in banks.values()]+[z for b in banks.values() for v in b.tile.values() for z in v]+pieces+half:
        storage=a.untyped_storage()
        seen[storage.data_ptr()]=storage.nbytes()
    return sum(seen.values())/2**20


class Model:
    def __init__(self,programs,refs,w,bias,sides=SIDES,counts=COUNTS):
        self.programs=programs
        self.sides=sides
        self.counts=counts
        self.w=w
        self.bias=bias
        self.lookups={}
        self.bank={}
        self.fast={}
        self.raw=[]
        self.memory={}
        for side in sides:
            expired()
            td=[feature(programs[side],r).view(-1,4,384) for r in refs]
            src=torch.stack(td)
            self.lookups[side]=grid(side)
            for size in counts:
                t=STEP[side]
                tiles=sorted({1,t}) if t and size==64 else [t] if t else []
                b=Packed(src[:size],side,tiles)
                self.bank[side,size]=b
                if side==280:
                    if not self.raw:
                        self.raw=[src[j:j+8].permute(1,0,2,3).reshape(-1,384).contiguous()
                                  for j in range(0,len(src),8)]
                    self.memory[side,size]=arrays({},[],self.raw[:size//8])
                else:
                    v=[]
                    if size==64:
                        self.fast[side]=Witness(b)
                        v=[self.fast[side].low]
                    self.memory[side,size]=arrays({size:b},v,[])
            del src,td

    def complete(self,q,side,size):
        if side!=280:
            return self.bank[side,size].whole(q)
        # At 280, a change in GEMM width affects rounding. Use the exact 8-way grouping.
        d=1-(q@self.raw[0].T).amax(1)
        for keys in self.raw[1:size//8]:
            d=torch.minimum(d,1-(q@keys.T).amax(1))
        return d

    def fit(self,train):
        data={}
        self.norm={}
        self.cut={}
        for side in self.sides:
            values={size:[] for size in self.counts}
            for r in train:
                expired()
                q=feature(self.programs[side],r)
                for size in self.counts:
                    d=self.complete(q,side,size)
                    values[size].append(float(self.bank[side,size].choose(d,rule(side))[0]))
            for size,nums in values.items():
                self.norm[side,size]=float(np.mean(nums)),float(np.std(nums))
                self.cut[side,size]=max(nums)
                data[f"{side}.{size}"]=nums
        return data

    def centers(self,side,ix,neighborhood):
        # B3 is the live tensor of this input. Compute the same affine transform as the frozen head.
        prog=self.programs[side]
        a=self.lookups[side][1].index_select(0,ix)
        tok=F.normalize(prog.third.view(-1,384).index_select(0,a).float(),dim=-1).half()
        u=local_features("VH",neighborhood,None,tok.cpu().numpy().astype(float))
        delta=quantize(u@self.w+self.bias)
        return move(ix.cpu().numpy(),side//14,delta).tolist()

    def fixed(self,image,setting):
        side,size,kind=setting
        bank=self.bank[side,size]
        q=feature(self.programs[side],device_rgb(image))
        near=None
        dense=None
        recovered=False
        extra=0
        approx=0
        tile=0
        if kind in ("group","direct"):
            dense=self.complete(q,side,size)
            score,_,ix=bank.choose(dense,rule(side))
            work,rounds,full=len(q),1,True
        elif kind in ("tile","cell"):
            tile=STEP[side] if kind=="tile" else 1
            score,ix,work,rounds,full=bank.solve(q,rule(side),bank,tile)
        else:
            assert kind in ("witness","hybrid")
            fast=self.fast[side]
            approx=128
            tile=1
            ix,bound=fast.refine(q,tile,approx)
            score,ok,near=fast.certify(q,ix,bound)
            work,rounds,full=18,0,False
            if not bool(ok):
                recovered=True
                extra=STEP[side] if kind=="hybrid" else 1
                score,ix,cost,rounds,full=bank.solve(q,rule(side),bank,extra)
                work+=cost
                near=None
        score,i,j=torch.cat([score[None],ix.double()]).cpu().tolist()
        t=self.cut[side,size]
        flag=score>t
        centers=None
        if flag:
            if near is None:
                if dense is None:
                    near=local(bank,q,ix,self.lookups[side])[0]
                    work+=18
                else:
                    near=raster(dense,side//14)[self.lookups[side][0].index_select(0,ix)]
            mu,sd=self.norm[side,size]
            centers=self.centers(side,ix,(near.cpu().numpy().astype(float)-mu)/sd)
        # work counts every global FP32 row, including neighborhoods and failures.
        dots=(work+approx)*size*len(q)+4*(tile**2+extra**2)*len(q)*size+approx
        return dict(flag=flag,ix=[int(i),int(j)],score=score,cut=t,center=centers,work=work,
             tile=tile,recovery_tile=extra,approx=approx,rounds=rounds,full=full,dots=dots,
             recovered=recovered,side=side,size=size,called=False)


def sources(jobs):
    # Two disjoint scale pairs supply the four archived dense baselines.
    out={}
    for run in jobs:
        cfg=read(run)
        raw=read(cfg["source"])
        for where,label in (("first","low"),("last","high")):
            side=cfg[where]
            assert side not in out and raw[where]==side
            out[side]=(run,raw[label],"lo." if where=="first" else "hi.")
    assert sorted(out)==list(SIDES)
    return out


def truth(index,p,ids,ref_ids):
    targets={}
    for side,(run,raw,kind) in index.items():
        info=read(raw,p+".json")
        assert info["ids"]==read(run,p+".json")["ids"]==ids and info["refs"]==ref_ids
        with np.load(parent_file(run,p+".npz")) as loc,np.load(parent_file(raw,p+".npz")) as source:
            for size in COUNTS:
                a="block"+str(size)+".0."
                targets[side,size]=(source[a+"raw"],source[a+"ix"],loc[kind+str(size)+"x0.VH"])
    return targets


def validate(v,base,j):
    scores,positions,loc=base[v["side"],v["size"]]
    assert v["score"]==scores[j] and v["cut"]==scores[:16].max()
    assert v["ix"]==positions[j].tolist() and v["flag"]==(scores[j]>v["cut"])
    assert v["center"]==(loc[j].tolist() if v["flag"] else None)


def bench(p,programs,index,pool,fit,opts,probe,log):
    rows,h,g,old=groups(p)
    refs=old+extension(pool,p)
    ids=[r["id"] for r in rows+h]
    ref_ids=[r["id"] for r in refs]
    target=truth(index,p,ids,ref_ids)
    with np.load(parent_file(fit,p+".models.npz")) as f:
        w,bias=f["VH.weight"],f["VH.bias"]
    images=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    model,build=timed(lambda:Model(programs,images,w,bias))
    setup,cost=timed(lambda:model.fit(train))
    for (side,size),u in target.items():
        np.testing.assert_array_equal(setup[f"{side}.{size}"],u[0][:16])
    del train,images
    dev=rows[16:26] if probe else rows[16:]
    ims=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(build=build,fit=cost,setup=setup,ids=[r["id"] for r in dev],
        train=ids[:16],refs=ref_ids,resident_mib=mem,
        packs={f"{side}.{size}":u for (side,size),u in model.memory.items()}))
    seen={};count=0
    for phase,order,indices in cycle(dev,tuple(opts),p):
        for key in order:
            for i in indices:
                expired()
                v,l=request(lambda image:model.fixed(image,opts[key]),ims[i])
                assert seen.setdefault((i,key),v)==v
                validate(v,target,i+16)
                event=dict(product=p,id=dev[i]["id"],arm=key,index=i,phase=phase,**v,**l,above_mib=l["peak_mib"]-mem)
                print(json.dumps(event,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    assert len(seen)==len(dev)*len(opts)
    return count


@torch.inference_mode()
def main():
    asset,first,last,pool,fit=parents()[:5]
    index=sources([first,last])
    assert all(read(read(r)["models"])["fit"]==fit for r in (first,last))
    probe="--probe" in sys.argv
    opts=variants()
    products=P[:1] if probe else P
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,init=timed(lambda:Small(asset))
        _,resize=timed(lambda:prepare(SIDES))
        programs={};prep={}
        for s in SIDES:
            programs[s],prep[s]=timed(lambda:Early(tower,s))
        count=sum(bench(p,programs,index,pool,fit,opts,probe,log) for p in products)
    assert count==len(opts)*(30 if probe else 1072)
    save("summary.json",dict(asset=asset,source=[first,last],fit=fit,pool=pool,options=opts,products=products,
        keys=list(opts),probe=probe,batch=1,warm=10,events=count,programs=prep,resize=resize,model=init,env=runtime(),
        boundary="PIL RGB to host alarm + positive VH centers. Resident banks, programs, T16 scores. All paths B1."))


if __name__=="__main__":
    main()
