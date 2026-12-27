"""DINO29f4. Same support and original-pixel review at fixed or optional second scale."""
import json,sys
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from fastpixels.probe import runtime
from mapfusion.live import peaks,project
from mapfusion.subpixel import SUB
from reservoir.distances import extension
from reservoir.live import Model,COUNTS,STEP,feature,truth,validate,sources
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.bounds import MARGIN
from smalltower.encoder import Small
from smalltower.pairs import formula
from smalltower.peaks import raster
from smalltower.stream import request,cycle
from subpatch.online import local,neighborhoods
from subpatch.service import Early
from timing import observe


def variants(high):
    assert high in (588,784)
    opts={}
    for size in COUNTS:
        for s in dict.fromkeys((280,588,high)):
            algo="group" if s==280 else "hybrid" if size==64 else "tile"
            opts[f"s{s}.n{size}.{algo}"]=(s,size,algo)
        for mode in ("need","rayTop","wide","positive","all"):
            opts[f"d{high}.n{size}.{mode}"]=(0,size,mode)
    return opts


def wide(a,b,n=20):
    return ((a//n-b//n)**2+(a%n-b%n)**2)*1024**2>(100*n)**2


def policy(mode,far,gap):
    if mode=="farWide":
        return "positive" if far else "rayTop"
    if mode in ("guardVH","guardWide"):
        if far and gap<=1.:
            return "positive" if mode=="guardWide" else "need"
        return "rayTop"
    return "rayTop" if mode=="mix" else mode


def second(first,loc,z,far,neighbors,n=20):
    """Immediate neighbors in raster order, using the *observed* first-center offset."""
    valid=neighbors!=first
    if far:
        v=np.asarray(divmod(loc,n*SUB))%SUB-SUB//2
        if np.any(v):
            steps=np.stack(np.divmod(neighbors,n),axis=1)-np.asarray(divmod(first,n))
            z=(steps/np.maximum(np.linalg.norm(steps,axis=1,keepdims=True),1.)*v).sum(1)
    return int(neighbors[np.where(valid,z,-np.inf).argmax()])


def search(bank,q,step,lookup,low,stats,both,limits=(64,256)):
    """Share the high map across alert and shape. Only certified values are returned."""
    n=bank.side//14
    mu,sd=stats
    index=lookup[1]
    bound=bank.bound(q,step).index_select(0,index)
    def mix(raw):
        v=(raw.double()-mu)/sd
        shape=.5*(v+low)
        return torch.stack((v,shape)) if both else shape[None]
    upper=mix(bound)
    eps=MARGIN/sd
    work=0
    for rounds,k in enumerate(limits,1):
        assert k+1<len(q)
        u,i=upper.topk(k+1,dim=1)
        ids=i[:,:k].reshape(-1)
        merged=index.index_select(0,ids)
        selected=q.index_select(0,merged)
        # At 588, stacking the two top-64 lists changes the GEMM reduction
        # order for some keys. Keep the measured, fixed-view query shapes.
        if bank.side==588 and both:
            values=torch.cat([bank.whole(z) for z in selected.split(k)])
        else:
            values=bank.whole(selected)
        resolved=torch.full_like(bound,-torch.inf)
        resolved.scatter_reduce_(0,ids,values,reduce="amax",include_self=True)
        work+=len(ids)
        score,nextval,pair=peaks(mix(resolved),n,bank.x,bank.y)
        if bool((nextval>u[:,-1]+eps).all()):
            return score,pair,work,rounds
    dense=bank.whole(q).index_select(0,index)
    score,_,pair=peaks(mix(dense),n,bank.x,bank.y)
    return score,pair,work+len(q),len(limits)+1


class Adaptive(Model):
    def __init__(self,programs,refs,w,bias,high,counts=COUNTS):
        super().__init__(programs,refs,w,bias,tuple(programs),counts)
        self.high=high
        self.tab=neighborhoods(20)
        self.decision={}

    def fit(self,train):
        setup=super().fit(train)
        for size in self.counts:
            x=standard(setup[f"280.{size}"])
            y=standard(setup[f"{self.high}.{size}"])
            s=formula(x,y,"r15")
            self.decision[size]=float(max(s))
            setup[f"combined.{size}"]=s.tolist()
        return setup

    def present(self,low,raster_ix,src,wide_flag,replace):
        u=self.lookups[280][0].index_select(0,raster_ix)
        near=low[u].cpu().numpy()
        loc=self.centers(280,raster_ix,near)
        if replace:
            b=second(src[0],loc[0],near[0],wide_flag,self.tab[src[0]])
            j=torch.tensor([b],device=low.device)
            hood=low[self.lookups[280][0].index_select(0,j)].cpu().numpy()
            loc[1]=self.centers(280,j,hood)[0]
            return loc,b
        return loc,None

    def serve(self,image,setting):
        side,size,mode=setting
        if side:
            return self.fixed(image,setting)
        rgb=device_rgb(image)
        src=self.bank[280,size]
        d=self.complete(feature(self.programs[280],rgb),280,size)
        left,runner,orig=src.choose(d,"g2")
        mu,sd=self.norm[280,size]
        gap=None
        if mode in ("guardVH","guardWide"):
            val,i,j,v=torch.cat([left[None],orig.double(),runner.double()[None]]).cpu().tolist()
            gap=2.*(val-v)/sd
        else:
            val,i,j=torch.cat([left[None],orig.double()]).cpu().tolist()
        x=(val-mu)/sd
        first=[int(i),int(j)]
        t=self.decision[size]
        need=x-1.5<=t<x+1.5
        far=wide(*first)
        mode=policy(mode,far,gap)
        call=need or mode=="all" or (x>t and (mode=="positive" or (mode=="wide" and far)))
        flag=x>t
        out=dict(head=x,first=first,required=need,called=call,cut=t,work=0,rounds=0,
                 score=None,tail=None,shape=None,size=size,far=far,replacement=None)
        if gap is not None:
            out["gap"]=gap
        pair=first
        side=280
        loc=None
        if flag or call:
            low=(raster(d,20).double()-mu)/sd
        if call:
            side=self.high
            n=side//14
            low_high=project(low.reshape(20,20),n)
            bank=self.bank[side,size]
            q=feature(self.programs[side],rgb)
            both=need or mode=="all"
            val,ids,work,rounds=search(bank,q,STEP[side],self.lookups[side],low_high,self.norm[side,size],both)
            rec=torch.cat((val[:,None],ids.double()),dim=1).cpu().tolist()
            pair=list(map(int,rec[-1][1:]))
            out.update(shape=rec[-1][0],work=work,rounds=rounds)
            if both:
                y=rec[0][0]
                score=min(x+1.5,max(x-1.5,(x+y)/2))
                flag=score>t
                out.update(score=score,tail=rec[0])
            if flag:
                near,where=local(bank,q,ids[-1],self.lookups[side])
                mu,sd=self.norm[side,size]
                grid=.5*((near.double()-mu)/sd+low_high.index_select(0,where).view(2,9))
                loc=self.centers(side,ids[-1],grid.cpu().numpy())
        elif flag:
            loc,out["replacement"]=self.present(low,orig,first,far,mode=="rayTop")
        return dict(**out,side=side,ix=pair,center=loc,flag=flag)


def dense(job,p,ids):
    src=read(job)["source"]
    assert read(src,p+".json")["ids"]==read(job,p+".json")["ids"]==ids
    data={}
    with np.load(parent_file(src,p+".npz")) as f,np.load(parent_file(job,p+".npz")) as loc:
        for size in COUNTS:
            b=str(size)+"x0"
            lo,hi,a="lo."+b,"hi."+b,b+"_"+b
            data[size]=dict(x=f[lo+".score"],y=f[hi+".score"],s=f[a+".score"],first=f[lo+".ix"],
                last=f[hi+".ix"],pair=f[a+".ix"],shape=f[a+".shape"],base=loc[lo+".VH"],
                ray=loc[lo+".ray"],top=loc[lo+".top"],end=loc[a+".VH"])
    return data


def validate_dual(v,d,j,mode,high):
    t=max(d["s"][:16])
    x=d["x"][j]
    assert abs(v["cut"]-t)<1.e-12 and abs(v["head"]-x)<1.e-12 and v["first"]==d["first"][j].tolist()
    need=bool(x-1.5<=t<x+1.5)
    y,z=np.divmod(d["first"][j],20)
    far=bool(np.hypot(*[r[1]-r[0] for r in (y,z)])*1024/20>100)
    flag=bool(d["s"][j]>t)
    call=need or mode=="all" or (x-1.5>t and (mode=="positive" or (mode=="wide" and far)))
    assert (v["required"],v["called"],v["flag"],v["far"])==(need,call,flag,far)
    assert v["side"]==(high if call else 280)
    assert v["ix"]==d["pair" if call else "first"][j].tolist()
    if call:
        assert abs(v["shape"]-d["shape"][j])<1.e-10,(v,d["shape"][j],j)
    else:
        assert v["shape"] is None
    if need or mode=="all":
        assert v["tail"][1:]==d["last"][j].tolist() and abs(v["tail"][0]-d["y"][j])<1.e-10,(v,d["last"][j],d["y"][j],j)
        assert abs(v["score"]-d["s"][j])<1.e-10
    else:
        assert v["tail"] is None and v["score"] is None
    method="end" if call else ("ray" if far else "top") if mode=="rayTop" else "base"
    assert v["center"]==(d[method][j].tolist() if flag else None)
    if flag and method in ("ray","top"):
        yy,xx=divmod(v["center"][1],20*SUB)
        assert v["replacement"]==yy//SUB*20+xx//SUB
    else:
        assert v["replacement"] is None


def bench(p,programs,index,job,pool,fit,opts,probe,log):
    rows,h,g,old=groups(p)
    refs=old+extension(pool,p)
    ids=[r["id"] for r in rows+h]
    ref_ids=[r["id"] for r in refs]
    target=truth(index,p,ids,ref_ids)
    oracle=dense(job,p,ids)
    high=read(job)["last"]
    with np.load(parent_file(fit,p+".models.npz")) as f:
        w,bias=f["VH.weight"],f["VH.bias"]
    images=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    model,build=timed(lambda:Adaptive(programs,images,w,bias,high))
    setup,cost=timed(lambda:model.fit(train))
    for (s,size),u in target.items():
        if s in programs:
            np.testing.assert_array_equal(setup[f"{s}.{size}"],u[0][:16])
            np.testing.assert_array_equal(setup[f"combined.{size}"],oracle[size]["s"][:16])
    del train,images
    dev=rows[16:26] if probe else rows[16:]
    ims=[load_rgb(r) for r in dev]
    mem=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(build=build,fit=cost,setup=setup,ids=[r["id"] for r in dev],train=ids[:16],
          refs=ref_ids,resident_mib=mem,packs={f"{side}.{size}":u for (side,size),u in model.memory.items()}))
    seen={};count=0
    for phase,order,indices in cycle(dev,tuple(opts),p):
        for key in order:
            for i in indices:
                expired()
                v,l=request(lambda image:model.serve(image,opts[key]),ims[i])
                assert seen.setdefault((i,key),v)==v
                side,size,mode=opts[key]
                if side:
                    validate(v,target,i+16)
                else:
                    validate_dual(v,oracle[size],i+16,mode,high)
                event=dict(product=p,id=dev[i]["id"],arm=key,index=i,phase=phase,**v,**l,above_mib=l["peak_mib"]-mem)
                print(json.dumps(event,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    assert len(seen)==len(dev)*len(opts)
    return count


@torch.inference_mode()
def main():
    asset,first,last,pool,fit,report=parents()[:6]
    job=read(report)["source"]
    assert job in parents()
    high=read(job)["last"]
    assert read(job)["first"]==280 and read(report)["source"]==job
    assert all(read(read(r)["models"])["fit"]==fit for r in (first,last,job))
    index=sources([first,last])
    probe="--probe" in sys.argv
    opts=variants(high)
    products=P[:1] if probe else P
    sides=tuple(dict.fromkeys((280,588,high)))
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,init=timed(lambda:Small(asset))
        _,resize=timed(lambda:prepare(sides))
        programs={};prep={}
        for s in sides:
            programs[s],prep[s]=timed(lambda:Early(tower,s))
        count=sum(bench(p,programs,index,job,pool,fit,opts,probe,log) for p in products)
    assert count==len(opts)*(30 if probe else 1072)
    save("summary.json",dict(asset=asset,source=[first,last],fit=fit,pool=pool,dual=job,high=high,report=report,
         options=opts,products=products,keys=list(opts),probe=probe,batch=1,warm=10,events=count,programs=prep,
         resize=resize,model=init,env=runtime(),boundary="PIL RGB to host decision and any VH centers. Resident B1."))


if __name__=="__main__":
    main()
