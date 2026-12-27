"""DINO26c1/c2. Matched median-excess centroids on an actual input.

The on-demand high map is incomplete. Recheck the 18 neighbors of two
selected sites. Never substitute upper bounds for measured distances.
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
from mapfusion.live import TwoMaps
from mapfusion.subpixel import SUB
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.check_peaks import Several,stores
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from smalltower.stream import cycle,request
from timing import observe

FIXED=("280b12","336b12","504b12","588b12","588b12f","672b12","784b12f")
REPORT=FIXED+("shape50.need","shape50.positive","shape50.all","shape25.need","shape25.positive",
          "shape50.need.raw","shape50.positive.raw","588b12.raw")
ON_ALERT=FIXED+("shape50.need","shape50.positive","shape50.all")
ARMS=REPORT+tuple(k+".alert" for k in ON_ALERT)
SIZES=(280,336,504,588,672,784)
LENGTH={504:18,588:18,672:18,784:18}
DELTA=np.stack(np.meshgrid([-1,0,1],[-1,0,1],indexing="ij"),axis=-1).reshape(9,2)


def neighborhoods(n):
    y,x=np.divmod(np.arange(n*n),n)
    return ((y[:,None]+DELTA[:,0]).clip(0,n-1)*n+(x[:,None]+DELTA[:,1]).clip(0,n-1)).astype(np.int64)


def center(ix,n,z):
    if z is not None:
        u=z.astype(float)
        wt=np.maximum(u-np.median(u,axis=1,keepdims=True),0.)
        v=wt@DELTA/np.maximum(wt.sum(1,keepdims=True),1.e-12)
        off=np.rint(SUB*v.clip(-.5,.5)).astype(int).clip(-(SUB//2),SUB//2)
    else:
        off=np.zeros((2,2),int)
    y,x=np.divmod(ix,n)
    return ((y*SUB+SUB//2+off[:,0])*(n*SUB)+x*SUB+SUB//2+off[:,1]).tolist()


def widen(mode,left):
    """Only for a positive decision already fixed by the first score."""
    if mode in ("wide","wider"):
        a,b=left
        radius=100 if mode=="wide" else 200
        return ((a//20-b//20)**2+(a%20-b%20)**2)*1024**2>(radius*20)**2
    assert mode in ("need","positive","all")
    return mode=="positive"


def grid(side):
    n=side//14
    return torch.tensor(neighborhoods(n),device="cuda"),raster(torch.arange(n*n,device="cuda"),n)


def local(bank,q,ix,lookup):
    tab,perm=lookup
    ids=tab.index_select(0,ix).flatten()
    merged=perm.index_select(0,ids)
    assert len(merged)==18
    scores=bank.whole(q.index_select(0,merged)).view(2,9)
    return scores,ids


class System(TwoMaps):
    locate=staticmethod(center)

    def __init__(self,programs,refs,sizes=SIZES):
        super().__init__(programs,280,784,refs)
        self.banks={280:self.a,784:self.b}
        assert sizes[0]==280 and sizes[-1]==784
        for side in sizes[1:-1]:
            self.banks[side]=stores(programs[side],refs)[12]
        self.lookups={s:grid(s) for s in sizes}
        p=torch.arange(56,device="cuda")
        lo=(2*p+1)*20//112
        self.lo=(lo[:,None]*20+lo[None]).flatten()
        self.fixedcut={}
        self.norm={}

    def feat(self,rgb,side):
        x=super().feat(rgb,side)
        self.current=x
        return x

    def fit_all(self,train):
        conf=self.fit(train)
        dat={}
        for k in FIXED:
            side=int(k[:3])
            bank=self.banks[side]
            rule="far32" if k.endswith("f") else "g2"
            z=[float(bank.choose(bank.whole(self.feat(im,side)),rule)[0]) for im in train]
            dat[k]=z
            self.norm[k]=(np.mean(z),np.std(z))
            self.fixedcut[k]=max(z)
        return dict(two=conf,direct=dat)

    def fixed(self,rgb,k,correct,alert_only):
        side=int(k[:3])
        n=side//14
        rule="far32" if k.endswith("f") else "g2"
        bank=self.banks[side]
        h,=upload(self.programs[side],rgb)
        if not bank.step:
            q=F.normalize(h.float().view(-1,384),dim=-1)
            d=bank.whole(q)
            value,_,ix=bank.choose(d,rule)
            work,rounds=n*n,1
        else:
            value,ix,work,rounds=bank.complete(h,rule)
        score,i,j=torch.cat([value[None],ix.double()]).cpu().tolist()
        pair=[int(i),int(j)]
        t=self.fixedcut[k]
        report=not alert_only or score>t
        extra=0
        z=None
        if report and correct:
            if bank.step:
                q=F.normalize(h.float().view(-1,384),dim=-1)
                near,_=local(bank,q,ix,self.lookups[side])
                extra=LENGTH[side]
            else:
                near=raster(d,n)[self.lookups[side][0].index_select(0,ix)]
            mu,sd=self.norm[k]
            z=(near.cpu().numpy().astype(float)-mu)/sd
        refined=self.locate(pair,n,z) if report else None
        return dict(score=score,cut=t,flag=score>t,side=side,called=False,ix=pair,center=refined,
                    work=work,rounds=rounds,extra=extra)

    def two(self,rgb,report,mode,correct,alert_only):
        x,left,dist=self.begin(rgb)
        t=self.cut["mean.bound"]
        required=x-1.5<=t<x+1.5
        call=required or mode=="all" or (x>t and widen(mode,left))
        flag=x>t
        out=dict(head=x,first=left,required=required,called=call,cut=t,extra=0,work=0,rounds=0)
        near=None
        if call:
            keys=("high",report) if (required or mode=="all") else (report,)
            tail,work,r=self.read(rgb,dist,keys)
            if "high" in tail:
                mixed=min(x+1.5,max(x-1.5,.5*(x+tail["high"][0])))
                assert required or (mixed>t)==flag
                flag=mixed>t
                out.update(score=mixed)
            out.update(tail=tail,work=work,rounds=r)
            ix=tail[report][1]
            side=784
            if correct and (flag or not alert_only):
                low=raster(dist,20)
                high,ids=local(self.b,self.current,torch.tensor(ix,device="cuda"),self.lookups[side])
                sample=low.index_select(0,self.lo.index_select(0,ids))
                alpha=.5 if report=="shape50" else .25
                near=alpha*self.normalize(sample,280).view(2,9)+(1.-alpha)*self.normalize(high,784)
                out["extra"]=LENGTH[side]
        else:
            ix=left
            side=280
            if correct and (flag or not alert_only):
                low=raster(dist,20)
                near=low[self.lookups[side][0].index_select(0,torch.tensor(ix,device="cuda"))]
                near=self.normalize(near,280)
        final=None
        if flag or not alert_only:
            final=self.locate(ix,side//14,None if near is None else near.cpu().numpy())
        return dict(**out,ix=ix,center=final,side=side,flag=flag)

    def infer(self,image,arm):
        rgb=device_rgb(image)
        alert_only=arm.endswith(".alert")
        arm=arm.removesuffix(".alert")
        correct=not arm.endswith(".raw")
        arm=arm.removesuffix(".raw")
        if arm in FIXED:
            return self.fixed(rgb,arm,correct,alert_only)
        return self.two(rgb,*arm.split("."),correct,alert_only)


def expected(archive,arm,i):
    alert_only=arm.endswith(".alert")
    arm=arm.removesuffix(".alert")
    method="zero" if arm.endswith(".raw") else "median"
    key=arm.removesuffix(".raw")
    if key in FIXED:
        s=archive[key+".score"]
        call=False
        where=key
        side=int(key[:3])
    else:
        report,mode=key.split(".")
        s=archive["mean.score"]
        x=archive["280b12.score"][i]
        t=max(s[:16])
        call=bool(x-1.5<=t<x+1.5 or mode=="all" or (mode=="positive" and x>t))
        where=report if call else "280b12"
        side=784 if call else 280
    refined=archive[where+"."+method+".ix"][i]
    n=side//14
    y,x=np.divmod(refined,n*SUB)
    pair=(y//SUB*n+x//SUB).tolist()
    alarm=bool(s[i]>max(s[:16]))
    return alarm,call,side,pair,refined.tolist() if alarm or not alert_only else None


def actual(v):
    return v["flag"],v["called"],v["side"],v["ix"],v["center"]


def bench(p,programs,reference,probe,log):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    assert ids==read(reference,p+".json")["ids"]
    with np.load(parent_file(reference,p+".npz")) as src:
        ref={k:src[k] for k in src.files if k.endswith((".ix",".score"))}
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    bank=[device_rgb(load_rgb(r)) for r in refs]
    model,build=timed(lambda:System(programs,bank))
    fitted,fit=timed(lambda:model.fit_all(train))
    del train,bank
    dev=rows[16:26] if probe else rows[16:]
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(build=build,fit=fit,setup=fitted,ids=[r["id"] for r in dev],
         train=ids[:16],refs=[r["id"] for r in refs],resident_mib=base))
    ims=[load_rgb(r) for r in dev]
    seen={}
    count=0
    for phase,order,pos in cycle(ims,ARMS,p):
        for arm in order:
            for i in pos:
                expired()
                result,metrics=request(lambda im:model.infer(im,arm),ims[i])
                assert seen.setdefault((arm,i),result)==result
                want=expected(ref,arm,i+16)
                assert actual(result)==want,(p,arm,i,want,result)
                event=dict(product=p,id=dev[i]["id"],arm=arm,index=i,phase=phase,**result,**metrics,
                           above_mib=metrics["peak_mib"]-base)
                print(json.dumps(event,allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    assert len(seen)==len(dev)*len(ARMS)
    return count


@torch.inference_mode()
def main():
    asset,reference,verified=parents()[:3]
    assert read(verified)["asset"]==asset and read(reference)["prior"]==read(verified)["parent"]
    probe="--probe" in sys.argv
    products=P[:1] if probe else P
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,model=timed(lambda:Small(asset))
        _,warm=timed(lambda:prepare(SIZES))
        programs={};prep={}
        for s in SIZES:
            programs[s],prep[s]=timed(lambda:Several(tower,s,(12,)))
        count=sum(bench(p,programs,reference,probe,log) for p in products)
    assert count==len(ARMS)*(30 if probe else 1072)
    save("summary.json",dict(reference=reference,asset=asset,verified=verified,model=model,programs=prep,env=runtime(),
        products=products,resize=warm,arms=ARMS,warm=10,total=count,probe=probe,batch=1,sub=SUB,
        boundary="Resident banks and graphs. PIL RGB through host alert and two integer centers on a 15x patch lattice. Suffix .alert skips refinement and returns no center on negatives.",
        cost="18 unpadded queries for a sparse neighborhood. The decision and the peak pair are always computed.",
        length=LENGTH))


if __name__=="__main__":
    main()
