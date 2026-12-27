"""DINO23b. Resolve far-separated peaks in one or several projected maps.

All active maps are affine functions of one high-resolution distance field
with strictly positive slopes. For each, the restricted-bank field supplies
an upper bound. Resolve a separate prefix per target, in one shared GEMM.
Check both peak IDs and all selected scores against full-bank replay.
"""
import numpy as np
import torch
import torch.nn.functional as F
from common import expired,save,parent_file
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.bounds import MARGIN
from smalltower.check_peaks import Several,stores
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload

WEIGHTS={"high":0.,"shape25":.25,"shape50":.5}
PLAN=(("high",),("shape25",),("shape50",),("high","shape25"),("high","shape50"))


def peaks(z,n,x,y):
    first,i=z.max(1)
    d2=(x-i[:,None]%n).square()+(y-i[:,None]//n).square()
    ok=d2*1024**2>(32*n)**2
    second,j=z.masked_fill(~ok,-torch.inf).max(1)
    return .5*(first+second),second,torch.stack([i,j],dim=1)


def project(source,n):
    m=source.shape[-1]
    i=(torch.arange(n,device=source.device,dtype=torch.int64)*2+1)*m//(2*n)
    return source.index_select(0,i).index_select(1,i).flatten()


def init_info(bank):
    return dict(side=bank.side,tile=bank.step,full_bytes=bank.keys.numel()*bank.keys.element_size(),
                tiles_bytes=sum(bank.bytes().values()))


class TwoMaps:
    def __init__(self,programs,low,high,refs):
        self.low,self.high=low,high
        self.programs=programs
        self.a,self.b=[stores(programs[s],refs)[12] for s in (low,high)]
        assert not self.a.step and self.b.step
        self.n=n=high//14
        device=self.a.keys.device
        self.index=raster(self.b.index,n)
        self.mix={}
        for keys in (*PLAN,tuple(WEIGHTS)):
            ls=torch.tensor([WEIGHTS[k] for k in keys],device=device,dtype=torch.float64)
            self.mix[keys]=ls[:,None]
        self.stats={}
        self.cut={}

    def feat(self,rgb,side):
        x,=upload(self.programs[side],rgb)
        return F.normalize(x.float().view(-1,384),dim=-1)

    def normalize(self,values,side):
        mu,sd=self.stats[side]
        return (values.double()-mu)/sd

    def raw(self,rgb):
        d=self.a.whole(self.feat(rgb,self.low))
        z,_,ix=self.a.choose(d,"g2")
        return z,ix,d

    def begin(self,rgb):
        z,ix,d=self.raw(rgb)
        x,i,j=torch.cat([self.normalize(z,self.low)[None],ix.double()]).cpu().tolist()
        return x,[int(i),int(j)],d

    def finish(self,rgb,first,keys,limits=(64,256)):
        q=self.feat(rgb,self.high)
        alpha=self.mix[keys]
        n=self.n
        beta=1.-alpha
        if keys==("high",):
            low=0.
        else:
            m=self.low//14
            field=self.normalize(raster(first,m),self.low).reshape(m,m)
            low=alpha*project(field,n)
        def mix(value):
            return beta*self.normalize(value,self.high)+low
        def choose(raw):
            return peaks(mix(raw),n,self.b.x,self.b.y)
        work=0
        if limits:
            bound=self.b.bound(q,self.b.step).index_select(0,self.index)
            upper=mix(bound)
            eps=beta[:,0]*(MARGIN/self.stats[self.high][1])
            for phase,k in enumerate(limits,1):
                assert k+1<len(q)
                u,i=upper.topk(k+1,dim=1)
                ids=i[:,:k].reshape(-1)
                merged=self.index.index_select(0,ids)
                values=self.b.whole(q.index_select(0,merged))
                # Two rows in the same GEMM may request an identical point.
                # Reduce with max rather than an unordered duplicate write.
                resolved=torch.full_like(bound,-torch.inf)
                resolved.scatter_reduce_(0,ids,values,reduce="amax",include_self=True)
                work+=len(ids)
                score,second,pair=choose(resolved)
                if bool((second>u[:,-1]+eps).all()):
                    return score,pair,work,phase
        raw=self.b.whole(q).index_select(0,self.index)
        score,_,pair=choose(raw)
        return score,pair,work+len(q),len(limits)+1

    def read(self,rgb,first,keys,limits=(64,256)):
        score,pair,work,phase=self.finish(rgb,first,keys,limits)
        out=torch.cat([score[:,None],pair.double()],dim=1).cpu().tolist()
        return {k:(z,[int(i),int(j)]) for k,(z,i,j) in zip(keys,out,strict=True)},work,phase

    def fit(self,train):
        assert len(train)==16
        first=[self.raw(rgb) for rgb in train]
        end=[self.b.choose(self.b.whole(self.feat(rgb,self.high)),"far32")[0] for rgb in train]
        for side,z in ((self.low,[item[0] for item in first]),(self.high,end)):
            a=torch.stack(z).cpu().numpy()
            assert a.std()>1.e-8
            self.stats[side]=(float(a.mean()),float(a.std()))
        data=[]
        for rgb,(z,ix,d) in zip(train,first,strict=True):
            x=float(self.normalize(z,self.low))
            values,_,_=self.read(rgb,d,tuple(WEIGHTS),())
            row={k:v[0] for k,v in values.items()}
            row.update(first=x,mean=(x+row["high"])/2)
            data.append(row)
        for key in data[0]:
            self.cut[key+".always"]=max(d[key] for d in data)
            self.cut[key+".bound"]=max(float(np.clip(d[key],d["first"]-1.5,d["first"]+1.5)) for d in data)
        return dict(stats=self.stats,cut=self.cut,train=data,a=init_info(self.a),b=init_info(self.b))


def oracle(parent,p):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    assert ids==read(parent,p+".json")["ids"]
    with np.load(parent_file(parent,p+".npz")) as f:
        keys=("x","y","first","high.pos","shape25.pos","shape50.pos")
        fields=[f"{k}.{b}.{u}" for k in (*WEIGHTS,"mean") for b in ("bound","always") for u in ("s","call","alarm")]
        expected={k:f[k] for k in (*keys,*fields)}
    return rows,h,g,refs,expected


def check(p,programs,parent,low,high):
    rows,h,g,refs,before=oracle(parent,p)
    model=TwoMaps(programs,low,high,[device_rgb(load_rgb(r)) for r in refs])
    cfg=model.fit([device_rgb(load_rgb(r)) for r in rows[:16]])
    for method,cut in model.cut.items():
        src="x" if method.startswith("first.") else method+".s"
        assert abs(cut-max(before[src][:16]))<2.e-4
    save(p+".json",dict(**cfg,ids=[r["id"] for r in rows+h],refs=[r["id"] for r in refs]))
    allrows=[]
    for i,r in enumerate(rows+h):
        expired()
        rgb=device_rgb(load_rgb(r))
        x,left,d=model.begin(rgb)
        assert abs(x-before["x"][i])<2.e-4 and left==before["first"][i].tolist()
        dense,_,_=model.read(rgb,d,tuple(WEIGHTS),())
        for keys in PLAN:
            out,work,phase=model.read(rgb,d,keys)
            err=diff=0.
            per=dict(product=p,id=r["id"],role=r["role"],index=i,arm="+".join(keys),
                     work=work,phase=phase,x=x,left0=left[0],left1=left[1])
            for k,(z,ix) in out.items():
                expected=before[k+".always.s"][i]
                err=max(err,abs(z-expected),abs(dense[k][0]-expected))
                diff=max(diff,abs(z-dense[k][0]))
                assert ix==dense[k][1]==before[k+".pos"][i].tolist(),(p,i,k,ix,dense[k],before[k+".pos"][i])
                assert err<2.e-4 and diff<2.e-4,(p,i,k,z,expected,err,diff)
                for item,u in ((k,z),("mean",.5*(x+z))) if k=="high" else ((k,z),):
                    for budget in ("bound","always"):
                        key=item+"."+budget
                        s=float(np.clip(u,x-1.5,x+1.5)) if budget=="bound" else u
                        t=model.cut[key]
                        call=(x-1.5<=t and x+1.5>t) if budget=="bound" else True
                        # Fit maxima can differ by ulps. Every deployed dev and
                        # held visibility action must be identical to replay.
                        if i>=16:
                            assert (s>t)==before[key+".alarm"][i] and call==before[key+".call"][i],(p,i,key,x,s,t)
                per.update({k:z,k+".a":ix[0],k+".b":ix[1],k+".dense":dense[k][0]})
            allrows.append(dict(**per,err=err,diff=diff))
        if i%100==0:
            print(p,i,len(rows+h),flush=True)
    return allrows


@torch.inference_mode()
def main():
    asset,parent,pixels=parents()[:3]
    assert read(pixels)["byte_count"]>0
    info=read(parent)
    low,high=info["low"],info["high"]
    prepare((low,high))
    tower=Small(asset)
    programs={s:Several(tower,s,(12,)) for s in (low,high)}
    rows=[r for p in P for r in check(p,programs,parent,low,high)]
    table("all.csv",rows)
    out=[]
    for keys in PLAN:
        arm="+".join(keys)
        a=[r for r in rows if r["arm"]==arm]
        dev=[r for r in a if r["role"]=="dev"]
        assert len(a)==774 and len(dev)==506
        out.append(dict(arm=arm,n=len(a),dev=len(dev),mean=np.mean([r["work"] for r in dev]),
                        p95=np.percentile([r["work"] for r in dev],95),second=sum(r["phase"]>=2 for r in dev),
                        fallback=sum(r["phase"]==3 for r in dev),err=max(r["err"] for r in a),diff=max(r["diff"] for r in a)))
    table("macro.csv",out)
    save("summary.json",dict(asset=asset,pixels=pixels,parent=parent,low=low,high=high,requests=len(rows),
          margin=MARGIN,plan=PLAN,positions_changed=0,actions_changed=0,peak_mib=torch.cuda.max_memory_allocated()/2**20,
          check="All peak IDs vs dense and DINO23a. Actions and alarms for 506 dev and 172 visibility.",
          work="Repeated and duplicate queries to the full bank counted. Excludes restricted-bank bound cost."))


if __name__=="__main__":
    main()
