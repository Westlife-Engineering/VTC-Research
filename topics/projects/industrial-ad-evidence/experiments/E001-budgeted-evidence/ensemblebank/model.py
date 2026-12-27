"""DINO40c. Two separate banks with common calls; no half-precision values in final distances."""
import numpy as np
import torch
from reservoir.live import Model,feature
from smalltower.bounds import MARGIN
from subpatch.online import local
from fastpixels import device_rgb
from reviewpath.live import style
from mapfusion.subpixel import SUB

S=784
N=S//14
SPACE=N*SUB

class Two(Model):
    def __init__(self,prog,images,w,bias):
        super().__init__({S:prog},images,w,bias,(S,),(64,))
        self.b=self.bank[S,64]
        self.lut=self.lookups[S]
        self.prog=prog

    def bound(self,q,t):
        ix,inv,keys=self.b.tile[t]
        x=q.view(-1,4,384)
        if t!=1:x=x.index_select(0,ix)
        sim=torch.bmm(x.view(-1,4*t*t,384),keys)
        d=1.-sim.view(len(q),t*t,2,128).amax(3).amax(1)
        if t!=1:d=d.view(-1,4,2).index_select(0,inv).view(-1,2)
        return d

    def whole(self,q):
        sim=q@self.b.keys.T
        return 1.-sim.view(len(q),-1,2,128).amax(3).amax(1)

    @staticmethod
    def fields(d):
        return {"map32":(d[:,0].double()+d[:,1].double())*.5,
                "min":torch.minimum(d[:,0],d[:,1])}

    def fit(self,images):
        self.values={"min":[],"map32":[]}
        for image in images:
            q=feature(self.prog,image)
            for k,d in self.fields(self.whole(q)).items():
                self.values[k].append(float(self.b.choose(d,"far32")[0]))
        self.norm={k:(np.mean(v),np.std(v)) for k,v in self.values.items()}
        self.cut={k:max(v) for k,v in self.values.items()}
        self.norm[S,64]=self.norm['min']
        self.cut[S,64]=self.cut['min']
        return self.values

    def solve(self,q,bound,keys):
        # A common candidate prefix. Check both unresolved maxima separately.
        upper=bound["map32"]
        work=0
        for r,k in enumerate((64,256,len(q)),1):
            work+=k
            if k==len(q):
                fields=self.fields(self.whole(q))
                return {key:self.b.choose(fields[key],"far32") for key in keys},work,r
            u,j=upper.topk(k+1)
            j=j[:k]
            fields=self.fields(self.whole(q.index_select(0,j)))
            peaks={}
            ok=[]
            for key in keys:
                x=torch.full_like(bound[key],-1.)
                x.index_copy_(0,j,fields[key])
                peaks[key]=self.b.choose(x,"far32")
                # min <= map32 everywhere. For min also test the tighter bound.
                mx=u[-1] if key=="map32" else bound[key].index_fill(0,j,-1.).amax()
                ok.append(peaks[key][1]>mx+MARGIN)
            if bool(torch.stack(ok).all()):return peaks,work,r

    def neighborhood(self,q,ix,key):
        if key=="min":return local(self.b,q,ix,self.lut)[0]
        ids=self.lut[0].index_select(0,ix).flatten()
        merged=self.lut[1].index_select(0,ids)
        return self.fields(self.whole(q.index_select(0,merged)))[key].view(2,9)

    def locate(self,key,ix,near):
        mu,sd=self.norm[key]
        return self.centers(S,ix,(near.cpu().numpy().astype(float)-mu)/sd)

    def serve(self,image,arm,engine):
        if arm in ("min.min","min.tile"):
            # Identical D29f3 hybrid, including its fallback branch.
            item=super().fixed(image,(S,64,"hybrid" if arm=="min.min" else "tile"))
            result=dict(score=item["score"],ix=item["ix"],cut=item["cut"],flag=item["flag"],
                        center=item["center"],location_ix=item["ix"],work=item["work"],rounds=item["rounds"],
                        approx=item["approx"],full=item["full"],recovered=item["recovered"])
        else:
            q=feature(self.prog,device_rgb(image))
            first,last=arm.split(".")
            assert first=="map32"
            keys=("map32","min") if last=="min" else ("map32",)
            peaks,work,r=self.solve(q,self.fields(self.bound(q,4)),keys)
            raw=peaks[first][0]
            ix=peaks[last][2]
            v=torch.cat([raw[None],peaks[first][2].double(),ix.double()]).cpu().tolist()
            flag=v[0]>self.cut[first]
            center=None
            if flag:
                near=self.neighborhood(q,ix,last)
                center=self.locate(last,ix,near)
                work+=18
            result=dict(score=v[0],ix=list(map(int,v[1:3])),cut=self.cut[first],flag=flag,
                        center=center,location_ix=list(map(int,v[3:])),work=work,rounds=r,approx=0,
                        full=r==3,recovered=r>1)
        if not result["flag"]:return result,None,None
        shape=style(result["center"],SPACE,"inverse")
        return result,shape,engine(result["center"],SPACE,shape,2048)
