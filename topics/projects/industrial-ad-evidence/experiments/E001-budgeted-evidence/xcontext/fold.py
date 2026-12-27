"""X05a. Remove the missing keys and values and fold a fixed attention prior.

For each head, y=(1-a)*live + a*background. A fixed head scale changes
the corresponding columns of W. The fixed background goes into its bias.
All comparisons use a separately built dense normal retrieval bank.
"""
from dataclasses import replace
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,sha
from contrast.score import P
from contrast.standalone import VisualOnly
from accelerated.front import Layout
from earlywin.cached import Cached,project
from earlywin.width import Wide
from evidence.verify import groups
from kernels.packed import batch
from roles.data import load_rgb
from scorecard import parents,read,table
from xcontext.attention import LABELS,TAPS,LAYERS
from xcontext.decompose import load

OPTIONS=("cache","mask","attenuate","bias","own","direct","flat","other","transfer","own8","own16",
         "transfer8","transfer16","transfer_mass","transfer_value")


def fold(weight,bias,mass,offset):
    assert weight.shape[1]==len(mass)==len(offset)
    dtype=weight.dtype
    w=weight.float()
    bias=torch.zeros(len(w),device=w.device,dtype=w.dtype) if bias is None else bias.float()
    return (w*(1-mass.float())).to(dtype),(bias+w@offset.float()).to(dtype)


def vectors(prior,layer):
    a,c=(torch.tensor(x,dtype=torch.float32,device="cuda") for x in prior[str(layer)])
    assert a.shape==(16,1,1) and c.shape==(16,1,80)
    return a.expand_as(c).flatten(),(c*a).flatten()


class Folded(Wide):
    def init(self,params,p):
        self.coeff={};self.fused={}
        self.max_error=0.
        other=P[(P.index(p)+1)%len(P)]
        for l in LAYERS:
            pr=self.layout.e.vi.blocks[l].attn.proj
            a,b=vectors(params[p],l)
            foreign=[vectors(params[q],l) for q in P if q!=p]
            m,n=(torch.stack(x).mean(0) for x in zip(*foreign,strict=True))
            none=torch.zeros_like(a)
            # transfer_mass keeps this product's conditional mean; transfer_value
            # keeps this product's mass and uses the other products' conditional mean.
            combos=dict(own=(a,b),mask=(none,none),attenuate=(a,none),bias=(none,b),
                        flat=(a.mean().expand_as(a),a.mean()*b/a),other=vectors(params[other],l),
                        transfer=(m,n),transfer_mass=(m,m*b/a),transfer_value=(a,a*n/m))
            assert a.min()>0 and m.min()>0
            for name,(u,v) in combos.items():
                self.coeff[name,l]=(u,v)
                self.fused[name,l]=fold(pr.weight,pr.bias,u,v)
        return other

    def kv_step(self,block,layer,x,rot,ix):
        name=self.arm
        if name.endswith(("8","16")):
            suffix="16" if name.endswith("16") else "8"
            name=name[:-len(suffix)] if int(suffix)==layer+1 else "cache"
        if name=="cache":
            return super().kv_step(block,layer,x,rot,ix)
        q,k,v=project(block,x,rot)
        y=batch(q[None],k[None],v[None]).reshape(len(x),-1)
        pr=block.attn.proj
        if name=="direct":
            a,b=self.coeff["own",layer]
            add=pr((y.float()*(1-a)+b).to(y.dtype))
        else:
            add=F.linear(y,*self.fused[name,layer])
            if self.check:
                a,b=self.coeff[name,layer]
                left=F.linear(y.float()*(1-a)+b,pr.weight.float(),None if pr.bias is None else pr.bias.float())
                right=F.linear(y.float(),*fold(pr.weight.float(),pr.bias,a,b))
                delta=float(torch.max(torch.abs(left-right)))
                self.max_error=max(self.max_error,delta)
                assert torch.allclose(left,right,atol=5.e-5,rtol=5.e-5),delta
        z=x+add
        return z+block.mlp(block.norm2(z))

    def trial(self,im):
        state=self.advance(self.start(im,"mean384"),7)
        maps=[]
        for self.arm in OPTIONS:
            current=replace(state)
            maps.append(torch.stack([self.read_map(self.advance(current,j)) for j in TAPS]))
        return torch.stack(maps).cpu().numpy()


@torch.inference_mode()
def main():
    m02,origin=parents()[:2]
    p=sys.argv[1]
    src=read(origin)["index"]
    info={q:read(r,"design.json") for q,r in src.items()}
    params={q:b["moments"] for q,b in info.items()}
    name,rows,h,g,old,_,_=load(src[p])
    assert p==name
    ref=groups(p)[3]
    layout=Layout(VisualOnly(read(m02)["source"],"7B"),392)
    tower=Folded(layout,list(map(load_rgb,ref)),TAPS)
    other=tower.init(params,p)
    save("design.json",dict(product=p,origin=origin,sources=src,other=other,arms=OPTIONS,taps=TAPS,
           refs=[r["id"] for r in ref],ids=[r["id"] for r in rows+h],mass_from="previous 16 trainfit per source",
           transfer="Arithmetic mean of head mass and mass times content, excluding target product.",
           suffix="Replace only named global block; opposite block uses normal cached KV."))
    reports=[];out=[]
    for i,r in enumerate(rows+h):
        expired()
        tower.check=i in (0,16)
        a=tower.trial(load_rgb(r))
        assert np.isfinite(a).all() and np.array_equal(a[0],old[i,0])
        assert np.all((a==-10000.)==(a[0,0]==-10000.))
        out.append(a)
        reports.append(dict(id=r["id"],sha=sha(a.tobytes()),
            vs_prior=float(abs(a[OPTIONS.index("own")]-old[i,LABELS.index("head_fit_both")]).max()),
            vs_direct=float(abs(a[OPTIONS.index("own")]-a[OPTIONS.index("direct")]).max())))
        if i%40==0:
            print(p,i,len(rows+h),reports[-1]["vs_direct"],tower.max_error)
    np.save(OUT/"maps.npy",np.stack(out))
    table("checks.csv",reports)
    save("summary.json",dict(product=p,origin=origin,n=len(out),float_error=tower.max_error,
        direct=max(v["vs_direct"] for v in reports),prior=max(v["vs_prior"] for v in reports),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,
        scope="Offline score and attribution. Multiple arms remain resident; no timing claim."))


if __name__=="__main__":
    main()
