"""D63a. Execute real folded suffixes; only the image-specific B3 prefix is shared."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.static import Capture
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from reexpand.core import Layout,apply
from reexpand.folds import data
from represent.geometry import SIZES,TEMPLATES,MODES,positions,route
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from smalltower.stream import Program
from subpatch.online import grid


class Prefix(Program):
    def encode(self,a):
        t=self.tower
        z=t.network.embeddings(t.normalize(a))
        z=apply(t.network,z,0,3)
        h=t.tap(z,784)
        return z,h,F.normalize(h.float(),dim=-1)


class Suffix:
    def __init__(self,t,k,plans):
        self.k=k
        self.t=t
        self.prefix=Prefix(t,784)
        self.layout=Layout(route(k).design,t.device)
        self.plans=torch.as_tensor(plans,device=t.device)
        assert torch.equal(self.plans[0,0],self.layout.phase)
        self.sel=torch.zeros(784,device=t.device)
        self.program=Capture(self.run,torch.cuda.Stream())

    def run(self):
        z=self.prefix.capture.out[0]
        fine,outer,phase=self.layout.indices(self.sel)
        compact,init=self.layout.fold(z,fine,outer,phase)
        updated=apply(self.t.network,compact,3,11)
        full=self.layout.unfold(updated,init,fine,outer)
        return self.t.tap(full,784),fine

    def start(self,image,early,skip=None):
        _,h,t=upload(self.prefix,image)
        d=torch.bmm(t,early.transpose(1,2)).view(784,4,8,4)
        if skip is not None:
            d[:,:,skip,:]=-torch.inf
        self.sel.copy_((1-d.amax((2,3))).amax(1))
        return h

    def compute(self,i,j):
        self.layout.phase.copy_(self.plans[i,j])
        return self.program()


def logit(bank,q,h,tab):
    d=bank.whole(q)
    score,_,pair=bank.choose(d,"far32")
    loc=tab[1].index_select(0,pair)
    third=F.normalize(h.view(-1,384).index_select(0,loc).float(),dim=1).half()
    near=d[tab[1][tab[0][pair]]]
    return score,pair,near,third


def reference(prog,refs,expected):
    raw=[device_rgb(load_rgb(r)) for r in refs]
    unit=torch.stack([upload(prog.prefix,x)[2].clone() for x in raw])
    early=unit.permute(1,0,2,3).reshape(784,32,384).contiguous()
    kernels={(i,j):[] for i in range(len(TEMPLATES)) for j in range(4)}
    for a,x in enumerate(raw):
        prog.start(x,early,a)
        target=torch.as_tensor(expected[a].astype(np.int64),device=prog.t.device)
        for i,j in kernels:
            z,f=prog.compute(i,j)
            assert torch.equal(f,target)
            kernels[i,j].append(z.clone())
    return early,{k:PeakBank(torch.stack(v),784) for k,v in kernels.items()}


def one(cfg,p,prog,tab):
    k=prog.k
    r=route(k)
    job=cfg["source"]
    rows,h,rest,refs=data(cfg["pool"],p,0)
    items=rows+h+rest
    meta=read(job,p+".json")
    assert meta["refs"]==[v["id"] for v in refs]
    assert meta["ids"]+meta["rest"]==[v["id"] for v in items]
    with np.load(parent_file(job,p+".npz")) as f:
        aligned=f["aligned"]
        support=f[r.name+".support"]
        expected={key:f[r.name+"."+key] for key in ("s","ix","near","third")}
    early,banks=reference(prog,refs,support)
    parts=[]
    for a,row in enumerate(items):
        expired()
        t=prog.start(device_rgb(load_rgb(row)),early)
        np.testing.assert_array_equal(prog.sel.cpu().numpy(),aligned[a])
        target=prog.layout.indices(prog.sel)[0]
        observations=[]
        for i,j in banks:
            z,ix=prog.compute(i,j)
            assert torch.equal(ix,target)
            q=F.normalize(z.float().view(-1,384),dim=1)
            for b in (j,j^3):
                observations.append(logit(banks[i,b],q,t,tab))
        parts.append(tuple(torch.stack(v).cpu().numpy() for v in zip(*observations,strict=True)))
    out={}
    for key,field in zip(expected,zip(*parts,strict=True),strict=True):
        z=np.stack(field,axis=1)
        np.testing.assert_array_equal(z[0],expected[key])
        assert np.isfinite(z).all()
        out[key]=z.reshape(len(TEMPLATES),4,2,*z.shape[1:])
    np.testing.assert_array_equal(out["s"],out["near"][...,4].astype(float).mean(-1))
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",meta)
    print(p,k,len(items),out["s"].shape,flush=True)
    return len(items)


@torch.inference_mode()
def main():
    geometry=parents()[0]
    cfg=read(geometry)
    k=int(sys.argv[1])
    assert k in SIZES and tuple(cfg["templates"])==TEMPLATES
    plans=np.load(parent_file(geometry,"plans.npy"))
    np.testing.assert_array_equal(plans,positions())
    source=read(cfg["source"])
    prepare(784)
    t=Small(source["asset"])
    prog=Suffix(t,k,plans)
    tab=grid(784)
    count=sum(one(cfg,p,prog,tab) for p in P)
    assert count==1110
    save("summary.json",dict(geometry=geometry,source=cfg["source"],prior=cfg["prior"],asset=source["asset"],
        fit=source["fit"],k=k,templates=TEMPLATES,modes=MODES,items=count,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        order="template, global XOR, paired vs support XOR 3, T16/dev/G02/donors. All five templates share only the prefix."))

if __name__=="__main__":
    main()
