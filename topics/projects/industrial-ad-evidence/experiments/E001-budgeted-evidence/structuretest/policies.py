"""DINO46a. Keep the D37ef tower, representative, unfolding and readout fixed."""
from dataclasses import asdict
import sys
import torch
import torch.nn.functional as F
import numpy as np
from common import OUT, parent_file, save
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare
from reexpand.core import apply
from reexpand.dense import collect
from reexpand.inside import decision
from reexpand.propose import Tap
from reexpand.rank import cell
from reexpand.stage import Stage, Route
from scorecard import parents, read, table
from smalltower.encoder import Small
from spatialzoom.regions import distributed, donor

DYNAMIC=("sobel","pair","within","context")
STATIC=("spread","constant","freq","donor")


def edge(u):
    # Grouped order back to raster. Replicate the outer image boundary.
    v=u.view(28,28,2,2,384).transpose(1,2).reshape(56,56,384)
    a=F.pad(v.permute(2,0,1)[None],(1,1,1,1),"replicate")[0]
    x=a[:,:,2:]-a[:,:,:-2]
    y=a[:,2:]-a[:,:-2]
    dx=x[:,:-2]+2*x[:,1:-1]+x[:,2:]
    dy=y[:,:,:-2]+2*y[:,:,1:-1]+y[:,:,2:]
    return (dx.square()+dy.square()).sum(0).view(28,2,28,2).amax((1,3)).flatten()


def local(h,signal):
    u=F.normalize(h.float(),dim=-1)
    if signal=="sobel":
        return edge(u)
    if signal=="pair":
        s=torch.bmm(u,u.transpose(1,2))
        return 1-(s[:,0,1]+s[:,0,2]+s[:,0,3]+s[:,1,2]+s[:,1,3]+s[:,2,3])/6
    return decision(signal,u,F.normalize(u.mean(1),dim=1),None,None)


def selections(ix,k):
    c=cell(ix.astype(int))
    hist=np.zeros((len(ix),784),np.uint8)
    np.add.at(hist,(np.arange(len(ix))[:,None],c),1)
    assert np.all((hist==0)|(hist==4)) and np.all((hist==4).sum(1)==k)
    return hist==4


def controls(a,p,k):
    rows,h,_,refs=groups(p)
    assert read(a,p+".json")==dict(ids=[r["id"] for r in rows+h],refs=[r["id"] for r in refs])
    name=Route(784,12,3,12,k).name
    with np.load(parent_file(a,p+".npz")) as f:
        ref=selections(f[name+".refs"],k)
        query=selections(f[name+".kept"],k)
    # Fixed layout tie break. Votes tallied over eight leave-one-out support proposals.
    spread=783-np.argsort(distributed())
    return dict(spread=spread,constant=spread*0,freq=784*ref.sum(0)+spread,
                donor=np.vstack([ref,query[donor(rows+h)]]))


class Alternative(Stage):
    def __init__(self,net,r):
        self.priority=torch.zeros(784,device=net.device)
        super().__init__(net,r)
        if r.signal=="donor":
            self.graph=self.capture
            self.capture=self.swap

    def swap(self):
        self.priority.copy_(self.schedule[self.index])
        self.index+=1
        return self.graph()

    def load(self,ctl):
        s=self.route.signal
        if s in ctl:
            q=torch.tensor(ctl[s],device=self.priority.device,dtype=self.priority.dtype)
            if s=="donor":
                self.schedule=q
                self.index=0
            else:
                self.priority.copy_(q)

    def compress(self,x,h):
        r=self.route
        score=self.priority if r.signal in STATIC else local(h,r.signal)
        fine,outer,phase=self.layout.indices(score)
        z,frozen=self.layout.fold(x,fine,outer,phase)
        z=apply(self.tower.network,z,r.begin,r.end,self.bias)
        return self.layout.unfold(z,frozen,fine,outer),fine


def verify(p,k,prior,ctl,stages):
    with np.load(parent_file(prior,p+".npz")) as a, np.load(OUT/(p+".npz")) as z:
        name=Route(784,12,3,12,k).name
        for key in ("refs","kept","field","score","ix","near","third","point"):
            np.testing.assert_array_equal(a[name+"."+key],z[name+"."+key])
        for r,stage in stages.items():
            s=r.signal
            masks=selections(np.vstack([z[r.name+".refs"],z[r.name+".kept"]]),k)
            if s=="donor":
                assert stage.index==len(masks)
                np.testing.assert_array_equal(masks,ctl[s])
            elif s in STATIC:
                order=np.argsort(-ctl[s],kind="stable")[:k]
                assert masks[:,order].all()
        return z[name+".field"].size


@torch.inference_mode()
def main():
    asset,fit,prior=parents()[:3]
    k=int(sys.argv[1])
    assert k in (98,392) and read(prior)["batch"]=="v3_12_12"
    prepare([784])
    tower=Small(asset)
    taps={3:Tap(tower,3)}
    baseline=Route(784,12,3,12,k)
    stages={baseline:Stage(tower,baseline)}
    for s in DYNAMIC+STATIC:
        r=Route(784,12,3,12,k,signal=s)
        stages[r]=Alternative(tower,r)
    stats=[]
    verified=0
    for p in P:
        ctl=controls(prior,p,k)
        for r,stage in stages.items():
            if r!=baseline:
                stage.load(ctl)
        stats.extend(collect(p,stages,taps,fit,prior,False))
        verified+=verify(p,k,prior,ctl,stages)
    table("by.csv",stats)
    save("summary.json",dict(asset=asset,fit=fit,prior=prior,k=k,probe=False,
        routes={r.name:asdict(r) for r in stages},verified=verified,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,
        control="aligned exact vs original each field, score, peak, kept, refs, third, near, VH",
        donor="negative control only, aligned refs and cyclic same-role query assignment",
        freq="same fixed mask for refs and queries, 8 LOO aligned support votes, spread tie",
        allocation="Stage retains unused early buffers even for non-aligned controls, no timing claim"))


if __name__=="__main__":
    main()
