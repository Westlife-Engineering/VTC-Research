"""DINO72a. Cross key mass and content at a fixed update width."""
from dataclasses import dataclass
from math import log
import sys
import numpy as np
import torch
from torch.nn import functional as F
from common import OUT,parent_file,save
from contrast.score import P
from fastpixels import prepare
from reexpand.context_width import asymmetric
from reexpand.cross_times import L,H,Time,keys
from reexpand.propose import Tap
from reexpand.stage import Route,Stage
from reexpand.streamline import contract,restore,extract
from scorecard import parents,read,table
from smalltower.encoder import Small

SITES=("next","tail","spread")
MODES=SITES+("fine","wide","physical")


@dataclass(frozen=True)
class Mode:
    q:int
    method:str
    phase:int

    def __post_init__(self):
        assert self.q in (L,H)
        assert (self.method in MODES and self.phase in (0,1)) or (self.method=="zero" and self.phase==-1)

    @property
    def name(self):
        return f"q{self.q}.{self.method}.{('early','late','all')[self.phase]}"

    @property
    def control(self):
        if self.method not in ("zero","wide","physical"):
            return None
        token={"zero":"L","wide":"H","physical":"R"}[self.method]
        kv="LL" if token=="L" else token+"L" if self.phase==0 else "L"+token
        return Time("LL" if self.q==L else "HH",kv)


def configs():
    return tuple(Mode(q,method,i) for q in (L,H) for method in MODES for i in (0,1))+tuple(
        Mode(q,"zero",-1) for q in (L,H))


def ranks(site):
    # Same number of compressed cells reweighted. All selections use only fixed B3 ranks.
    if site=="next":
        return np.arange(L,H)
    if site=="tail":
        return np.arange(784-H+L,784)
    assert site=="spread"
    return L+np.floor((np.arange(H-L)+.5)*(784-L)/(H-L)).astype(int)


def weights(mode):
    """Return physical keys and per-key prior. Each phase consists of four blocks."""
    spec=[]
    for i in range(2):
        which=mode.method if mode.phase==i else "zero"
        kind="H" if which in ("fine","wide") else "R" if which=="physical" else "L"
        n=785+3*(H if kind in ("H","R") else L)
        shift=np.zeros(n)
        if which in SITES:
            idx=ranks(which)
            assert L<=min(idx)<max(idx)<784 and len(set(idx))==H-L
            shift[1+4*L+idx-L]=log(4)
        if which=="fine":
            shift[1+4*L:1+4*H]=-log(4)
        assert np.isclose(np.exp(shift).sum(),785+3*(L if which in ("zero","fine") else H))
        spec.append((kind,shift))
    return spec


class Weighted(Stage):
    def __init__(self,t,c):
        self.cfg=c
        self.modes=[]
        for kind,a in weights(c):
            # Physical copy uses the no-mask D67 kernel for exact replay.
            b=None
            if c.method!="physical":
                pad=np.zeros((len(a)+7)//8*8)
                pad[:len(a)]=a
                b=torch.tensor(pad,dtype=t.precision,device=t.device)[None,None,None,:len(a)]
            self.modes.append((kind,b))
        super().__init__(t,Route(784,11,3,11,c.q,"mean"))

    def compress(self,x,h):
        q=self.cfg.q
        a=F.normalize(h.float(),dim=-1)
        z=torch.bmm(a,self.early.transpose(1,2)).view(784,4,8,4)
        z.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        rank=(1-z.amax((2,3))).amax(1).argsort(stable=True,descending=True)
        idx=self.layout.cells.index_select(0,rank).flatten()
        ordered=torch.cat((x[:,:1],x[:,1:].index_select(1,idx)),1)
        z,saved=contract(ordered,784,q)
        for j in range(3,11):
            method,bias=self.modes[int(j>=7)]
            source=keys(z,saved,q,method)
            z=asymmetric(self.tower.network.encoder.layer[j],z,source,bias)
        expanded=restore(z,[saved],q)
        result=x.new_empty((1,3136,384))
        result.index_copy_(1,idx,expanded[:,1:])
        return torch.cat((expanded[:,:1],result),1),rank


def checks(p,old,back,n):
    out=[]
    with np.load(OUT/(p+".npz")) as f,np.load(parent_file(old,p+".npz")) as a,np.load(parent_file(back,p+".npz")) as b:
        for c in configs():
            r=c.control
            if r is None:
                continue
            ref=a if r.old is not None else b
            stem=r.old or r.name
            data=dict(product=p,arm=c.name,ref=r.name,n=n)
            for field in ("support","s","ix","point","near","third"):
                obs=f[c.name+"."+field]
                expected=ref[stem+"."+field]
                if field!="support":
                    expected=expected[:n]
                if field=="support" or c.method=="physical":
                    np.testing.assert_array_equal(obs,expected)
                data[field+"_diff"]=int(np.any((obs!=expected).reshape(len(obs),-1),axis=1).sum())
                if field=="s":
                    data["score_max"]=abs(obs-expected).max()
            out.append(data)
    return out


@torch.inference_mode()
def main():
    job,old,back=parents()[:3]
    cfg=read(job)
    assert not any(read(t)["probe"] for t in (job,old,back))
    assert read(old)["source"]==read(back)["source"]==job and read(back)["old"]==old
    probe="probe" in sys.argv
    prepare(784)
    t=Small(cfg["asset"])
    tap=Tap(t,3)
    stages={c:Weighted(t,c) for c in configs()}
    verified=[]
    for p in P[:1] if probe else P:
        row=extract(p,job,cfg,stages,tap,probe)
        verified.extend(checks(p,old,back,row["items"]))
    table("checks.csv",verified)
    save("summary.json",dict(source=job,old=old,back=back,asset=cfg["asset"],pool=cfg["pool"],fit=cfg["fit"],
          fold=cfg["fold"],probe=probe,arms=[c.name for c in stages],peak_mib=torch.cuda.max_memory_allocated()/2**20,
          design="196 groups among 686 collapsed groups. K/V mass via additive log priors. Physical quad no mask. "
                 "Wide has mass 4. Fine has mass 1. Zero masks elsewhere for kernel control."))


if __name__=="__main__":
    main()
