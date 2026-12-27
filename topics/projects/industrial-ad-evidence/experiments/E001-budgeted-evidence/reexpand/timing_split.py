"""DINO52a. Allocate a fixed position count between the earlier and later halves of B4..B11."""
from dataclasses import dataclass,asdict
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from reexpand.core import Layout,apply
from reexpand.dense import centers,head
from reexpand.folds import data,observe
from reexpand.propose import Tap
from reexpand.stage import Route,Stage,early_values
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.service import upload
from subpatch.online import grid


@dataclass(frozen=True)
class Shift:
    rep:str
    first:int
    last:int
    mode:str="nested"

    @property
    def arm(self):
        return f"{self.rep}.{self.first}.{self.last}.{self.mode}"

    @property
    def positions(self):
        return 3*3136+4*(2*784+3*(self.first+self.last))

    @property
    def pairs(self):
        return 3*3137**2+4*((785+3*self.first)**2+(785+3*self.last)**2)

    @property
    def base(self):
        return Route(784,11,3,11,self.first,self.rep)


def schedule(rep):
    assert rep in ("phase","mean")
    choices=[]
    for n in (196,392):
        choices += [Shift(rep,n,n,m) for m in ("single","nested","disjoint")]
        for delta in (n//2,n):
            choices += [Shift(rep,n+d,n-d) for d in (-delta,delta)]
    return choices


class Switching(Stage):
    def __init__(self,t,cfg):
        self.shift=cfg
        self.last=Layout(Route(784,11,3,11,cfg.last,cfg.rep).design,t.device)
        super().__init__(t,cfg.base)

    def compress(self,x,h):
        cfg=self.shift
        if cfg.mode=="single":
            return super().compress(x,h)
        q=F.normalize(h.float(),dim=-1)
        z=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        z.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        rank=(1-z.amax((2,3))).amax(1).argsort(stable=True,descending=True)
        # Keep the rank fixed across the B7 boundary. Only the disjoint control uses ranks k+1..2k.
        other=rank.roll(-cfg.first) if cfg.mode=="disjoint" else rank
        a,i=self.subsequence(x,3,7,self.layout,rank,cfg.first)
        b,j=self.subsequence(a,7,11,self.last,other,cfg.last)
        return b,torch.cat((i,j))

    def subsequence(self,x,a,b,layout,rank,k):
        fine=layout.cells.index_select(0,rank[:k]).flatten().sort().values
        if k==784:
            return apply(self.tower.network,x,a,b),fine
        rest=rank[k:].sort().values
        outer=layout.cells.index_select(0,rest)
        phase=layout.phase.index_select(0,rest)
        u,state=layout.fold(x,fine,outer,phase)
        v=apply(self.tower.network,u,a,b)
        return layout.unfold(v,state,fine,outer),fine


def expected(rank,k,offset=0):
    cells=np.arange(3136).reshape(28,2,28,2).transpose(0,2,1,3).reshape(784,4)
    return np.sort(cells[rank[offset:offset+k]].ravel())


def extract(p,source,info,stages,tap,probe):
    rows,h,rest,refs=data(info["pool"],p,info["fold"])
    meta=read(source,p+".json")
    assert meta["ids"]==[r["id"] for r in rows+h] and meta["rest"]==[r["id"] for r in rest]
    assert meta["refs"]==[r["id"] for r in refs]
    items=rows+h+rest
    if probe:
        items=items[:20]
    w=head(info["fit"],p)
    ref=[device_rgb(load_rgb(r)) for r in refs]
    shared=early_values(tap,ref)
    banks={cfg:net.build(ref,shared) for cfg,net in stages.items()}
    tab=grid(784)
    values={cfg:[] for cfg in stages}
    checked=0
    a=next(iter(stages.values()))
    with np.load(parent_file(source,p+".npz")) as f:
        aligned=f["aligned"][:len(items)]
        for row,priority in zip(items,aligned,strict=True):
            expired()
            image=device_rgb(load_rgb(row))
            rank=np.argsort(-priority,kind="stable")
            top={k:expected(rank,k) for k in {c.first for c in stages}}
            for cfg,net in stages.items():
                z,h3,kept=upload(net,image)
                one=top[cfg.first]
                two=expected(rank,cfg.last,cfg.first) if cfg.mode=="disjoint" else top[cfg.last]
                expect=one if cfg.mode=="single" else np.r_[one,two]
                np.testing.assert_array_equal(kept.cpu().numpy(),expect)
                if net is a:
                    q=F.normalize(h3.float(),dim=-1)
                    now=(1-torch.bmm(q,shared.transpose(1,2)).amax(2)).amax(1)
                    np.testing.assert_array_equal(now.cpu().numpy(),priority)
                values[cfg].append(observe(z,h3,banks[cfg][0],tab))
        out={"aligned":aligned}
        for cfg,d in values.items():
            s,ix,near,t=map(np.stack,zip(*d,strict=True))
            assert np.isfinite(s).all() and np.std(s[:16])>1.e-8
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            point=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,w)
            fields=dict(s=s,ix=ix,near=near,third=t,point=point,support=banks[cfg][1].cpu().numpy().astype(np.uint16))
            for k,v in fields.items():
                if cfg.mode=="single":
                    np.testing.assert_array_equal(v,f[cfg.base.name+"."+k][:len(v)])
                    checked+=len(v)
                out[cfg.arm+"."+k]=v
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(meta,observed=[r["id"] for r in items]))
    print(p,len(items),checked,flush=True)
    return dict(product=p,items=len(items),arms=len(stages),checked=checked)


@torch.inference_mode()
def main():
    source=parents()[0]
    info=read(source)
    assert not info["probe"]
    rep=sys.argv[1]
    probe="probe" in sys.argv
    prepare(784)
    net=Small(info["asset"])
    tap=Tap(net,3)
    stages={c:Switching(net,c) for c in schedule(rep)}
    by=[extract(p,source,info,stages,tap,probe) for p in (P[:1] if probe else P)]
    table("by.csv",by)
    save("summary.json",dict(source=source,rep=rep,fold=info["fold"],pool=info["pool"],fit=info["fit"],
        probe=probe,asset=info["asset"],arms={c.arm:asdict(c) for c in stages},peak_mib=torch.cuda.max_memory_allocated()/2**20,
        design="B3 aligned rank frozen. B4-7 first k, B8-11 second k. Paired by total positions and by attention for reversal."))


if __name__=="__main__":
    main()
