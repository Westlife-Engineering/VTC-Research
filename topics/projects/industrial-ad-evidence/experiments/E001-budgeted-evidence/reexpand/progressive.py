"""DINO68a. Collect B10–12 from a shared progressive path without updating from readouts."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import device_rgb,prepare
from reexpand.core import apply
from reexpand.dense import centers,head
from reexpand.exit_depth import collect
from reexpand.folds import data
from reexpand.propose import Tap
from reexpand.stage import Stage,Route,early_values
from reexpand.streamline import switch,restore,contract
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from subpatch.online import grid

CONFIGS=(switch(294,98),switch(392,98),switch(392,196),switch(196,196),
         switch(294,294),switch(392,392),switch(392,98,3))
DEPTHS=(10,11,12)
MODES=((10,),(11,),(12,),(10,11),(11,12))


def key(cfg,taps):
    tag="b"+str(taps[0]) if len(taps)==1 else "map."+".".join(map(str,taps))
    return cfg.name+"."+tag


def work(cfg,taps):
    ks=(cfg.ks+(cfg.ks[-1],))[:max(taps)-3]
    assert len(ks)==max(taps)-3
    return dict(positions=3*3136+sum(784+3*k for k in ks),
        pairs=3*3137**2+sum((785+3*k)**2 for k in ks),depth=max(taps),lookups=len(taps))


class Outputs(Stage):
    def __init__(self,tower,cfg,taps=DEPTHS):
        self.cfg=cfg
        self.taps=taps
        super().__init__(tower,Route(784,12,3,12,cfg.ks[0],"mean"))

    def compress(self,x,h):
        q=F.normalize(h.float(),dim=-1)
        scores=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        scores.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        rank=(1-scores.amax((2,3))).amax(1).argsort(stable=True,descending=True)
        idx=self.layout.cells.index_select(0,rank).flatten()
        ordered=torch.cat((x[:,:1],x[:,1:].index_select(1,idx)),1)
        before=784
        history=[]
        z=ordered
        start=3
        # All configured contractions precede the first read.
        for k,n in self.cfg.runs:
            z,old=contract(z,before,k)
            history.append(old)
            if k!=self.cfg.ks[-1]:
                z=apply(self.tower.network,z,start,start+n)
                start+=n
            before=k
        assert start<min(self.taps)
        out=[]
        for d in self.taps:
            z=apply(self.tower.network,z,start,d)
            restored=restore(z,history,before)
            full=x.new_empty((1,3136,384))
            full.index_copy_(1,idx,restored[:,1:])
            out.append(self.tower.tap(torch.cat((restored[:,:1],full),1),784))
            start=d
        return out,rank

    def encode(self,pixels):
        t=self.tower
        x=apply(t.network,t.network.embeddings(t.normalize(pixels)),0,3)
        third=t.tap(x,784)
        v,rank=self.compress(x,third)
        z=v[0] if len(v)==1 else torch.stack(v)
        return z,third,rank


def build(stages,early,refs):
    banks={};support=None
    for c,stage in stages.items():
        features=[];order=[]
        stage.early.copy_(early)
        for i,rgb in enumerate(refs):
            stage.exclude[i]=True
            z,_,rank=upload(stage,rgb)
            stage.exclude[i]=False
            features.append(z.clone())
            order.append(rank.clone())
        arr=torch.stack(order).cpu().numpy().astype("<u2")
        if support is None:
            support=arr
        np.testing.assert_array_equal(arr,support)
        banks[c]={b:PeakBank(torch.stack([w[j] for w in features]),784) for j,b in enumerate(DEPTHS)}
    return banks,support


def view(z,third,banks,tab):
    dist={}
    for j,d in enumerate(DEPTHS):
        q=F.normalize(z[j].float().view(-1,384),dim=1)
        dist[d]=banks[d].whole(q)
    output={}
    for t in MODES:
        raw=dist[t[0]] if len(t)==1 else .5*(dist[t[0]]+dist[t[1]])
        value,_,pair=banks[t[-1]].choose(raw,"far32")
        pos=tab[1].index_select(0,pair)
        h=F.normalize(third.view(-1,384).index_select(0,pos).float(),dim=1).half()
        near=raw[tab[1][tab[0][pair]]]
        output[t]=float(value),pair.cpu().numpy(),near.cpu().numpy(),h.cpu().numpy()
    return output


def product(p,job,prior,cfg,tap,stages,probe):
    rows,h,rest,refs=data(cfg["pool"],p,cfg["fold"])
    meta=read(job,p+".json")
    assert meta==dict(ids=[r["id"] for r in rows+h],refs=[r["id"] for r in refs],rest=[r["id"] for r in rest])
    items=rows+h+rest
    full=dict(meta,observed=[r["id"] for r in items])
    assert all(read(k,p+".json")==full for k in prior)
    if probe:
        items=items[:20]
    ref=[device_rgb(load_rgb(r)) for r in refs]
    banks,support=build(stages,early_values(tap,ref),ref)
    tab=grid(784)
    model=head(cfg["fit"],p)
    raw={c:[] for c in stages}
    out=dict(support=support)
    with np.load(parent_file(job,p+".npz")) as f:
        ranks=np.argsort(-f["aligned"][:len(items)],axis=1,kind="stable")
    for r,rank in zip(items,ranks,strict=True):
        expired()
        img=device_rgb(load_rgb(r))
        for c,stage in stages.items():
            z,h3,selected=upload(stage,img)
            np.testing.assert_array_equal(selected.cpu().numpy(),rank)
            raw[c].append(view(z,h3,banks[c],tab))
    for j,src in enumerate(prior):
        with np.load(parent_file(src,p+".npz")) as old:
            for c in stages:
                if int(c==CONFIGS[-1])!=j:
                    continue
                np.testing.assert_array_equal(old[c.name+".support"],support)
                for t in MODES:
                    entries=collect([v[t] for v in raw[c]],56,model)
                    for k,val in entries.items():
                        if t==(11,):
                            np.testing.assert_array_equal(val,old[c.name+"."+k][:len(items)])
                        out[key(c,t)+"."+k]=val
    assert len(out)==1+len(stages)*len(MODES)*5
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(meta,observed=[r["id"] for r in items]))
    print(p,len(items),len(stages),flush=True)
    return dict(product=p,items=len(items),paths=len(stages),replayed=len(items)*len(stages))


@torch.inference_mode()
def main():
    job,base,timing=parents()[:3]
    cfg=read(job)
    assert read(base)["source"]==read(timing)["source"]==job
    assert not cfg["probe"] and cfg["fold"] in range(8)
    probe="probe" in sys.argv
    prepare(784)
    tower=Small(cfg["asset"])
    tap=Tap(tower,3)
    stages={c:Outputs(tower,c) for c in CONFIGS}
    checks=[product(p,job,(base,timing),cfg,tap,stages,probe) for p in (P[:1] if probe else P)]
    table("checks.csv",checks)
    save("summary.json",dict(source=job,controls=[base,timing],asset=cfg["asset"],pool=cfg["pool"],fit=cfg["fit"],
        fold=cfg["fold"],probe=probe,arms={key(c,t):work(c,t) for c in stages for t in MODES},
        peak_mib=torch.cuda.max_memory_allocated()/2**20,
        design="B3 rank layout. B12 keeps B11 width. 3 taps do not feed back. Last width suffix .Nx# in arm name counts through B11."))


if __name__=="__main__":
    main()
