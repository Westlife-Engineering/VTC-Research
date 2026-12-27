"""DINO62a. Blend normalized layer features before nearest neighbor, or distances afterwards."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from reexpand.core import apply
from reexpand.dense import head,centers
from reexpand.folds import data
from reexpand.propose import Tap
from reexpand.stage import Route,Stage,early_values
from reexpand.timing_split import expected
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from subpatch.online import grid

LAYERS=(7,9,10,11,12)
BLENDS=((7,11),(9,11),(10,11),(11,12),(9,10,11))
DELTAS=((-7,11),(-9,11),(-10,11),(-11,12))
REFERENCE={i:Route(784,i,3,i,392,"mean").name for i in (11,12)}
SINGLE={(i,):f"b{i}" for i in LAYERS}
UNIT={t:"add."+".".join(map(str,t)) for t in BLENDS}
DIFF={t:f"diff.{b}.{abs(a)}" for t in DELTAS for a,b in [t]}
EARLY={**SINGLE,**UNIT,**DIFF}
AFTER={t:"map."+".".join(map(str,t)) for t in BLENDS}
ALL={**{v:k for k,v in EARLY.items()},**{v:k for k,v in AFTER.items()}}


def blend(taps,pattern):
    def single(i):
        z=F.normalize(taps[abs(i)].float(),dim=-1)
        return z if i>0 else -z
    if len(pattern)==1:
        return taps[pattern[0]]
    # The bank and query implementations both normalize their inputs before use.
    return sum(single(i) for i in pattern)


class Many(Stage):
    def __init__(self,t):
        super().__init__(t,Route(784,12,3,12,392,"mean"))

    def encode(self,pixels):
        t=self.tower
        u=apply(t.network,t.network.embeddings(t.normalize(pixels)),0,3)
        h=t.tap(u,784)
        q=F.normalize(h.float(),dim=-1)
        vals=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        vals.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        raw=(1-vals.amax((2,3))).amax(1)
        fine,outer,phase=self.layout.indices(raw)
        z,archived=self.layout.fold(u,fine,outer,phase)
        begin=3
        records={}
        for b in LAYERS:
            z=apply(t.network,z,begin,b)
            records[b]=t.tap(self.layout.unfold(z,archived,fine,outer),784)
            begin=b
        return records,h,fine,raw


def build(net,tap,refs):
    net.early.copy_(early_values(tap,refs))
    cache=[];ids=[]
    for i,rgb in enumerate(refs):
        net.exclude[i]=True
        layers,_,kept,_=upload(net,rgb)
        cache.append({k:v.clone() for k,v in layers.items()})
        ids.append(kept.clone())
        net.exclude[i]=False
    banks={arm:PeakBank(torch.stack([blend(d,keys) for d in cache]),784) for keys,arm in EARLY.items()}
    return banks,torch.stack(ids).cpu().numpy().astype(np.uint16)


def lookup(net,img,banks,tab):
    taps,third,selection,priority=upload(net,img)
    results={}
    fields={}
    def record(k,d):
        s,_,ix=banks["b11"].choose(d,"far32")
        v=tab[1].index_select(0,ix)
        y=F.normalize(third.view(-1,384).index_select(0,v).float(),dim=1).half()
        near=d[tab[1][tab[0][ix]]]
        results[k]=float(s),ix.cpu().numpy(),near.cpu().numpy(),y.cpu().numpy()
    for keys,k in EARLY.items():
        q=F.normalize(blend(taps,keys).float().view(-1,384),dim=-1)
        d=banks[k].whole(q)
        if len(keys)==1:
            fields[keys[0]]=d
        record(k,d)
    for keys,k in AFTER.items():
        record(k,sum(fields[b] for b in keys)/len(keys))
    return results,selection.cpu().numpy(),priority.cpu().numpy()


def extract(p,job,cfg,net,tap,probe):
    rows,h,rest,refs=data(cfg["pool"],p,cfg["fold"])
    meta=read(job,p+".json")
    assert meta==dict(ids=[r["id"] for r in rows+h],refs=[r["id"] for r in refs],rest=[r["id"] for r in rest])
    items=rows+h+rest
    if probe:
        items=items[:24]
    model=head(cfg["fit"],p)
    banks,support=build(net,tap,[device_rgb(load_rgb(r)) for r in refs])
    samples=[]
    tab=grid(784)
    out={"support":support}
    with np.load(parent_file(job,p+".npz")) as f:
        for k in REFERENCE.values():
            np.testing.assert_array_equal(support,f[k+".support"])
        for r,rank in zip(items,f["aligned"][:len(items)],strict=True):
            expired()
            d,ids,prior=lookup(net,device_rgb(load_rgb(r)),banks,tab)
            np.testing.assert_array_equal(prior,rank)
            np.testing.assert_array_equal(ids,expected(np.argsort(-rank,kind="stable"),392))
            samples.append(d)
        for arm in ALL:
            s,ix,near,t=map(np.stack,zip(*(x[arm] for x in samples),strict=True))
            assert np.isfinite(s).all() and s[:16].std()>1.e-8
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            loc=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model)
            for k,v in dict(s=s,ix=ix,near=near,third=t,point=loc).items():
                out[arm+"."+k]=v
                if arm in ("b11","b12"):
                    np.testing.assert_array_equal(v,f[REFERENCE[int(arm[1:])]+"."+k][:len(items)])
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(meta,observed=[r["id"] for r in items]))
    print(p,len(items),len(ALL),flush=True)
    return dict(product=p,items=len(items),arms=len(ALL),control_items=len(items)*2)


@torch.inference_mode()
def main():
    job=parents()[0]
    cfg=read(job)
    assert not cfg["probe"] and cfg["fold"] in range(8)
    probe="probe" in sys.argv
    prepare(784)
    tower=Small(cfg["asset"])
    tap=Tap(tower,3)
    net=Many(tower)
    by=[extract(p,job,cfg,net,tap,probe) for p in (P[:1] if probe else P)]
    table("by.csv",by)
    save("summary.json",dict(source=job,probe=probe,asset=cfg["asset"],fit=cfg["fit"],pool=cfg["pool"],
        fold=cfg["fold"],arms=ALL,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        design="392 mean, shared B3 rank. All taps virtually restored. Candidate maps averaged in original raw scale."))


if __name__=="__main__":
    main()
