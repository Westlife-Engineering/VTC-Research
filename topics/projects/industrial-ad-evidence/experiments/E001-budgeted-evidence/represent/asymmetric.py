"""DINO63e. Change only the offline support encoder at constant final key count."""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,parent_file
from contrast.score import P
from fastpixels import device_rgb,prepare
from reexpand.folds import data
from reexpand.stage import Route,programs,early_values
from represent.dense import logit
from represent.geometry import positions,route
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from subpatch.online import grid

BASE=("m98","m392","full")
ANGLED=tuple(f"p{j}" for j in range(4))
MODELS=BASE+ANGLED
NAMES=("s","ix","near","third")
ROUTES={k:r for k,r in zip(BASE, (route(98,"mean"),route(392,"mean"),Route(784,11)),strict=True)}
ROUTES.update({k:route(98) for k in ANGLED})


def choices():
    return {q:BASE+("a98",)+((q,) if q in ANGLED else ()) for q in MODELS}


def configure(stages,q,plans):
    stage=stages[ROUTES[q]]
    if q in ANGLED:
        stage.layout.phase.copy_(plans[int(q[1:])])
    return stage


def support(stages,taps,rgb,plans,expected):
    early=early_values(taps[3],rgb)
    banks={};corners=[]
    for q in MODELS:
        stage=configure(stages,q,plans)
        if stage.route.begin:
            stage.early.copy_(early)
        z=[];keep=[]
        for i,x in enumerate(rgb):
            if stage.route.begin:
                stage.exclude[i]=True
            f,_,ix=upload(stage,x)
            z.append(f.clone());keep.append(ix.clone())
            if stage.route.begin:
                stage.exclude[i]=False
        np.testing.assert_array_equal(torch.stack(keep).cpu().numpy(),expected[ROUTES[q].name+".support"])
        ref=torch.stack(z)
        if q in ANGLED:
            corners.append(F.normalize(ref.float(),dim=-1))
        banks[q]=PeakBank(ref,784)
    avg=torch.stack(corners).mean(0)
    assert avg.shape==(8,784,4,384) and avg.norm(dim=-1).min()>.01
    banks["a98"]=PeakBank(avg,784)
    for bank in banks.values():
        assert bank.keys.shape==(8*3136,384)
        torch.testing.assert_close(bank.keys.norm(dim=1),torch.ones_like(bank.keys[:,0]),rtol=0,atol=1.e-6)
    return banks


def one(p,stages,taps,plans,tab,prior,evidence):
    cfg=read(prior)
    rows,h,rest,refs=data(cfg["pool"],p,cfg["fold"])
    items=rows+h+rest
    meta=read(prior,p+".json")
    assert [v["id"] for v in items]==meta["ids"]+meta["rest"]
    assert [v["id"] for v in refs]==meta["refs"]
    parts=[]
    with np.load(parent_file(prior,p+".npz")) as old:
        banks=support(stages,taps,[device_rgb(load_rgb(r)) for r in refs],plans,old)
        control={q:[old[ROUTES[q].name+"."+k] for k in NAMES] for q in BASE+("p0",)}
        rank=torch.tensor(old["aligned"],device=plans.device).argsort(descending=True,stable=True)
    if evidence:
        assert read(evidence,p+".json")==meta
        with np.load(parent_file(evidence,p+".npz")) as saved:
            extra=[saved[k][0,:,0] for k in NAMES]
            for j,q in enumerate(ANGLED):
                control[q]=[x[j] for x in extra]
    arms=choices()
    for i,row in enumerate(items):
        expired()
        x=device_rgb(load_rgb(row))
        observations=[]
        for q,keys in arms.items():
            stage=configure(stages,q,plans)
            z,t,ix=upload(stage,x)
            if stage.route.begin:
                r=stage.route
                live=stage.layout.cells.index_select(0,rank[i,:r.k]).flatten().sort().values
                assert torch.equal(ix,live)
            z=F.normalize(z.float().view(-1,384),dim=-1)
            for key in keys:
                observations.append(logit(banks[key],z,t,tab))
        parts.append(tuple(torch.stack(v).cpu().numpy() for v in zip(*observations,strict=True)))
    out={}
    for key,field in zip(NAMES,zip(*parts,strict=True),strict=True):
        z=np.stack(field,axis=1)
        assert np.isfinite(z).all()
        n=0
        for q,opts in arms.items():
            for b in opts:
                if q==b and q in control:
                    np.testing.assert_array_equal(z[n],control[q][NAMES.index(key)])
                out[f"{q}.{b}.{key}"]=z[n]
                n+=1
        assert n==len(z)
    for q,opts in arms.items():
        for b in opts:
            np.testing.assert_array_equal(out[f"{q}.{b}.s"],out[f"{q}.{b}.near"][:,:,4].astype(float).mean(1))
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",meta)
    print(p,len(items),len(control),len(out),flush=True)
    return len(items)


@torch.inference_mode()
def main():
    prior=parents()[0]
    cfg=read(prior)
    assert not cfg["probe"] and cfg["fold"] in range(8)
    evidence=parents()[1] if not cfg["fold"] else None
    if evidence:
        assert read(evidence)["source"]==prior and read(evidence)["k"]==98
    prepare(784)
    t=Small(cfg["asset"])
    stages,taps=programs(t,dict.fromkeys(ROUTES.values()))
    plans=torch.as_tensor(positions()[0],device=t.device)
    tab=grid(784)
    count=sum(one(p,stages,taps,plans,tab,prior,evidence) for p in P)
    assert count==1110
    save("summary.json",dict(source=prior,evidence=evidence,items=count,arms=choices(),asset=cfg["asset"],fit=cfg["fit"],
           fold=cfg["fold"],pool=cfg["pool"],peak_mib=torch.cuda.max_memory_allocated()/2**20,
           note="All keys normalized after expanding to 3136 locations. A98 normalizes, averages four reconstructions then normalizes."))


if __name__=="__main__":
    main()
