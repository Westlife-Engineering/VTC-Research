"""D71c. One query encoding. Precompute shifted reference views, assemble balanced banks."""
import sys
import numpy as np
import torch
from torch.nn import functional as F
from common import OUT,expired,save,parent_file
from fastpixels import resize,prepare,device_rgb
from reexpand.dense import centers,head
from reexpand.stage import Route,programs
from roles.data import load_rgb
from scorecard import parents,read,table
from shiftphase.design import SHIFTS,sources
from shiftphase.extract import encode,shift,bank
from smalltower.encoder import Small
from subpatch.online import grid

QUERIES=(0,1,2,5,6)
REFS=(0,1,2,3,4)
METHODS=("all","ab","ba","min","avg")
MENU=(("base",0),)+tuple((name,j) for j in REFS[1:] for name in METHODS)


def maps(x,banks,check):
    q=F.normalize(x.float().reshape(-1,384),dim=-1)
    outputs=[]
    for j in REFS:
        bank=banks[j]
        # Original matrix shape and column order. Cell-major, reference-major, then four patches.
        sim=q@bank.keys.T
        halves=1-sim.view(len(q),784,2,16).amax(3).amax(1)
        del sim
        full=halves.amin(1)
        if check:
            assert torch.equal(full,bank.whole(q))
        outputs.append(full)
        if not j:
            raw=full
            base=halves
            continue
        for a,b in ((0,1),(1,0)):
            joint=torch.minimum(base[:,a],halves[:,b])
            if check:
                # Explicitly materialize each complementary bank in the original image order.
                keys=[banks[i].keys.view(784,2,16,384) for i in ((0,j) if a==0 else (j,0))]
                d=torch.stack([keys[0][:,0],keys[1][:,1]],1).reshape(-1,384)
                assert torch.equal(joint,1-(q@d.T).amax(1))
            outputs.append(joint)
        outputs.extend([torch.minimum(full,raw),.5*(full+raw)])
    assert len(outputs)==len(MENU)
    return torch.stack(outputs)


def choose(d,third,bank,tab):
    v=d[:,tab[1]]
    first=v.argmax(1)
    dy=bank.y[None]-first[:,None]//56
    dx=bank.x[None]-first[:,None]%56
    second=v.masked_fill((dy.square()+dx.square())*1024**2<=(32*56)**2,-2.).argmax(1)
    ix=torch.stack([first,second],1)
    a=torch.arange(len(d),device=d.device)
    near=v[a[:,None,None],tab[0][ix]]
    # Keep the exact D43 per-pair norm shape. Batching alters roundoff at FP16 cuts.
    h=torch.stack([F.normalize(third.view(-1,384).index_select(0,tab[1].index_select(0,pair)).float(),
                              dim=1).half() for pair in ix.unbind(0)])
    return ix.cpu().numpy(),near.cpu().numpy(),h.cpu().numpy()


def process(p,rows,refs,stage,tap,prior,cross,model):
    assert read(prior,p+".json")==dict(ids=[v["id"] for v in rows],refs=[v["id"] for v in refs])
    data=torch.stack([resize(device_rgb(load_rgb(r)),784) for r in refs+rows])
    banks={}
    template=None
    for k in REFS:
        b,early,_=bank(stage,tap,shift(data[:8],*SHIFTS[k]))
        banks[k]=b
        if not k:
            template=early
    if tap:
        stage.early.copy_(template)
    tab=grid(784)
    out={};ledger=[]
    with np.load(parent_file(prior,p+".npz")) as prev,np.load(parent_file(cross,p+".npz")) as diagonal:
        for j in QUERIES:
            fields=shift(data[8:],*SHIFTS[j])
            items=[]
            for i,img in enumerate(fields):
                expired()
                z,t,_=encode(stage,img)
                d=maps(z,banks,i==0)
                items.append(choose(d,t,banks[0],tab))
            ix,near,h=map(np.stack,zip(*items,strict=True))
            score=near[:,:,:,4].astype(float).mean(2)
            for u,(name,k) in enumerate(MENU):
                s=score[:,u]
                local=near[:,u]
                if not j:
                    z=(local.astype(float)-s[:16].mean())/s[:16].std()
                    pt=centers(z,ix[:,u],h[:,u],56,model)
                else:
                    tr=out["0.s"][:16,u]
                    pt=centers((local.astype(float)-tr.mean())/tr.std(),ix[:,u],h[:,u],56,model)
                check=None
                if name=="base":
                    check=(prev,f"{j}.Q." if j else "0.base.")
                elif name=="all" and not j:
                    if not tap:
                        check=prev,f"{k}.R."
                    elif k in (1,2):
                        check=diagonal,f"0.{k}."
                if check:
                    f,prefix=check
                    for key,v in (("s",s),("near",local),("third",h[:,u]),("ix",ix[:,u])):
                        np.testing.assert_array_equal(v,f[prefix+key])
                    if not j:
                        np.testing.assert_array_equal(pt,f[prefix+"point"])
                out[f"{j}.{u}.point"]=pt
                ledger.append(dict(product=p,query=j,arm=name,ref=k,items=len(s),verified=len(s) if check else 0))
            out.update({f"{j}.s":score,f"{j}.ix":ix,f"{j}.near":near,f"{j}.third":h})
            print(p,j,len(items),flush=True)
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(ids=[r["id"] for r in rows],refs=[r["id"] for r in refs]))
    return ledger


@torch.inference_mode()
def main():
    first,_,_,prior,cross=parents()[:5]
    mode=sys.argv[1]
    assert mode in ("mean","784")
    cfg=read(prior)
    assert cfg["source"]==first and cfg["modes"]==[mode] and read(cross)["first"]==first
    prepare(784)
    route=Route(784,11,3,11,392,"mean") if mode=="mean" else Route(784,11)
    stages,taps=programs(Small(cfg["asset"]),[route])
    out=[]
    for p,(rows,refs) in sources(first).items():
        out.extend(process(p,rows,refs,stages[route],taps.get(3),prior,cross,head(cfg["fit"],p)))
    table("by.csv",out)
    save("summary.json",dict(mode=mode,source=prior,first=first,asset=cfg["asset"],fit=cfg["fit"],queries=QUERIES,
          refs=REFS,menu=MENU,peak_mib=torch.cuda.max_memory_allocated()/2**20,verified=sum(r["verified"] for r in out),
          setup="Original T16 queries. Freeze per-bank ruler at query shift zero. Only final keys differ."))
if __name__=="__main__":
    main()
