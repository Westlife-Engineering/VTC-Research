"""DINO62d1. Split layer fusion into same-reference and same-position restrictions."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from reexpand.blend import Many
from reexpand.dense import head,centers
from reexpand.folds import data
from reexpand.propose import Tap
from reexpand.stage import early_values
from reexpand.timing_split import expected
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from subpatch.online import grid

LINKS=((7,11),(10,11),(11,12))
TAPS=tuple(sorted({v for x in LINKS for v in x}))


def name(k,t):
    return k+"."+".".join(str(i) for i in t)


def banks(net,tap,refs):
    net.early.copy_(early_values(tap,refs))
    groups={k:[] for k in TAPS}
    layout=[]
    for i,rgb in enumerate(refs):
        net.exclude[i]=True
        taps,_,kept,_=upload(net,rgb)
        for k in TAPS:
            groups[k].append(taps[k].clone())
        layout.append(kept.clone())
        net.exclude[i]=False
    return {k:PeakBank(torch.stack(q),784) for k,q in groups.items()},torch.stack(layout).cpu().numpy().astype("<u2")


def fields(a,b,pa,pb):
    # Keys are ordered by 2x2 spatial cell, support image, within-cell position.
    before=(1-(a+b).amax(1)*.5)
    middle=1-(pa+pb).amax(1)*.5
    after=((1-pa.amax(1))+(1-pb.amax(1)))*.5
    return dict(shared=before,image=middle,map=after)


def infer(net,rgb,db,tab):
    maps,h3,kept,rank=upload(net,rgb)
    sim={};within={}
    for b in TAPS:
        q=F.normalize(maps[b].float().view(-1,384),dim=-1)
        sim[b]=q@db[b].keys.T
        within[b]=sim[b].view(3136,784,8,4).amax((1,3))
    out={};limits=[]
    for link in LINKS:
        a,b=link
        z=fields(sim[a],sim[b],within[a],within[b])
        for key,d in z.items():
            score,_,ix=db[b].choose(d,"far32")
            pos=tab[1].index_select(0,ix)
            t=F.normalize(h3.view(-1,384).index_select(0,pos).float(),dim=1).half()
            near=d[tab[1][tab[0][ix]]]
            out[name(key,link)]=(float(score),ix.cpu().numpy(),near.cpu().numpy(),t.cpu().numpy())
            if key=="map":
                u=sim[a].index_select(0,pos).argmax(1)
                v=sim[b].index_select(0,pos).argmax(1)
                gap1=z["image"]-d
                gap2=z["shared"]-z["image"]
                full=torch.stack((gap1.amin(),gap2.amin(),gap1.mean(),gap2.mean())).double()
                extra=torch.stack(((u==v).double(),(u//4%8==v//4%8).double(),
                        (u//32==v//32).double(),gap1[pos].double(),gap2[pos].double()))
                limits.append(torch.cat((full,extra.flatten())).cpu().numpy())
    return out,np.stack(limits),kept.cpu().numpy(),rank.cpu().numpy()


def collect(p,old,cfg,net,tap,probe):
    rows,h,rest,refs=data(cfg["pool"],p,cfg["fold"])
    source=cfg["source"]
    meta=read(source,p+".json")
    items=rows+h+rest
    assert read(old,p+".json")==dict(meta,observed=[r["id"] for r in items])
    if probe:
        items=items[:20]
    db,support=banks(net,tap,[device_rgb(load_rgb(r)) for r in refs])
    tab=grid(784)
    model=head(cfg["fit"],p)
    samples=[];diag=[]
    with np.load(parent_file(source,p+".npz")) as prior:
        for row,r in zip(items,prior["aligned"][:len(items)],strict=True):
            expired()
            d,b,ids,q=infer(net,device_rgb(load_rgb(row)),db,tab)
            np.testing.assert_array_equal(q,r)
            np.testing.assert_array_equal(ids,expected(np.argsort(-r,kind="stable"),392))
            samples.append(d)
            diag.append(b)
    numbers=np.stack(diag)
    assert numbers.shape==(len(items),3,14) and numbers[:,:,:2].min()>=-2.e-7 and np.isfinite(numbers).all()
    out=dict(diag=numbers,support=support)
    with np.load(parent_file(old,p+".npz")) as x:
        np.testing.assert_array_equal(x["support"],support)
        for k in samples[0]:
            s,ix,near,t=map(np.stack,zip(*(v[k] for v in samples),strict=True))
            assert np.isfinite(s).all() and s[:16].std()>1.e-8
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            point=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model)
            for a,v in dict(s=s,ix=ix,near=near,third=t,point=point).items():
                if k.startswith("map."):
                    np.testing.assert_array_equal(x[k+"."+a][:len(items)],v)
                out[k+"."+a]=v
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(meta,observed=[r["id"] for r in items]))
    print(p,len(items),flush=True)
    return dict(product=p,items=len(items),lower=numbers[:,:,:2].min(),replayed=len(items)*3)


@torch.inference_mode()
def main():
    old=parents()[0]
    cfg=read(old)
    probe="probe" in sys.argv
    assert not cfg["probe"]
    prepare(784)
    tower=Small(cfg["asset"])
    tap=Tap(tower,3)
    net=Many(tower)
    rows=[collect(p,old,cfg,net,tap,probe) for p in (P[:1] if probe else P)]
    table("by.csv",rows)
    save("summary.json",dict(old=old,source=cfg["source"],fold=cfg["fold"],fit=cfg["fit"],pool=cfg["pool"],
        asset=cfg["asset"],probe=probe,links=LINKS,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        diag="2 min gaps, 2 mean gaps, two peak-level indicators per same key, same image, same 2x2 cell, image and key gaps."))


if __name__=="__main__":
    main()
