"""DINO53a. Two native layer outputs and eight independent banks per input."""
from dataclasses import asdict
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from frontier.grid import TILE
from peakspace.peaks import select
from reexpand.dense import centers,head
from reexpand.folds import data
from reexpand.stage import Route
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.peaks import PeakBank,raster
from smalltower.service import TILES,upload
from subpatch.online import grid,local,neighborhoods

SIZES=(588,616,644,672,700)
TILE_ALL={**TILES,**TILE}
DEPTHS=(11,12)
TARGET=Route(784,11,3,11,392,"mean")


def encode(model,prog,rows):
    cache=[]
    for j,row in enumerate(rows):
        expired()
        im=load_rgb(row)
        taps=tuple(x.clone() for x in upload(prog,device_rgb(im)))
        if j in (0,16,len(rows)-1):
            eager=model.features(im,prog.side,prog.taps)
            for d,x in zip(prog.taps,taps,strict=True):
                assert torch.equal(eager[d],x)
        cache.append(taps)
    return cache


def group(cache,side,depth,ref,query,tab,fold):
    n=side//14
    k=depth-10
    bank=PeakBank(torch.stack([cache[i][k] for i in ref]),side,TILE_ALL[side])
    maps=[];samples=[]
    for j in query:
        z=cache[j][k]
        q=F.normalize(z.float().view(-1,384),dim=1)
        full=bank.whole(q)
        maps.append(raster(full,n))
        if fold==0:
            value,pair,_,_=bank.complete(z,"far32")
            near=local(bank,q,pair,tab)[0]
            samples.append((value,pair,near))
    field=torch.stack(maps).cpu().numpy()
    peak=select(field,n,"far32")
    ix=peak.positions
    near=field[np.arange(len(query))[:,None,None],neighborhoods(n)[ix]]
    pos=tab[1][torch.as_tensor(ix,device="cuda")]
    third=torch.stack([cache[j][0].view(-1,384).index_select(0,loc)
                       for j,loc in zip(query,pos,strict=True)])
    h=torch.stack([F.normalize(v.float(),dim=1).half() for v in third]).cpu().numpy()
    assert np.isfinite(field).all()
    check={}
    if fold==0:
        score,ids,neighbors=[torch.stack(v).cpu().numpy() for v in zip(*samples,strict=True)]
        check=dict(sparse_diff=int((score!=peak.score).sum()),peak_diff=int((ids!=ix).any(1).sum()),
                   near_diff=int((near!=neighbors).any((1,2)).sum()),
                   score_error=float(abs(score-peak.score).max()),near_error=float(abs(near-neighbors).max()))
    return field,peak.score,ix,near,h,check


def product(net,prog,p,pool,fit,prior):
    side=prog.side
    tab=grid(side)
    rows,h,rest,refs=data(pool,p,0)
    seq=rows+h
    group_ids=refs+rest
    entries=seq+group_ids
    cache=encode(net,prog,entries)
    ids=[r["id"] for r in seq]
    refids=[r["id"] for r in group_ids]
    cfg=read(prior,p+".json")
    assert cfg["ids"]==ids and cfg["refs"]==refids[:8]
    model=head(fit,p)
    n=len(seq)
    summary=[];saved={}
    for fold in range(8):
        expired()
        k=8*fold
        support=list(range(n+k,n+k+8))
        query=list(range(n+k))+list(range(n+k+8,n+64))
        for j,d in enumerate(DEPTHS):
            r=Route(side,d)
            name=r.name
            field,s,ix,near,third,check=group(cache,side,d,support,query,tab,fold)
            assert s.shape==(n+56,) and s[:16].std()>1.e-8
            pts=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,third,side//14,model)
            if fold==0:
                with np.load(parent_file(prior,p+".npz")) as f:
                    original=f["field"][:,j] if side in TILE else f[name+".field"]
                    np.testing.assert_array_equal(field[:n],original)
                    if side not in TILE:
                        np.testing.assert_array_equal(pts[:n],f[name+".point"])
                        np.testing.assert_array_equal(third[:n],f[name+".third"])
                for attr,val in dict(score=s[:n],ix=ix[:n],point=pts[:n],third=third[:n],near=near[:n],
                                     refs=np.empty((8,0),dtype=np.uint16)).items():
                    saved[name+"."+attr]=val
                summary.append(dict(product=p,arm=name,ref_old=n,cases=len(s),**check))
            prefix=f"f{fold}.{name}."
            saved[prefix+"s"]=s
            saved[prefix+"point"]=pts[:n]
            saved[prefix+"ix"]=ix[:n]
    np.savez(OUT/(p+".npz"),**saved)
    save(p+".json",dict(ids=ids,refs=refids[:8],members=refids))
    print(p,side,summary,flush=True)
    return summary


@torch.inference_mode()
def main():
    pool,fit,asset,prior=parents()[:4]
    side=int(sys.argv[1])
    assert side in SIZES and read(prior)["asset"]==asset
    prepare(side)
    net=Small(asset)
    prog=Several(net,side,(3,11,12))
    results=[v for p in P for v in product(net,prog,p,pool,fit,prior)]
    table("checks.csv",results)
    exact=all(v["sparse_diff"]==v["peak_diff"]==v["near_diff"]==0 for v in results)
    choices=[Route(side,d) for d in DEPTHS]
    save("summary.json",dict(side=side,prior=prior,pool=pool,fit=fit,asset=asset,probe=False,exact=exact,
        tile=TILE_ALL[side],routes={r.name:asdict(r) for r in choices},
        order="D43 T16, dev, G02, then 56 remaining normals per fold. Original eight first.",
        peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
