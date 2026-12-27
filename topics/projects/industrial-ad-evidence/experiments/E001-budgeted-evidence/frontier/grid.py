"""DINO27a. Fill gaps in the fixed-resolution controls, 28 image pixels at a time."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,sha
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from fastpixels.coeff import INTERIOR
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.peaks import PeakBank,raster
from smalltower.service import upload
from subpatch.online import center,grid,local

TAPS=(11,12)
RULE=("g2","far32")
TILE={s:max(t for t in (1,2,3,4) if (s//28)%t==0) for s in INTERIOR}


def encode(model,prog,im):
    f=upload(prog,device_rgb(im))
    img=prog.input.cpu().numpy()
    truth=np.asarray(model.resize(im,prog.side))
    assert np.array_equal(img,truth)
    return f,sha(img.tobytes())


def setup(model,prog,refs,side):
    a=[];keys=[]
    for r in refs:
        f,key=encode(model,prog,load_rgb(r))
        a.append([t.clone() for t in f])
        keys.append(key)
    banks={t:PeakBank(torch.stack(v),side,TILE[side]) for t,v in zip(TAPS,zip(*a,strict=True),strict=True)}
    return banks,keys


def scan(model,prog,p,side):
    rows,h,g,refs=groups(p)
    banks,keys=setup(model,prog,refs,side)
    jobs=rows+h
    n=side//14
    lookup=grid(side)
    fields=[]
    obs=[]
    samples=[]
    for i,r in enumerate(jobs):
        expired()
        feat,digest=encode(model,prog,load_rgb(r))
        if i in (0,16,len(rows)-1):
            eager=model.features(load_rgb(r),side,TAPS)
            for k,a in zip(TAPS,feat,strict=True):
                assert torch.equal(a,eager[k])
        results=[]
        allval=[]
        for k,x in zip(TAPS,feat,strict=True):
            bank=banks[k]
            q=F.normalize(x.float().view(-1,384),dim=-1)
            scores=bank.whole(q)
            field=raster(scores,n)
            results.append(field)
            for rule in RULE:
                z,_,ix=bank.choose(scores,rule)
                s,pair,w,rd=bank.complete(x,rule)
                same=bool(torch.equal(ix,pair))
                ids=lookup[0].index_select(0,pair)
                near,loc=local(bank,q,pair,lookup)
                assert torch.equal(loc,ids.flatten())
                gt=field[ids]
                err=abs(float(z)-float(s))
                assert err<3.e-6
                obs.append(dict(product=p,id=r["id"],role=r["role"],side=side,depth=k,rule=rule,
                    resized=digest,score=float(s),oracle=float(z),err=err,work=w,rounds=rd,
                    a=int(pair[0]),b=int(pair[1]),same=int(same),distance_err=float((near-gt).abs().max())))
                allval.append(near)
        fields.append(torch.stack(results).cpu().numpy())
        samples.append(torch.stack(allval).cpu().numpy())
    values=np.stack(fields)
    assert np.isfinite(values).all() and values.shape==(len(jobs),2,n*n)
    sites=np.stack(samples)
    ids=[r["id"] for r in jobs]
    neighbors=lookup[0].cpu().numpy()
    for j,(k,rule) in enumerate((k,r) for k in TAPS for r in RULE):
        subset=[r for r in obs if (r["depth"],r["rule"])==(k,rule)]
        z=np.array([r["oracle"] for r in subset])
        mu=z[:16].mean();sd=z[:16].std()
        assert sd>1.e-10
        for i,r in enumerate(subset):
            indices=[r["a"],r["b"]]
            y=values[i,TAPS.index(k)][neighbors[indices]]
            r["same_center"]=int(center(indices,n,(sites[i,j].astype(float)-mu)/sd)==
                                  center(indices,n,(y.astype(float)-mu)/sd))
    np.savez_compressed(OUT/(p+".npz"),field=values,near=sites)
    save(p+".json",dict(ids=ids,refs=[r["id"] for r in refs],resized_refs=keys))
    return obs


@torch.inference_mode()
def main():
    asset,anchor=parents()[:2]
    assert read(anchor)["asset"]==asset
    side=int(sys.argv[1])
    assert side in INTERIOR
    prepare(side)
    model=Small(asset)
    prog=Several(model,side,TAPS)
    obs=[]
    for p in P:
        obs+=scan(model,prog,p,side)
        print(p,len(obs),flush=True)
    table("all.csv",obs)
    counts=dict(n=len(obs),positions=sum(r["same"]==0 for r in obs),
        centers=sum(r["same_center"]==0 for r in obs),max_error=max(r["err"] for r in obs),
        near_error=max(r["distance_err"] for r in obs))
    save("summary.json",dict(asset=asset,anchor=anchor,side=side,tile=TILE[side],taps=TAPS,rules=RULE,
        **counts,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        note="Every resized image verified against Pillow. Saved dense maps in unmerged raster order."))


if __name__=="__main__":
    main()
