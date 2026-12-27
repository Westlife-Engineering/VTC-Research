"""DINO26b1. Frozen taps at natural top positions and synthetic centers."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,sha,parent_file
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.check_peaks import Several,stores
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from subpatch.generate import SEED,SHAPE,generate
from susceptibility.design import population

TAPS=(3,9,12)
SIDE=280
N=20


def points(cy,cx,n=N):
    return int(cy*n/1024)*n+int(cx*n/1024)


class Collect:
    def __init__(self,asset,ref):
        prepare(SIDE)
        self.program=Several(Small(asset),SIDE,TAPS)
        self.banks=stores(self.program,[device_rgb(load_rgb(r)) for r in ref])
        self.raster=raster(self.banks[12].index,N)

    def __call__(self,im,extra=None):
        bank=self.banks[12]
        levels=upload(self.program,device_rgb(im))
        features=[F.normalize(f.float().view(-1,384),dim=-1) for f in levels]
        d=bank.whole(features[-1])
        s,_,j=bank.choose(d,"g2")
        if extra is not None:
            j=torch.cat([j,j.new_tensor([extra])])
        z=self.raster.index_select(0,j)
        current=[]
        residual=[]
        nearest=[]
        for k,a in zip(TAPS,features,strict=True):
            q=a.index_select(0,z)
            b=self.banks[k].keys
            best=(q@b.T).argmax(1)
            r=b.index_select(0,best)
            current.append(q)
            residual.append(q-r)
            nearest.append(best)
        # Return the five subpatch summaries downstream. The RGB crop is
        # the actual 280 input from the same Pillow-exact resizing stage.
        pixels=self.program.input.view(N,14,N,14,3).permute(0,2,1,3,4).reshape(N*N,14,14,3)
        out=dict(field=raster(d,N),sites=j,values=torch.stack(current,1).half(),
                 residual=torch.stack(residual,1).half(),nearest=torch.stack(nearest,1),
                 rgb=pixels.index_select(0,j))
        return float(s),{k:a.cpu().numpy() for k,a in out.items()}


def output(name,rows):
    data={k:np.stack([d[k] for d in rows]) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez_compressed(OUT/(name+".npz"),**data)
    return {k:dict(shape=list(v.shape),digest=sha(v.tobytes())) for k,v in data.items()}


@torch.inference_mode()
def main():
    asset,job,check=parents()[:3]
    p=sys.argv[1]
    refs,stats,bases=population(p)
    rows,h,g,ref=groups(p)
    assert refs==ref and rows[:16]==stats
    assert not set(r["id"] for r in bases).intersection(r["id"] for r in rows+h)
    ids=[r["id"] for r in rows+h]
    assert ids==read(job,p+".json")["ids"]
    assert read(check)["low"]==SIDE and read(check)["parent"]==job
    calc=Collect(asset,ref)
    raw=[]
    scores=[]
    for i,r in enumerate(rows+h):
        expired()
        s,data=calc(load_rgb(r))
        scores.append(s)
        raw.append(data)
    scores=np.array(scores)
    standardized=(scores-scores[:16].mean())/scores[:16].std()
    with np.load(parent_file(job,p+".npz")) as prior:
        err=abs(standardized-prior["x"]).max()
        assert err<2.e-4 and np.array_equal(prior["first"],np.stack([r["sites"] for r in raw]))
    comparison=output("real",raw)
    readings=[]
    for r in bases:
        expired()
        s,data=calc(load_rgb(r))
        readings.append(data)
    baseline=output("clean",readings)
    labels=[]
    observations=[]
    coords=[]
    for i,r in enumerate(bases):
        im=load_rgb(r)
        for site in range(20):
            expired()
            for variant,meta,idx in generate(im,i,site):
                t=points(meta["dy"],meta["dx"])
                s,data=calc(variant,t)
                assert data["sites"][-1]==t
                observations.append(data)
                labels.append(dict(id=r["id"],index=len(labels),target=t,raw=s,**meta))
                coords.append(idx)
        print(p,i,len(labels),flush=True)
    assert len(labels)==960 and len({d["signature"] for d in labels})<=320
    train=output("edited",observations)
    np.savez_compressed(OUT/"truth.npz",raster=np.concatenate(coords),
                       index=np.r_[0,np.cumsum([len(v) for v in coords])])
    table("metadata.csv",labels)
    save("summary.json",dict(asset=asset,source=job,verified=check,product=p,ids=ids,
        bases=[r["id"] for r in bases],refs=[r["id"] for r in refs],scores=scores.tolist(),
        inputs=[r["rgb_sha256"] for r in bases],side=SIDE,taps=TAPS,seed=SEED,shapes=SHAPE,
        mu=float(scores[:16].mean()),sd=float(scores[:16].std()),real=comparison,clean=baseline,edited=train,
        positions=0,error=err,samples=len(labels),inactive=sum(int(r["changed"]==0) for r in labels),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,
        note="Only edited examples have a target site as third candidate. Real and clean always use two original peaks."))


if __name__=="__main__":
    main()
