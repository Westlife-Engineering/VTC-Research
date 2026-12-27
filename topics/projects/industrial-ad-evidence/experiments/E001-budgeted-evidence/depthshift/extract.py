"""D41a. Only B11 is new. Extract paired B3 without another pass into the tower."""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from peakspace.peaks import select
from phasegrid.score import split
from reservoir.distances import extension,per_ref
from reservoir.fusion import neighborhood
from reservoir.geometry import predict
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.check_peaks import Several
from smalltower.encoder import Small,TAPS
from smalltower.peaks import PeakBank,raster
from smalltower.score import load,SUPPORT
from smalltower.service import upload
from timing import observe

BLOCKS=tuple(f"{s}x{j}" for s in (8,32,64) for j in range(64//s))
N=56
SIDE=784


def extract(p,job,prev,program,pool):
    rows,h,_,old=groups(p)
    refs=old+extension(pool,p)
    query=rows+h
    ids=[r["id"] for r in query]
    ri=[r["id"] for r in refs]
    src=read(job,p+".json")
    assert src["ids"]==ids and src["refs"]==ri
    assert all(len({r[k] for r in refs+query})==len(query)+64 for k in ("id","group","file_sha256"))
    first=read(prev)["source"]
    origin=read(read(first)["curve"])["index"][p][str(SIDE)]
    assert read(origin,"design.json")["ids"]==ids and read(origin,"design.json")["refs"]==ri[:8]
    field=load(origin,"half",SIDE)[:,TAPS.index(11),SUPPORT.index("global")]
    key=split(field,SIDE)
    cached=[]
    def readback(row):
        expired()
        early,x=upload(program,device_rgb(load_rgb(row)))
        return early,x
    for r in refs:
        cached.append(readback(r)[1].clone())
    banks=[PeakBank(torch.stack(cached[i:i+8]),SIDE) for i in range(0,64,8)]
    rx=raster(banks[0].index,N)
    def distance(x):
        q=F.normalize(x.float().view(-1,384),dim=-1)
        return torch.cat([per_ref(q,b,rx) for b in banks],dim=1).T.contiguous().cpu().numpy()
    out=np.empty((len(ids)+64,64,N*N),np.float32)
    features=[];where=[]
    for i,x in enumerate(cached):
        expired()
        out[i]=distance(x)
    error=float(abs(out[np.arange(64),np.arange(64)]).max())
    assert error<3.e-6
    for i,r in enumerate(query):
        early,x=readback(r)
        d=distance(x)
        out[i+64]=d
        np.testing.assert_array_equal(d[:8].min(0),key[i])
        heat=np.vstack([d.reshape(-1,s,N*N).min(1) for s in (8,32,64)])
        ix=select(heat,N,"far32").positions
        where.append(ix)
        q=F.normalize(early.float().view(-1,384),dim=-1)
        features.append(q[rx[torch.tensor(ix,device=q.device)]].half().cpu().numpy())
    assert np.isfinite(out).all()
    features=np.stack(features)
    where=np.stack(where)
    views=dict(ids=ids,refs=ri,sites=where,features=features)
    with np.load(parent_file(read(read(prev)["job"])["fit"],p+".models.npz")) as f:
        w,bias=f["VH.weight"],f["VH.bias"]
    for j,k in enumerate(BLOCKS):
        m,a=map(int,k.split("x"))
        heat=out[64:,a*m:(a+1)*m].min(1)
        orig=select(heat,N,"far32")
        np.testing.assert_array_equal(orig.positions,where[:,j])
        z=(heat.astype(float)-orig.score[:16].mean())/orig.score[:16].std()
        hood=neighborhood(z.reshape(len(z),N,N),orig.positions)
        loc,_=predict(features[:,j],hood,orig.positions,N,w,bias)
        views[k+".loc"]=loc
        views[k+".score"]=orig.score
        if j==0:
            with np.load(parent_file(prev,p+".784.npz")) as f:
                np.testing.assert_array_equal(loc[16:len(rows)],f["784.far32.11"])
            with np.load(parent_file(first,p+".npz")) as f:
                np.testing.assert_array_equal(orig.score[:len(rows)],f["784.far32.11.raw"])
                np.testing.assert_array_equal(orig.positions[:len(rows)],f["784.far32.11.ix"])
    np.save(OUT/(p+".npy"),out,allow_pickle=False)
    np.savez_compressed(OUT/(p+".npz"),**views)
    save(p+".json",dict(ids=ids,refs=ri,shape=list(out.shape),side=SIDE,layer=11,order=BLOCKS))
    return dict(product=p,n=len(query),fit=16,dev=len(rows)-16,g02=len(h),checked=key.size,
                size=out.nbytes,err=error)


@torch.inference_mode()
def main():
    asset,job,pool,prev=parents()[:4]
    assert read(job)["pool"]==pool and read(job)["asset"]==asset==read(prev)["asset"]
    assert read(job)["side"]==SIDE and not read(job)["mismatches"]
    with observe():
        prepare(SIDE)
        encoder=Several(Small(asset),SIDE,(3,11))
        rows=[]
        for p in P:
            r=extract(p,job,prev,encoder,pool)
            print(r,flush=True)
            rows.append(r)
    assert sum(r["n"] for r in rows)==774 and sum(r["dev"] for r in rows)==506
    table("by.csv",rows)
    save("summary.json",dict(asset=asset,source=job,pool=pool,prior=prev,side=SIDE,layer=11,blocks=BLOCKS,
         checked=sum(r["checked"] for r in rows),mismatches=0,peak_mib=torch.cuda.max_memory_allocated()/2**20))

if __name__=="__main__":
    main()
