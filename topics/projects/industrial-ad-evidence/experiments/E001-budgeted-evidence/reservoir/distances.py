"""DINO29b. Prepare an observation cube for reference policies with audited 8-way GEMMs."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,sha,read_jsonl,parent_file
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.check_peaks import Several,stores
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from reliability.retrieve import SIDES

PIN="68442eb64411f7d400bba10ee4ef1346d56ebeffb21e449b4b488d7ccd5a4610"


def extension(run,p):
    path=parent_file(run,"pool.jsonl")
    cfg=read(run)
    assert Path(os.environ["IED_MANIFEST"]).resolve()==path.resolve()
    assert cfg["sha256"]==sha(path.read_bytes())==PIN and cfg["screen"]["strong"]==0
    rows=[r for r in read_jsonl(path) if r["product"]==p]
    assert [r["p0_rank"] for r in rows]==list(range(25,81))
    assert all(r["role"]=="reservoir" and r["official_pool"]==r["e003"]=="train" and
               r["camera"]=="C1" and not r["label"] for r in rows)
    return rows


def per_ref(q,bank,rx):
    n=len(q)
    c=q@bank.keys.T
    v=c.view(n,n//4,8,4).amax(-1).amax(1)
    return (1-v).index_select(0,rx)


def extract(program,side,job,pool,p):
    rows,h,g,old=groups(p)
    refs=old+extension(pool,p)
    query=rows+h
    n=side//14
    meta=read(job,p+".json")
    assert [r["id"] for r in query]==meta["ids"]
    assert [r["id"] for r in old]==meta["refs"]
    assert all(len({r[k] for r in refs+query})==len(query)+64 for k in ("group","file_sha256","id"))
    banks=[]
    for i in range(0,64,8):
        expired()
        banks.append(stores(program,[device_rgb(load_rgb(r)) for r in refs[i:i+8]])[12])
    rx=raster(banks[0].index,n)
    def observe(q):
        d=torch.cat([per_ref(q,b,rx) for b in banks],dim=1)
        # Pool appearance from the same low-cost patch features, independent of the bank.
        x=q.index_select(0,rx).view(n,n,384)
        global_mean=F.normalize(x.mean((0,1)),dim=0)
        if n%4==0:
            pooled=x.view(4,n//4,4,n//4,384).mean((1,3))
        else:
            pooled=F.adaptive_avg_pool2d(x.permute(2,0,1),(4,4)).permute(1,2,0)
        pooled=F.normalize(pooled,dim=2)
        return d.cpu().numpy(),global_mean.cpu().numpy(),pooled.cpu().numpy()
    data=[]
    for bank in banks:
        k=bank.keys.view(n*n//4,8,4,384).transpose(0,1).reshape(8,n*n,384)
        for f in k:
            expired()
            data.append(observe(f))
    for r in query:
        expired()
        q,=upload(program,device_rgb(load_rgb(r)))
        data.append(observe(F.normalize(q.float().view(-1,384),dim=-1)))
    d,appearance,grid=map(np.stack,zip(*data,strict=True))
    assert d.shape==(len(query)+64,n*n,64)
    assert all(np.isfinite(a).all() for a in (d,appearance,grid))
    err=abs(d[np.arange(64),:,np.arange(64)]).max()
    assert err<3.e-6
    with np.load(parent_file(job,p+".npz")) as a:
        assert np.array_equal(d[64:,:,:8],a["dist"])
        repeated=np.stack([d[k][:,ix] for k,ix in enumerate(meta["pointers"])])
        assert np.array_equal(repeated,a["leave"])
    # Contiguous keys keep arbitrary reference selection and nested minima inexpensive.
    np.save(OUT/(p+".npy"),d.transpose(0,2,1).copy(),allow_pickle=False)
    np.savez(OUT/(p+".embed.npz"),appearance=appearance,grid=grid)
    save(p+".json",dict(ids=meta["ids"],refs=[r["id"] for r in refs],shape=[len(data),64,n*n],
                        product=p,side=side,origin=job,pool=pool))
    return dict(product=p,side=side,n=len(query),references=64,patches=n*n,
         verified=len(query)*8*n*n+repeated.size,self_error=float(err),mismatches=0,
         reference_values=d.size,megabytes=d.nbytes/1.e6)


@torch.inference_mode()
def main():
    asset,job,pool=parents()[:3]
    side=int(sys.argv[1])
    assert side in SIDES and read(job)["side"]==side and read(job)["asset"]==asset
    prepare(side)
    program=Several(Small(asset),side,(12,))
    stats=[]
    for p in P:
        stats.append(extract(program,side,job,pool,p))
        print(p,stats[-1],flush=True)
    table("by.csv",stats)
    save("summary.json",dict(asset=asset,source=job,pool=pool,side=side,products=P,verified=sum(x["verified"] for x in stats),
          references=64,mismatches=0,shape="reference queries followed by trainfit/dev/G02, reference id, raster",
          peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
