"""DINO28a. Separate the eight normal witnesses, keeping the original GEMM.

Measure leave-one-workpiece-out distances of each bank patch to the
seven other references. Retain a witness for every query and reference.
No fit labels or query statistics participate in the construction.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,sha
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from phasegrid.score import split
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.check_peaks import Several,stores
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.score import load,TAPS
from smalltower.service import upload

SIDES=(280,392,588,784)


def neighbors(q,bank,r,rev):
    """Nearest per reference. Ties resolve in original merged order within each reference."""
    count=len(q)
    c=q@bank.keys.T
    grouped=c.view(count,count//4,8,4).permute(0,2,1,3).reshape(count,8,count)
    score,witness=grouped.max(-1)
    values=(1-score).index_select(0,r)
    where=rev[witness.index_select(0,r)]
    return values.cpu().numpy(),where.cpu().numpy().astype(np.uint16)


def extract(p,side,curve,program):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    j=curve["index"][p][str(side)]
    cfg=read(j,"design.json")
    assert cfg["ids"]==ids and cfg["refs"]==[r["id"] for r in refs]
    raw=split(load(j,"half",side)[:,TAPS.index(12),cfg["support"].index("global")],side)
    bank=stores(program,[device_rgb(load_rgb(r)) for r in refs])[12]
    n=side//14
    raster_idx=raster(bank.index,n)
    inv=raster_idx.argsort()
    normal=bank.keys.view(n*n//4,8,4,384).transpose(0,1).reshape(8,n*n,384)
    samples=[]
    matched=[]
    for i,q in enumerate(normal):
        d,w=neighbors(q,bank,raster_idx,inv)
        assert abs(d[:,i]).max()<3.e-6
        samples.append(d)
        matched.append(w)
    support=np.stack(samples)
    train=np.stack(matched)
    rest=np.where(~np.eye(8,dtype=bool))[1].reshape(8,7)
    leave=np.stack([support[k][:,a] for k,a in enumerate(rest)])
    assert leave.shape==(8,n*n,7)
    items=[];where=[]
    for i,r in enumerate(rows+h):
        expired()
        f,=upload(program,device_rgb(load_rgb(r)))
        q=F.normalize(f.float().view(-1,384),dim=-1)
        d,w=neighbors(q,bank,raster_idx,inv)
        assert np.array_equal(d.min(1),raw[i]),(p,side,i,abs(d.min(1)-raw[i]).max())
        items.append(d)
        where.append(w)
    data=dict(leave=leave,refwhere=train,dist=np.stack(items),where=np.stack(where))
    assert all(np.isfinite(a).all() for a in data.values())
    assert all(np.max(data[k])<n*n for k in ("refwhere","where"))
    np.savez_compressed(OUT/(p+".npz"),**data)
    save(p+".json",dict(ids=ids,refs=cfg["refs"],pointers=rest.tolist(),shape={k:list(a.shape) for k,a in data.items()},
        digest={k:sha(a.tobytes()) for k,a in data.items()},source=j))
    return dict(product=p,side=side,n=len(ids),queries=raw.size,bank=8*n*n,leave_min=leave.min(2).mean(),
                leave_median=np.median(leave,axis=2).mean(),leave_max=leave.max(2).mean(),mismatches=0)


@torch.inference_mode()
def main():
    asset,job=parents()[:2]
    side=int(sys.argv[1])
    assert side in SIDES
    prepare(side)
    prog=Several(Small(asset),side,(12,))
    records=[]
    for p in P:
        records.append(extract(p,side,read(job),prog))
        print(p,side,records[-1]["queries"],flush=True)
    table("by.csv",records)
    save("summary.json",dict(asset=asset,curves=job,side=side,products=P,queries=sum(r["queries"] for r in records),
        references=8,depth=12,scope="All 16 trainfit + dev + G02. Features for leave-one-out radii use extra only.",
        peak_mib=torch.cuda.max_memory_allocated()/2**20,mismatches=0))


if __name__=="__main__":
    main()
