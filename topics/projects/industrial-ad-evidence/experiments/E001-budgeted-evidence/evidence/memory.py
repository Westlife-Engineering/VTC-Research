"""H01. Same training-normal memory in every product. No visibility label at inference."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from common import PRODUCTS, EXPAND, OUT, expired, paired, product_rows, save
from engine import Engine, tensor_hash
from roles.data import load_rgb
from vision import prefix
from vision.grid import neighbors

TAPS = (16,20,24)
REP = ("raw","dc","local","cell")
POOL = ("one","three","eight","twoavg","median")


def data(p):
    dev=product_rows(p,"manifest" if p in PRODUCTS else "extension",roles=("dev",))["dev"]
    hidden=product_rows(p,"visibility",roles=("hidden",))["hidden"]
    fit=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
    ref=product_rows(p,"extra",roles=("extra",))["extra"]
    assert len(ref)==8 and len(fit)==16
    assert all(r["official_pool"]=="train" and not r["label"] for r in fit+ref)
    assert all(len(set(x[k] for x in ref+fit+dev+hidden))==len(ref+fit+dev+hidden)
               for k in ("id","group","file_sha256"))
    return ref, fit+dev+hidden


def representation(x, key, grid):
    # x: [N,4,D] in within-merge raster order. DC is whole-image centering.
    n=x.shape[0]
    assert n==grid*grid and x.shape[1]==4
    v=x.float()
    if key=="cell":
        v=v.mean(1,keepdim=True)
    elif key=="dc":
        v=v-v.mean(dim=(0,1),keepdim=True)
    elif key=="local":
        z=v.reshape(grid,grid,2,2,-1).permute(4,0,2,1,3).reshape(1,-1,2*grid,2*grid)
        smooth=F.avg_pool2d(z,5,1,padding=2,count_include_pad=False)
        v=(z-smooth).reshape(-1,grid,2,grid,2).permute(1,3,2,4,0).reshape_as(v)
    else:
        assert key=="raw"
    return F.normalize(v,dim=-1)


def reference_distance(x,refs,far):
    # Cosine per native patch. Search within a 3x3 neighborhood of *merged cells*.
    b,n,q,c=refs.shape
    assert x.shape==(n,q,c)
    sim=x.reshape(n*q,c) @ refs.reshape(b*n*q,c).T
    sim=sim.view(n,q,b,n,q).amax(-1)
    sim.masked_fill_(far[:,None,None,:],-torch.inf)
    return (1-sim.amax(-1)).permute(2,0,1)


def pool(d):
    # Do not let different patches compete until after per-reference aggregation.
    rank=d.sort(dim=0,stable=True).values
    return torch.stack([d[0],d[:3].amin(0),rank[0],rank[:2].mean(0),(rank[3]+rank[4])*.5]).amax(-1)


def build_bank(e,rows,side,layers=TAPS,rep=REP):
    grid=side//28
    lists={(i,r):[] for i in layers for r in rep}
    for row in rows:
        st=prefix.start(e,load_rgb(row),side)
        for layer in layers:
            z=prefix.advance(e,st,layer).raster()
            for r in rep:
                lists[layer,r].append(representation(z,r,grid))
    bank={}
    for key in list(lists):
        bank[key]=torch.stack(lists.pop(key))
    return bank


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("product",choices=PRODUCTS+EXPAND)
    ap.add_argument("side",type=int,choices=(392,672))
    a=ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    ref,queries=data(a.product)
    e=Engine()
    far=neighbors(a.side,e.device)
    bank=build_bank(e,ref,a.side)
    # Reuse intrinsic layers only; exit at block 24 without merger/LM.
    names=[f"{i}.{r}.{s}" for i in TAPS for r in REP for s in POOL]
    save("protocol.json",dict(layers=TAPS,representation=REP,pooling=POOL,channels=names,
                               product=a.product,side=a.side,references=[r["id"] for r in ref],
                               bank_sha={f"{i}.{r}":tensor_hash(x) for (i,r),x in bank.items()},
                               bank_bytes=sum(v.numel()*v.element_size() for v in bank.values()),
                               ids=[r["id"] for r in queries],k=0,language=False))
    maps=[]
    records=[]
    with (OUT/"predictions.jsonl").open("x") as f:
        for j,row in enumerate(queries):
            expired()
            st=prefix.start(e,load_rgb(row),a.side)
            responses=[]
            for layer in TAPS:
                z=prefix.advance(e,st,layer).raster()
                for key in REP:
                    v=representation(z,key,a.side//28)
                    d=reference_distance(v,bank[layer,key],far)
                    responses.append(pool(d))
            vec=torch.cat(responses).cpu().numpy()
            assert np.isfinite(vec).all() and vec.shape==(len(names),(a.side//28)**2)
            maps.append(vec)
            rec=dict(id=row["id"],product=a.product,role=row["role"],n=(a.side//28)**2,k=0,depth=st.layer,
                     layers=TAPS,sha=tensor_hash(torch.from_numpy(vec)))
            records.append(rec)
            f.write(json.dumps(rec)+"\n")
            f.flush()
            if j%20==0:
                print(j,len(queries),torch.cuda.max_memory_allocated()/2**20)
            del st,z,v,d,responses
    paired(records,queries)
    np.save(OUT/"maps.npy",np.stack(maps),allow_pickle=False)
    save("summary.json",dict(product=a.product,side=a.side,n=len(records),depth=24,shape=list(np.stack(maps).shape),
                              peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
