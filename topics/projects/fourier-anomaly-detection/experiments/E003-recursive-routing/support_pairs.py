"""Directed normal-to-normal subpatch distances, using the R00cpu GEMM orientation."""
from __future__ import annotations
import concurrent.futures as cf
from collections import defaultdict
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import numpy as np
from control import E,R,get,put,sha,now

TAPS=(8,16,24)


def tap_pairs(x):
    """The unobserved diagonal has no legal use, even in subset calibration."""
    import torch
    assert x.ndim==3 and x.dtype==torch.float32 and x.device.type=="cpu"
    images,rows,_=x.shape
    assert 2<=images<=32 and rows%4==0
    pairs=torch.full((images,images,rows),float("inf"),dtype=x.dtype)
    for i in range(images):
        for j in range(i):
            z=x[i] @ x[j].T
            pairs[i,j]=1-z.amax(1).clamp_(-1,1)
            pairs[j,i]=1-z.amax(0).clamp_(-1,1)
            del z
    return pairs.numpy()


def ids(values,n):
    idx=np.asarray(values)
    assert idx.dtype.kind in "iu" and idx.ndim==1 and 0<len(idx)<=n
    assert len(np.unique(idx))==len(idx) and idx.min()>=0 and idx.max()<n
    return idx


def pool(d,src,ref):
    """First minimize across reference images for each patch, then maximize in-cell."""
    n,other,width=d.shape
    i=ids(src,n);j=ids(ref,n)
    assert d.dtype==np.float32 and n==other and width%4==0
    result=d[np.ix_(i,j)].min(1)
    assert np.isfinite(result).all() and 0<=result.min() and result.max()<=2
    return result.reshape(len(i),-1,4).max(2)


def product(out,key,records,normal_hash):
    import torch
    from support import validate,keyset
    from safetensors import safe_open
    from e007.features import normalize
    start=time.monotonic()
    assert not torch.cuda.is_initialized() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    root=R/"bank"/key
    parent=validate(key,tensors=False)
    assert parent["keyset"]==keyset(records)
    assert [a["id"] for a in parent["refs"]]==[r["id"] for r in records]
    assert sha(root/"normal.npy")==normal_hash
    n=len(records);idx=np.arange(n)
    normal=np.load(root/"normal.npy",allow_pickle=False)
    assert normal.shape==(n,4,576) and normal.dtype==np.float32
    merger=np.load(root/"loo_pairs.npy",allow_pickle=False)
    np.testing.assert_array_equal(normal[:,0],merger.min(1))
    folder=out/key;folder.mkdir(parents=True,exist_ok=False)
    hashes={}
    with safe_open(root/"bank.safetensors",framework="pt",device="cpu") as f:
        for c,tap in enumerate(TAPS,1):
            tensor=f.get_tensor(f"layer{tap}")
            assert tensor.shape==(2304*n,1280) and tensor.dtype==torch.bfloat16
            distances=tap_pairs(normalize(tensor).reshape(n,2304,1280))
            valid=distances[~np.eye(n,dtype=bool)]
            assert np.isfinite(valid).all() and valid.min()>=0 and valid.max()<=2
            assert np.isposinf(distances[idx,idx]).all()
            actual=pool(distances,idx,idx)
            np.testing.assert_array_equal(actual,normal[:,c])
            path=folder/f"tap{tap}.npy"
            with path.open("xb") as target:np.save(target,distances,allow_pickle=False)
            hashes[str(tap)]=dict(sha=sha(path),bytes=path.stat().st_size)
            del valid,distances,tensor
    return key,dict(seconds=time.monotonic()-start,n=n,pairs=n*(n-1),taps=hashes,
                    normal=normal_hash,source=sha(root/"verified.json"),keyset=parent["keyset"],
                    matched=n*4*576)


def batch(jobs,cores,base):
    os.sched_setaffinity(0,range(base,base+cores))
    import torch
    torch.set_num_threads(cores)
    assert torch.get_num_threads()==cores
    result=[]
    for item in jobs:
        assert not (R/"state/stop").exists()
        key,report=product(*item)
        print(now(),key,base,report["n"],round(report["seconds"],2),flush=True)
        result.append((key,report))
    return result


def main(file):
    from study import info
    from runio import grouped,rows
    state=get(file);cfg=state["config"]
    assert cfg["pred"]==[] and cfg["parents"]==["R00a1"] and cfg["samples"]==["support"]
    root,meta,st,_=info("R00a1")
    assert state["receipts"]=={"R00a1":st["receipt"]} and state["samples"]==meta["samples"]
    cert=R/"bank/certified.json"
    assert sha(cert)==cfg["certificate"]
    certified=get(cert)
    original=R/"runs"/get(root/"review.json")["details"]["cpu"]
    assert certified["run_id"]==original.name and sha(original/"review.json")==sha(cert)
    assert get(original/"frozen.json")["parent"]==root.name
    catalog=grouped(rows(["support"]))
    assert set(catalog)==set(certified["products"]) and len(catalog)==27
    assert sum(len(v) for v in catalog.values())==844
    out=file.parent/"out";out.mkdir()
    jobs=[(out,k,v,certified["products"][k]) for k,v in catalog.items()]
    slots=cfg["bases"]; count=len(slots); size=cfg["cores"]
    assert len({c for base in slots for c in range(base,base+size)})==count*size
    assert all(c in os.sched_getaffinity(0) for base in slots for c in range(base,base+size))
    results={}
    with cf.ProcessPoolExecutor(max_workers=count,mp_context=mp.get_context("spawn")) as workers:
        futures=[workers.submit(batch,jobs[j::count],size,base) for j,base in enumerate(slots)]
        for future in cf.as_completed(futures):
            for key,item in future.result():
                assert key not in results
                results[key]=item
    assert set(results)==set(catalog)
    matched=sum(r["matched"] for r in results.values())
    assert matched==844*4*576
    put(out/"summary.json",dict(products=results,matched=matched,certificate=cfg["certificate"],
                bytes=sum(q["bytes"] for r in results.values() for q in r["taps"].values()),
                pairs=sum(r["pairs"] for r in results.values())))
    print(len(results),"verified",matched,"original map entries matched")


if __name__=="__main__":
    main(Path(sys.argv[1]))
