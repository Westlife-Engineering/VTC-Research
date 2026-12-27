"""D22. Freeze reusable sub-row indices, without copying a single reference tensor to disk."""
from __future__ import annotations
import itertools
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from control import R, digest, get, put, sha
from row_subset import METHODS, compact
from runio import sha_tensor

POLICIES=("whole",*METHODS)
FIELDS=("layer8","layer16","layer24")
CELLS=576
WIDTH=1280
ITEM=2
LENGTH=4*CELLS
BLOCK_BYTES=CELLS*WIDTH*ITEM


def whole_ids(order):
    assert len(order) in (32,12) and sorted(order)==list(range(len(order)))
    return sorted(order[:len(order)//4])


def indices(n,chosen,mode,local=None,cells=CELLS):
    """Absolute patch offsets in the original (image, cell, quadrant) order."""
    assert type(n)==int and n>0 and n%4==0 and mode in POLICIES
    assert len(chosen)==n//4 and chosen==sorted(set(chosen)) and min(chosen)>=0 and max(chosen)<n
    if mode=="whole":
        assert local is None
        ids=torch.arange(n*cells*4).view(n,-1)[chosen].flatten()
    else:
        assert local.shape==(n,cells) and local.dtype in (torch.uint8,torch.long) and local.device.type=="cpu"
        assert local.min()>=0 and local.max()<4
        ids=torch.arange(n*cells)*4+local.long().flatten()
    assert ids.shape==(n*cells,) and bool((ids.diff()>0).all())
    return ids


def leave_out(ids,omit,*,cells=CELLS):
    assert ids.ndim==1 and ids.numel()>0 and ids.dtype==torch.long
    if omit is None:
        return ids
    assert type(omit)==int and 0<=omit<len(ids)//cells
    out=ids[(ids//(cells*4))!=omit]
    assert out.numel()>0 and not bool((out//(cells*4)==omit).any())
    return out


def sizes(n,chosen,omit):
    whole=n*CELLS-(LENGTH if omit in chosen else 0)
    sparse=(n-int(omit is not None))*CELLS
    return {k:whole if k=="whole" else sparse for k in POLICIES}


def recipe(raw,chosen):
    assert raw.dtype==torch.bfloat16 and raw.is_contiguous() and raw.ndim==3
    n=raw.size(0)
    assert raw.shape==(n,LENGTH,WIDTH)
    flat=raw.view(-1,WIDTH)
    result={}
    idx={}
    for mode in POLICIES:
        if mode=="whole":
            k=None
            short=raw[chosen].contiguous()
        else:
            short,k=compact(raw,mode)
            idx[mode]=k.byte()
        pos=indices(n,chosen,mode,k)
        rebuilt=flat.index_select(0,pos)
        assert torch.equal(rebuilt.view(torch.int16),short.reshape(-1,WIDTH).view(torch.int16))
        assert rebuilt.nbytes==n*BLOCK_BYTES and 4*rebuilt.nbytes==flat.nbytes
        result[mode]=dict(raw=sha_tensor(short),positions=sha_tensor(pos),count=len(pos),
                          bytes=rebuilt.nbytes,quadrants=torch.bincount(pos%4,minlength=4).tolist())
        del rebuilt,short
    overlaps={a+"_"+b:int((idx[a]==idx[b]).sum()) for a,b in itertools.combinations(METHODS,2)}
    return dict(source=sha_tensor(raw),methods=result,shared=overlaps),torch.stack(list(idx.values()))


def material(bank,chosen):
    parts=[];summary={}
    n=bank.n
    for field in FIELDS:
        entry,x=recipe(bank.raw[field].view(n,LENGTH,WIDTH),chosen)
        parts.append(x)
        summary[field]=entry
    local=torch.stack(parts)
    assert local.shape==(len(FIELDS),len(METHODS),n,CELLS) and local.dtype==torch.uint8
    desc=dict(n=n,ids=digest(bank.ids),whole=chosen,bank=bank.source_sha,normal=bank.normal_sha,
              fields=summary,storage=local.nbytes,local_sha=sha_tensor(local))
    for m in POLICIES:
        assert sum(sizes(n,chosen,i)[m] for i in range(n))==n*(n-1)*CELLS
    return desc,local.numpy()


def rebuild(bank,summary,local):
    """Compute per-layer indices on CPU and authenticate them before any query is available."""
    n=bank.n
    assert local.shape==(len(FIELDS),len(METHODS),n,CELLS) and local.dtype==torch.uint8
    assert summary["local_sha"]==sha_tensor(local) and summary["storage"]==local.nbytes
    assert summary["bank"]==bank.source_sha and summary["normal"]==bank.normal_sha
    assert summary["n"]==n and summary["ids"]==digest(bank.ids)
    chosen=summary["whole"]
    keep={k:[] for k in POLICIES}
    for field,rows in zip(FIELDS,local,strict=True):
        raw=bank.raw[field]
        ref=summary["fields"][field]
        assert raw.shape==(n*LENGTH,WIDTH) and raw.dtype==torch.bfloat16 and sha_tensor(raw)==ref["source"]
        for policy,ix in zip(POLICIES,[None,*rows],strict=True):
            sel=indices(n,chosen,policy,ix)
            desc=ref["methods"][policy]
            assert sha_tensor(sel)==desc["positions"] and desc["count"]==n*CELLS
            assert desc["bytes"]==n*BLOCK_BYTES
            assert sha_tensor(raw.index_select(0,sel))==desc["raw"]
            keep[policy].append(sel)
    return keep


@torch.no_grad()
def main(file):
    from study import check_stop, path_for
    from runio import grouped,rows
    from frontend import Product
    assert not torch.cuda.is_initialized() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    cfg=get(file)["config"]
    assert cfg["parents"]==["R00a1","D01","D09"] and cfg["samples"]==["support"] and not cfg["pred"]
    assert cfg["methods"]==list(POLICIES)
    root=file.parent/"out";root.mkdir()
    orders=get(path_for("D01","out/orders.json"))
    meta=get(path_for("D09","out/summary.json"))["products"]
    details={}
    rows_by_key=grouped(rows(["support"]))
    assert len(rows_by_key)==27 and set(rows_by_key)==set(orders)==set(meta)
    for key,group in rows_by_key.items():
        check_stop()
        start=time.monotonic()
        bank=Product(key,FIELDS,pin=False)
        assert bank.ids==[r["id"] for r in group] and all(r["label"]==0 for r in group)
        assert sha(bank.folder/"verified.json")==meta[key]["source"] and meta[key]["normal"]==bank.normal_sha
        assert sha(bank.folder/"bank.safetensors")==bank.source_sha
        assert orders[key]["n"]==bank.n and digest(bank.ids)==orders[key]["ordered_id_hash"]
        desc,local=material(bank,whole_ids(orders[key]["methods"]["random"]["order"]))
        out=root/(key+".npy");out.parent.mkdir(exist_ok=True)
        with out.open("xb") as f:np.save(f,local,allow_pickle=False)
        rebuild(bank,desc,torch.from_numpy(np.load(out,allow_pickle=False)))
        details[key]=dict(**desc,sha256=sha(out),seconds=time.monotonic()-start)
        print(key,bank.n,details[key]["seconds"],flush=True)
        del bank
    assert sum(v["n"] for v in details.values())==844
    put(root/"summary.json",dict(products=details,methods=POLICIES,fields=FIELDS,bf16=True,
                                 indices_bytes=sum(v["storage"] for v in details.values()),
                                 per_arm_bytes=3*844*BLOCK_BYTES))
    assert not torch.cuda.is_initialized()


if __name__=="__main__":
    main(Path(sys.argv[1]))
