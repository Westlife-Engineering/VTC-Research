"""T4a. Compare raw inputs, hidden tensors, stage outputs and resident banks."""
import argparse
import numpy as np
import torch
from common import save,expired
from contrast.runtime import Paths,spec
from contrast.score import P,load,NAMES
from contrast.standalone import VisualOnly
from evidence.verify import groups
from engine import tensor_hash
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read
from vision import prefix
from accelerated.front import Layout


def models(control):
    return {k:VisualOnly(read(control)["source"],k) for k in ("3B","7B")}


def sources(root):
    return read(read(root)["sources"][0])["index"]


def layouts(engines):
    return {(k,s):Layout(engines[k],s) for k,s in (("3B",392),("7B",392),("3B",672))}


def groups_for(r,key):
    return sorted([a for a in r.taps if spec(a)[:2]==key],key=lambda a:spec(a)[2])


def metadata(r):
    return {k:dict(bytes=int(b.size_bytes),shape=list(b.shape),tile=b.tile) for k,b in r.banks.items()}


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("product",choices=P)
    ap.add_argument("--limit",type=int,default=4)
    a=ap.parse_args()
    root,control,*prior=parents()
    idx=sources(root)
    p=a.product
    e=models(control)
    fast=layouts(e)
    cfg=read(root,p+".json")
    original=Paths(e,p,idx,cfg)
    refs=groups(p)[3]
    rows=refs[:2]+original.rows[:a.limit]
    checks=[]
    for pair,layout in fast.items():
        size,side=pair
        keys=groups_for(original,pair)
        engine=e[size]
        _,_,_,rs,hs,_,raw,_=load(idx[p][str(side)][size])
        known={r["id"]:v for r,v in zip(rs+hs,raw,strict=True)}
        for row in rows:
            expired()
            image=load_rgb(row)
            px,grid=prefix.pixels(engine,image,side)
            base=packed.geometry(engine,px,grid,side,check=True)
            state=layout.begin(image)
            assert torch.equal(layout.pixels(),px)
            assert torch.equal(state.x,base.x)
            assert all(torch.equal(x,y) for x,y in zip(state.rotary,base.rotary,strict=True))
            assert torch.equal(state.inverse,base.inverse)
            rec=dict(id=row["id"],role=row["role"],model=size,side=side,pixels=tensor_hash(px),taps={})
            for key in keys:
                depth=spec(key)[2]
                packed.advance(engine,base,depth,tile=layout.tile)
                layout.advance(state,depth)
                assert torch.equal(state.x,base.x)
                out=original.banks[key](state.raster())
                if row["id"] in known:
                    arr=known[row["id"]][NAMES.index(f"b{depth}")]
                    assert np.array_equal(out.cpu().numpy(),arr)
                rec["taps"][key]=dict(feature=tensor_hash(state.x),map=tensor_hash(out))
            checks.append(rec)
        print(pair,len(rows),keys,flush=True)
    save("checks.json",checks)
    save("summary.json",dict(product=p,n=len(rows),features=sum(len(x["taps"]) for x in checks),pixels=len(checks),
                             maps=sum(len(x["taps"]) for x in checks if x["role"]=="dev"),banks=metadata(original)))


if __name__=="__main__":
    main()
