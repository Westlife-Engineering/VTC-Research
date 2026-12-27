"""G05. Label-symmetric exchange of candidate regions in matched C1 pairs.

Use C1 visibility to define pairs, never to propose or orient a region. No masks.
A P0/P1 normal-normal placebo uses disjoint products' own development negatives.
Swap *after resize*, at complete patch boundaries. Sequence and positions fixed.
"""
from dataclasses import replace
import json

import numpy as np
import torch
from PIL import Image
from common import OUT, expired, parent_file, read_jsonl, save, sha
from engine import Engine, tensor_hash
from evidence.memory import build_bank, reference_distance, representation
from evidence.verify import groups, load_map
from roles.data import load_rgb
from scorecard import parents, read
from vision import prefix
from vision.grid import neighbors
from vision.analyze import reduce


SIDE=392
G=14


def pair_table(rows,h,g):
    pairs=[("visibility",int(i),len(rows)+j) for j,i in enumerate(g["ix"])]
    # Sorted hash randomizes which of two normals is called the first.
    normal=sorted(map(int,g["neg"]),key=lambda i:sha(f"G05/placebo/{rows[i]['id']}".encode()))
    pairs.extend(("normal",a,b) for a,b in zip(normal[::2],normal[1::2]))
    assert len(set(i for _,a,b in pairs for i in (a,b)))==len(pairs)*2
    return pairs


def propose(x,y):
    heat=np.maximum(x,y).reshape(G,G).astype(float)
    scores=np.lib.stride_tricks.sliding_window_view(heat,(2,2)).sum((-2,-1))
    r,c=divmod(int(np.argmax(scores)),G-1)
    def ix(r,c):
        return [v*G+u for v in (r,r+1) for u in (c,c+1)]
    hot=ix(r,c)
    mirror=ix(G-2-r,G-2-c)
    # The middle window is symmetric. Use the opposite half for this exact tie.
    fallback=bool(set(mirror)&set(hot))
    if fallback:
        mirror=ix((r+6)%(G-1),(c+6)%(G-1))
    assert not set(mirror)&set(hot)
    return dict(hot=hot,mirror=mirror),fallback


def blend(x,y,ix):
    z=x.clone()
    z[ix]=y[ix]
    return z


@torch.inference_mode()
def main():
    h01=parents()[0]
    p,side,rows,h,g,names,maps=load_map(h01)
    assert side==SIDE
    ref=groups(p)[3]
    order=rows+h
    pairs=pair_table(rows,h,g)
    e=Engine()
    far=neighbors(side,e.device)
    bank=build_bank(e,ref,SIDE,layers=(20,),rep=("raw",))[20,"raw"]
    assert tensor_hash(bank)==read(h01,"protocol.json")["bank_sha"]["20.raw"]
    source=maps[:,names.index("16.raw.eight")]
    check=maps[:,names.index("20.raw.eight")]
    save("design.json",dict(source=h01,pairs=[[typ,order[i]["id"],order[j]["id"]] for typ,i,j in pairs],
                            product=p,side=SIDE,n=196,k=196,lm=True,area_cells=4,query="max pair b16, top 2x2",
                            interventions=["resized RGB patch","post block 16","post merger"],
                            controls=["180 degree mirror, translate centre","normal-normal"]))
    def score(v):
        x=representation(v,"raw",G)
        return reference_distance(x,bank,far).amin(0).amax(-1).cpu().numpy()
    def original(i):
        rgb=load_rgb(order[i])
        z=e.prepare(rgb,SIDE,taps=(16,20))
        lm=e.read(z)
        assert lm["k"]==196 and lm["first_length"]==233
        d=score(z["blocks"][20])
        assert np.array_equal(d,check[i])
        st=prefix.start_pixels(e,z["pixels"],z["grid"],SIDE)
        win=st.inverse.argsort()
        inputs={"pixel":z["pixels"].reshape(196,4,-1),"b16":z["blocks"][16],"merger":z["visual"]}
        return dict(state=st,win=win,p=z,inputs=inputs,raw=dict(lm=lm["score"],b20=float(reduce(d,2))),
                    rgb=rgb)
    def forward(a,mode,value,verify=False):
        z=a["p"]
        if mode=="merger":
            return dict(lm=e.read(z,value)["score"])
        if mode=="pixel":
            st=prefix.start_pixels(e,value.reshape_as(z["pixels"]),z["grid"],SIDE)
        else:
            assert mode=="b16"
            x=value.index_select(0,a["win"]).reshape(-1,1280)
            st=replace(a["state"],x=x,layer=16)
        at20=prefix.advance(e,st,20).raster()
        d=score(at20)
        vis=prefix.merger(e,prefix.advance(e,st,32))
        if verify:
            assert torch.equal(at20,z["blocks"][20]) and torch.equal(vis,z["visual"])
        return dict(lm=e.read(z,vis)["score"],b20=float(reduce(d,2)))
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,(typ,left,right) in enumerate(pairs):
            expired()
            a,b=original(left),original(right)
            assert torch.equal(a["p"]["pos"],b["p"]["pos"])
            windows,shift=propose(source[left],source[right])
            assert (windows,shift)==propose(source[right],source[left])
            rec=dict(i=i,kind=typ,a=order[left]["id"],b=order[right]["id"],windows=windows,
                     translated=shift,raw=[a["raw"],b["raw"]],interventions={})
            for key,indices in windows.items():
                ix=torch.tensor(indices,device=e.device)
                for mode in ("pixel","b16","merger"):
                    result=[]
                    for u,v in [(a,b),(b,a)]:
                        old=u["inputs"][mode]
                        new=blend(old,v["inputs"][mode],ix)
                        if i==0:
                            check_same=forward(u,mode,old,True)
                            assert all(u["raw"][k]==s for k,s in check_same.items())
                            if mode=="pixel":
                                # Patch replacement must exactly equal a paste on the resized RGB.
                                r,c=divmod(indices[0],14)
                                rect=(28*c,28*r,28*(c+2),28*(r+2))
                                rgb1= u["rgb"].resize((SIDE,SIDE),Image.Resampling.BICUBIC)
                                rgb2= v["rgb"].resize((SIDE,SIDE),Image.Resampling.BICUBIC)
                                rgb1.paste(rgb2.crop(rect),rect)
                                px,_=prefix.pixels(e,rgb1,SIDE)
                                assert torch.equal(px.view_as(new),new)
                        result.append(forward(u,mode,new))
                    rec["interventions"][mode+"."+key]=result
            f.write(json.dumps(rec,allow_nan=False)+"\n")
            f.flush()
            if i%10==0:
                print(p,typ,i,len(pairs),torch.cuda.max_memory_allocated()/2**20)
    save("summary.json",dict(product=p,visible=len(h),normal=len(pairs)-len(h),pairs=len(pairs),
                             peak_mib=torch.cuda.max_memory_allocated()/2**20,raw_agree=2*len(pairs)))


if __name__=="__main__":
    main()
