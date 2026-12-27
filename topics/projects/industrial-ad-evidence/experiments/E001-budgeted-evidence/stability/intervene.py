"""W08. Fixed integer shifts at the exact tower input resolution."""
from collections import defaultdict
import sys
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize
from common import OUT,EXPAND,expired,save,sha
from contrast.standalone import VisualOnly
from contrast.assets import REVISIONS
from roles.data import load_rgb
from scorecard import parents,read
from stability.offsets import population
from stability.repeat_score import trio
from synth.blocked import BlockBank
from vision import prefix
from kernels import packed

ARMS=("raw","aligned","reverse","grid","canonical")


def motions(data):
    dx,dy=data["aligned"]
    return dict(raw=(0,0),aligned=(dx,dy),reverse=(-dx,-dy),grid=tuple(data["grid"]),
                canonical=tuple(data["canonical"]),both=(dx,dy))


def raster(r):
    x=load_rgb(r).resize((672,672),Image.Resampling.BICUBIC)
    return np.pad(np.asarray(x),((56,56),(56,56),(0,0)),mode="reflect")


def generate(e,p,model,offsets,w4):
    refs,seq=population(p)
    data=read(offsets,p+".json")
    assert [r["id"] for r in refs+seq]==[m["id"] for m in data]
    states=[motions(r) for r in data]
    arms=ARMS+(("both",) if p=="end_cap" else ())
    old,current,_=trio(w4,model,p,672)
    control=np.r_[old,current]
    assert len(seq)==len(control)
    ref=[raster(r) for r in refs]
    count=0
    checks=set()
    def encode(x,move,check=None):
        nonlocal count
        expired()
        u,v=move
        crop=x[56-v:728-v,56-u:728-u]
        assert crop.shape==(672,672,3)
        image=Image.fromarray(np.ascontiguousarray(crop))
        count+=1
        if p=="end_cap":
            return prefix.advance(e,prefix.start(e,image,672),23).raster()
        state=packed.start(e,image,672,check=not checks)
        value=packed.advance(e,state,23).raster()
        if check and check not in checks:
            assert torch.equal(value,prefix.advance(e,prefix.start(e,image,672),23).raster())
            count+=1
            checks.add(check)
        return value
    def memory(moves):
        z=torch.stack([encode(x,t) for x,t in zip(ref,moves,strict=True)])
        return BlockBank(normalize(z.float(),dim=-1),4)
    bank=memory([(0,0)]*8)
    canonical=memory([r["canonical"] for r in states[:8]])
    maps=np.full((len(seq),len(arms),576),np.nan,dtype=np.float32)
    shifts=defaultdict(list)
    for j in range(len(seq)):
        shifts[states[j+8]["aligned"]].append(j)
    for i,(move,indices) in enumerate(shifts.items()):
        if "both" in arms:
            common=memory([move]*8)
        for j in indices:
            rgb=raster(seq[j])
            cached={}
            for k,arm in enumerate(arms):
                t=states[j+8][arm]
                if t not in cached:
                    cached[t]=encode(rgb,t,arm)
                if p!="end_cap" and arm not in checks:
                    assert torch.equal(cached[t],encode(rgb,t,arm))
                lookup=canonical if arm=="canonical" else common if arm=="both" else bank
                maps[j,k]=lookup(cached[t]).cpu().numpy()
            assert np.array_equal(maps[j,0],control[j])
            del cached
        if "both" in arms:
            del common
        if i%10==0:
            print(p,i,len(shifts),count,flush=True)
    assert np.isfinite(maps).all()
    np.save(OUT/(p+".npy"),maps,allow_pickle=False)
    assert p=='end_cap' or set(arms)==checks
    return dict(product=p,backend='native' if p=='end_cap' else 'packed',native_checks=sorted(checks),arms=arms,ids=[r["id"] for r in seq],hash=sha(maps.tobytes()),calls=count,
                n=len(seq),unique_moves=len(shifts),baseline_max_error=0)


@torch.inference_mode()
def main():
    source,weights,m02,small,large=parents()
    model,cohort=sys.argv[1:3]
    assert cohort in ("end_cap","others") and model in ("3B","7B")
    w4=small if model=="3B" else large
    index=read(m02)["index"]
    e=VisualOnly(weights,model)
    records={}
    for p in (("end_cap",) if cohort=="end_cap" else EXPAND[1:]):
        assert read(w4)["maps"][f"{p}-672"]["source"]==index[p]["672"][model]
        records[p]=generate(e,p,model,source,w4)
    save("summary.json",dict(model=model,revision=REVISIONS[model],cohort=cohort,depth=23,side=672,
                              maps=records,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                              preparation="BICUBIC then shift integer RGB at 672, reflect without duplicating endpoints"))


if __name__=="__main__":
    main()
