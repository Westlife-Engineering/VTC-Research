"""Archive complete-query distances and pre-decision evidence for DINO37e/f."""
from dataclasses import asdict
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from mapfusion.subpixel import move,SUB
from peakspace.peaks import select
from reexpand.stage import programs,plan,build,Route
from reexpand.core import FULL
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from subpatch.features import quantize
from subpatch.online import neighborhoods,grid
from subpatch.service import local_features


def head(fit,p):
    with np.load(parent_file(fit,p+".models.npz")) as z:
        return z["VH.weight"],z["VH.bias"]


def centers(near,ix,third,n,model):
    w,b=model
    v=local_features("VH",near.reshape(-1,9),None,third.reshape(-1,384).astype(float))
    shift=quantize(v@w+b).reshape(-1,2,2)
    return move(ix,n,shift)


def collect(p,stages,taps,fit,prior,probe):
    rows,h,g,refs=groups(p)
    items=rows+h
    if probe:
        items=items[:20]
    model=head(fit,p)
    ref=[device_rgb(load_rgb(r)) for r in refs]
    banks=build(stages,taps,ref)
    lookup={s:grid(s) for s in {r.side for r in stages}}
    raw={};evidence={};stats=[]
    meta=read(prior,p+".json")
    assert meta["ids"][:len(items)]==[r["id"] for r in items] and meta["refs"]==[r["id"] for r in refs]
    for r in stages:
        raw[r.name+".refs"]=banks[r][1].cpu().numpy().astype(np.uint16)
        evidence[r]=[]
    for row in items:
        expired()
        rgb=device_rgb(load_rgb(row))
        for r,prog in stages.items():
            bank=banks[r][0]
            z,h3,ix=upload(prog,rgb)
            q=F.normalize(z.float().view(-1,384),dim=-1)
            d=bank.whole(q)
            score,_,pair=bank.choose(d,"far32")
            ids=lookup[r.side][1].index_select(0,pair)
            t=F.normalize(h3.view(-1,384).index_select(0,ids).float(),dim=1).half()
            evidence[r].append((raster(d,r.side//14).cpu().numpy(),float(score),pair.cpu().numpy(),
                                ix.cpu().numpy().astype(np.uint16),t.cpu().numpy()))
    with np.load(parent_file(prior,p+".npz")) as f:
        for r in stages:
            expired()
            field,score,ix,keep,third=map(np.stack,zip(*evidence[r],strict=True))
            n=r.side//14
            expected=select(field,n,"far32")
            np.testing.assert_array_equal(expected.positions,ix)
            np.testing.assert_array_equal(expected.score,score)
            near=field[np.arange(len(field))[:,None,None],neighborhoods(n)[ix]]
            mu=score[:16].mean()
            sd=score[:16].std()
            values=(near.astype(float)-mu)/sd
            point=centers(values,ix,third,n,model)
            pre=""
            if r==Route(784,12):
                pre=FULL.key+".full"
            elif r.begin and r.stop==12 and r.end==11 and r.rep in ("mean","phase") and r.weight=="none":
                key=r.design.key
                pre=key+".matched"
                np.testing.assert_array_equal(raw[r.name+".refs"],f[key+".refs"])
                np.testing.assert_array_equal(keep,f[key+".positions"][:len(items)])
            if pre:
                np.testing.assert_array_equal(field,f[pre][:len(items)])
            assert np.isfinite(field).all() and (np.diff(keep.astype(int),axis=1)>0).all()
            raw.update({r.name+"."+k:v for k,v in dict(field=field,score=score,ix=ix,third=third,near=near,point=point,kept=keep).items()})
            stats.append(dict(arm=r.name,product=p,queries=len(items),verified=len(items)*n*n if pre else 0,
                locations=2*len(items),patches=r.depth_cost,attention=r.attention_cost))
    np.savez(OUT/(p+".npz"),**raw)
    save(p+".json",dict(ids=[r["id"] for r in items],refs=meta["refs"]))
    print(p,len(items),sum(x["verified"] for x in stats),flush=True)
    return stats


@torch.inference_mode()
def main():
    asset,fit,prior=parents()[:3]
    batch=sys.argv[1]
    probe="probe" in sys.argv
    choices=plan()[batch]
    prepare(sorted({r.side for r in choices}))
    stages,taps=programs(Small(asset),choices)
    results=[r for p in (P[:1] if probe else P) for r in collect(p,stages,taps,fit,prior,probe)]
    table("by.csv",results)
    save("summary.json",dict(asset=asset,fit=fit,prior=prior,batch=batch,probe=probe,
          routes={r.name:asdict(r) for r in choices},peak_mib=torch.cuda.max_memory_allocated()/2**20,
          verified=sum(x["verified"] for x in results),third="current view full B3 tap, selected two normalized tokens",
          reference="each reference masks own eight-way early slot, final lookup matched"))


if __name__=="__main__":
    main()
