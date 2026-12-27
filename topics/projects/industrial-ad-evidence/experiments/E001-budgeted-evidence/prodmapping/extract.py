"""D49a. Label-blind inactive and perturbed images on the same reference and T16."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,product_rows,expired,save,sha
from contrast.score import P
from fastpixels import prepare,device_rgb
from peakspace.peaks import select
from prodmapping.probes import changed
from reexpand.router import BASE
from reexpand.stage import programs,build
from reexpand.dense import head,centers
from reservoir.distances import extension
from reviewpath.cpu import Review
from reviewpath.live import style
from roles.data import load_rgb
from scorecard import parents,table
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from subpatch.online import neighborhoods
from timing import observe


def population(p,pool):
    refs=product_rows(p,"extra",roles=("extra",))["extra"]
    fit=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
    normals=extension(pool,p)
    assert list(map(len,(refs,fit,normals)))==[8,16,56]
    allrows=refs+fit+normals
    assert all(r["official_pool"]=="train" and not r["label"] for r in allrows)
    assert all(len({r[k] for r in allrows})==80 for k in ("id","group","file_sha256"))
    return refs,fit,normals


def run_one(image,stages,banks,out):
    expired()
    rgb=device_rgb(image)
    for r,stage in stages.items():
        x,h3,keep=upload(stage,rgb)
        n=r.side//14
        bank=banks[r][0]
        q=F.normalize(x.float().view(-1,384),dim=-1)
        d=bank.whole(q)
        score,_,ix=bank.choose(d,"far32")
        v=raster(bank.index,n).index_select(0,ix)
        feat=F.normalize(h3.view(-1,384).index_select(0,v).float(),dim=1).half()
        out[r].append((float(score),ix.cpu().numpy(),raster(d,n).cpu().numpy(),feat.cpu().numpy(),
                     keep.cpu().numpy().astype(np.uint16)))


def product(p,pool,fit,engine,stages,taps):
    refs,training,normal=population(p,pool)
    model=head(fit,p)
    banks=build(stages,taps,[device_rgb(load_rgb(r)) for r in refs])
    out={r:[] for r in stages}
    for row in training:
        run_one(load_rgb(row),stages,banks,out)
    masks=[];info=[]
    for i,row in enumerate(normal):
        im=load_rgb(row)
        run_one(im,stages,banks,out)
        for probe,ids,data in changed(im,row["id"]):
            run_one(probe,stages,banks,out)
            masks.append(ids)
            info.append(dict(origin=i,**data,sha=sha(ids.tobytes())))
        assert len(masks)==(i+1)*8
        if i%10==0:
            print(p,i,len(masks),flush=True)
    saved={}
    altered=np.flatnonzero(np.tile([False]+[True]*8,56))+16
    clean=np.arange(16,16+56*9,9)
    quality=[]
    for r,entries in out.items():
        expired()
        val,ix,field,third,keep=map(np.stack,zip(*entries,strict=True))
        n=r.side//14
        check=select(field,n,"far32")
        np.testing.assert_array_equal(val,check.score)
        np.testing.assert_array_equal(ix,check.positions)
        s=val[:16]
        near=field[np.arange(len(val))[:,None,None],neighborhoods(n)[ix]]
        loc=centers((near.astype(float)-s.mean())/s.std(),ix,third,n,model)
        pixels=[]
        for j,truth in zip(altered,masks,strict=True):
            pair=loc[j]
            output=engine(pair,n*15,style(pair,n*15,"inverse"),2048)
            pixels.append(np.isin(truth,output,assume_unique=True).mean())
        ratio=np.array(pixels)
        prefix=r.name+"."
        for name,v in dict(val=val,ix=ix,field=field,near=near,third=third,keep=keep,loc=loc,ratio=ratio).items():
            saved[prefix+name]=v
        raw=val[clean]
        good=raw<=max(s)
        alert=val[altered]>max(s)
        quality.append(dict(product=p,arm=r.name,n=len(altered),normal=len(raw),fp=(~good).sum(),alarm=alert.sum(),
                       pure=(ratio>=.5).sum(),joint=(alert&(ratio>=.5)).sum(),
                       effective=(np.repeat(good,8)&alert&(ratio>=.5)).sum()))
    np.savez_compressed(OUT/(p+".npz"),**saved)
    table(p+".csv",info)
    save(p+".json",dict(refs=[r["id"] for r in refs],fit=[r["id"] for r in training],
           normal=[r["id"] for r in normal],arms=[r.name for r in stages]))
    return quality


@torch.inference_mode()
def main():
    asset,fit,pool=parents()[:3]
    group=int(sys.argv[1])
    assert group in range(3)
    with observe():
        prepare([588,672,784])
        stages,taps=programs(Small(asset),BASE)
        engine=Review()
        rows=[v for p in P[group::3] for v in product(p,pool,fit,engine,stages,taps)]
        table("normal.csv",rows)
        save("summary.json",dict(asset=asset,pool=pool,fit=fit,group=group,products=P[group::3],
             arms=[r.name for r in stages],compiler=engine.meta,peak_mib=torch.cuda.max_memory_allocated()/2**20,
             order="16 calibration-training, then 56 interleaved normal and eight probes, in table origin order."))


if __name__=="__main__":
    main()
