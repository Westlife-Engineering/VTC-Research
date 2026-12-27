"""DINO26b5. Freeze the 280 head; vary the receiving resolution and map.

One product per Run. Load only selectors already fixed without masks. Use
the original high RGB patch and third block even when the distance
neighborhood was reported on a mixture of low and high fields.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from mapfusion.pair import source,resize
from mapfusion.subpixel import SUB,move
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from subpatch.features import COORDS,average,quantize
from subpatch.fixed import SIDE
from subpatch.online import DELTA,neighborhoods

HEADS=("joined.near","joined.center","values3.near","joined.all_shuffled")


def combine(values,rgb,v):
    """Same 410 inputs, order and arithmetic as winners.rows and features."""
    raw=rgb.astype(float).reshape(-1,14,14,3)
    flat=raw.reshape(-1,196,3)
    contrast=abs(flat-np.median(flat,axis=1,keepdims=True)).mean(-1)
    gy,gx=np.gradient(raw,axis=(1,2))
    grad=np.sqrt((gy**2+gx**2).mean(-1)).reshape(-1,196)
    u=v.reshape(-1,9)
    med=average(np.maximum(u-np.median(u,axis=1,keepdims=True),0.),DELTA)
    warm=average(np.exp(u-u.max(axis=1,keepdims=True)),DELTA)
    raw_z=u-u[:,4:5]
    z=raw_z/np.maximum(u.std(-1,keepdims=True),1.e-9)
    patch=values.reshape(-1,384).astype(float)
    joined=np.hstack([patch,z,raw_z,med,warm,average(grad,COORDS),average(contrast,COORDS)])
    assert joined.shape==(len(patch),410)
    return joined,med


def inputs(prog,rows,s,positions):
    n=s//14
    perm=raster(torch.arange(n*n,device="cuda"),n)
    where=torch.tensor(np.stack(positions,axis=1),device="cuda")
    batches=[]
    pix=[]
    for i,r in enumerate(rows):
        expired()
        f,=upload(prog,device_rgb(load_rgb(r)))
        ids=where[i].flatten()
        feature=F.normalize(f.float().view(-1,384),dim=-1)
        v=feature.index_select(0,perm.index_select(0,ids)).half()
        img=prog.input.view(n,14,n,14,3).permute(0,2,1,3,4).reshape(n*n,14,14,3)
        batches.append(v.cpu().numpy())
        pix.append(img.index_select(0,ids).cpu().numpy())
    return (np.stack(batches).reshape(len(rows),len(positions),2,384),
            np.stack(pix).reshape(len(rows),len(positions),2,14,14,3))


def fetch(archive,k,m):
    c=archive[k+".zero.ix"]
    y,x=np.divmod(c,m*SUB)
    ix=(y//SUB)*m+x//SUB
    assert np.array_equal(move(ix,m,np.zeros((*ix.shape,2),int)),c)
    return ix


@torch.inference_mode()
def main():
    asset,job,curve=parents()[:3]
    p=sys.argv[1]
    assert p in P
    previous=read(job)
    fixed=previous["fixed"]
    low=read(previous["source"])["index"][p]
    assert read(low)["asset"]==asset
    ids=read(fixed,p+".json")["ids"]
    rows,h,g,refs=groups(p)
    assert ids==read(low)["ids"]==[r["id"] for r in rows+h]
    with np.load(parent_file(job,p+".models.npz")) as data:
        params={k:data[k] for k in data}
    with np.load(parent_file(fixed,p+".npz")) as data:
        archive={k:data[k] for k in data if k.endswith(".ix")}
    with np.load(parent_file(job,p+".pred.npz")) as data:
        old={k:data[k] for k in data.files}
    prepare(SIDE)
    model=Small(asset)
    out={};checks=[]
    curves=read(curve)
    for side in SIDE:
        expired()
        n=side//14
        name=str(side)+"b12"
        maps={}
        for suffix,rule in ([("","g2"),("f","far32")] if side>=588 else [("","g2")]):
            z,score,pair=source(curves,p,side,ids,refs,rule)
            assert np.array_equal(pair,fetch(archive,name+suffix,n))
            maps[name+suffix]=z
            if side==280:
                coarse=resize(z,56,"near")
            if side==784 and suffix=="f":
                for k,alpha in (("shape50",.5),("shape25",.25)):
                    maps[k]=coarse*alpha+z*(1.-alpha)
        where=[fetch(archive,k,n) for k in maps]
        prog=Several(model,side,(3,))
        values,rgb=inputs(prog,rows+h,side,where)
        if side==280:
            with np.load(parent_file(low,"real.npz")) as src:
                np.testing.assert_array_equal(src["values"][:,:,0],values[:,0])
                np.testing.assert_array_equal(src["rgb"],rgb[:,0])
        tab=neighborhoods(n)
        for i,(key,z) in enumerate(maps.items()):
            ix=where[i]
            a=z.reshape(len(ids),-1)[np.arange(len(ids))[:,None,None],tab[ix]]
            assembled,med=combine(values[:,i],rgb[:,i],a)
            expected=move(ix,n,quantize(med.reshape(-1,2,2)))
            assert np.array_equal(expected,archive[key+".median.ix"])
            out[key+".features"]=assembled.reshape(len(ids),2,-1)
            for tag in HEADS:
                x=assembled[:,:384] if tag.startswith("values3") else assembled
                v=(x@params[tag+".weight"]+params[tag+".bias"]).reshape(-1,2,2)
                loc=move(ix,n,quantize(v))
                if side==280:
                    np.testing.assert_allclose(v,old[tag+".value"],atol=1.e-10,rtol=0.)
                    assert np.array_equal(loc,old[tag+".ix"])
                out[key+"."+tag+".ix"]=loc
                diff=(quantize(v)-quantize(med.reshape(-1,2,2)))/SUB
                checks.append(dict(product=p,side=side,view=key,head=tag,n=len(ix),
                    changed=np.any(loc!=expected,axis=1).sum(),mean_shift=np.linalg.norm(diff,axis=-1).mean(),
                    clipped=(abs(v)>.5).mean()))
        print(side,p,list(maps),flush=True)
        del prog
    table("checks.csv",checks)
    np.savez_compressed(OUT/(p+".npz"),**out)
    save("summary.json",dict(asset=asset,source=job,fixed=fixed,curve=curve,product=p,ids=ids,side=SIDE,heads=HEADS,
        views=[r["view"] for r in checks if r["head"]==HEADS[0]],queries=len(rows)-16,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        note="Frozen head trained on other five products at 280. D3 original fields and recorded D26c sites only."))


if __name__=="__main__":
    main()
