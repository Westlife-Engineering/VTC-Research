"""DINO29d2/d3. Apply the frozen VH head across independent reference choices.

Use block 3 only at each requested location for the high view. Hold the whole
low raster inside each product to reuse for the eight-neighbor controls.
"""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from mapfusion.subpixel import move
from reservoir.fusion import BLOCKS,design,neighborhood
from reservoir.screen import field,panel
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from subpatch.features import quantize
from subpatch.online import neighborhoods
from subpatch.service import local_features
from timing import observe


def patches(prog,rows,select=None):
    n=prog.side//14
    perm=raster(torch.arange(n*n,device="cuda"),n)
    if select is not None:
        ix=torch.tensor(select.reshape(len(rows),-1),device="cuda")
    values=[]
    for i,r in enumerate(rows):
        expired()
        f,=upload(prog,device_rgb(load_rgb(r)))
        feature=F.normalize(f.float().view(-1,384),dim=-1)
        index=perm if select is None else perm.index_select(0,ix[i])
        values.append(feature.index_select(0,index).half().cpu().numpy())
    if select is None:
        return np.stack(values)
    return np.stack(values).reshape(*select.shape,384)


def predict(q,z,ix,n,w,bias):
    char=local_features("VH",z.reshape(-1,9),None,q.reshape(-1,384).astype(float))
    assert char.shape==(ix.size,406)
    delta=quantize(char@w+bias).reshape(*ix.shape,2)
    return move(ix,n,delta),delta


def local_options(values,heat,ix,delta,n,w,bias):
    """The C16d proposals. Ties use raster order, including borders."""
    tab=neighborhoods(n)
    first=ix[:,0]
    u=tab[first]
    valid=u!=first[:,None]
    v=np.stack(np.divmod(u,n),axis=2)-np.stack(np.divmod(first,n),axis=1)[:,None]
    orient=v/np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1.)
    def pick(a):
        j=np.where(valid,a,-np.inf).argmax(1)
        return u[np.arange(len(u)),j],orient[np.arange(len(u)),j]
    top,_=pick(heat.reshape(len(u),-1)[np.arange(len(u))[:,None],u])
    direction=delta[:,0].copy()
    ray,_=pick((orient*direction[:,None]).sum(2))
    ray=np.where((direction==0).all(axis=1),top,ray)
    offset=np.stack(np.divmod(ray,n),axis=1)-np.stack(np.divmod(first,n),axis=1)
    away,_=pick(-(orient*offset[:,None]).sum(2))
    selected=np.stack((top,ray,away),axis=1)
    assert np.all(first[:,None]!=selected)
    q=values[np.arange(len(ix))[:,None],selected]
    z=neighborhood(heat,selected)
    pos,_=predict(q,z,selected,n,w,bias)
    return {k:t for k,t in zip(("top","ray","away"),pos.T,strict=True)}


def trial(job,ref,cache,p,towers):
    meta=read(job)
    m,n=meta["first"]//14,meta["last"]//14
    a,b=meta["low"],meta["high"]
    rows,h,g,source,low=panel(read(a)["job"],p)
    ids=[r["id"] for r in rows+h]
    assert source["ids"]==ids==read(job,p+".json")["ids"]==read(ref,p+".json")["ids"]
    with np.load(parent_file(job,p+".npz")) as f:
        src={k:f[k] for k in f.files}
    with np.load(parent_file(read(ref)["fit"],p+".models.npz")) as f:
        w,bias=f["VH.weight"],f["VH.bias"]
    with np.load(parent_file(ref,p+".loc.npz")) as f:
        truth={k:f[k] for k in f.files if k.endswith("VH.ix")}
    if m==20:
        assert read(cache,p+".json")["ids"]==ids
        values=np.load(parent_file(cache,p+".npy"),mmap_mode="r")
    else:
        values=patches(towers[m],rows+h)
    assert values.shape==(len(ids),m*m,384)
    data={}
    idx=np.arange(len(ids))
    with np.load(parent_file(a,p+".npz")) as f:
        for name,block in BLOCKS.items():
            k="lo."+name
            ix=src[k+".ix"]
            q=values[idx[:,None],ix]
            loc,delta=predict(q,src[k+".z"],ix,m,w,bias)
            data[k+".VH"]=loc
            raw=f[block+".raw"]
            d=field(low[64:],f[block+".sel"])
            heat=((d.astype(float)-raw[:16].mean())/raw[:16].std()).reshape(len(ids),m,m)
            ext=local_options(values,heat,ix,delta,m,w,bias)
            for name,v in ext.items():
                data[k+"."+name]=np.stack([loc[:,0],v],axis=1)
            if k=="lo.8x0":
                np.testing.assert_array_equal(loc,truth[str(14*m)+"b12.VH.ix"])
    keys=["hi."+k for k in BLOCKS]+[x+"_"+y for x,y in design()]
    req=np.stack([src[k+".ix"] for k in keys],axis=1)
    feats=patches(towers[n],rows+h,req)
    for j,k in enumerate(keys):
        loc,_=predict(feats[:,j],src[k+".z"],src[k+".ix"],n,w,bias)
        data[k+".VH"]=loc
    np.testing.assert_array_equal(data["hi.8x0.VH"],truth[str(14*n)+"b12f.VH.ix"])
    if (m,n)==(20,56):
        np.testing.assert_array_equal(data["8x0_8x0.VH"],truth["shape50.VH.ix"])
    np.savez_compressed(OUT/(p+".npz"),**data)
    save(p+".json",dict(ids=ids,keys=list(data),first=14*m,last=14*n))
    return dict(product=p,n=len(ids),blocks=len(BLOCKS),views=len(keys),first=14*m,last=14*n,
                coords=len(ids)*len(data)*2,original_mismatches=0)


@torch.inference_mode()
def main():
    asset,job,ref,cache=parents()[:4]
    assert read(cache)["asset"]==asset and read(cache)["job"]==ref
    meta=read(job)
    m,n=meta["first"]//14,meta["last"]//14
    use=[n] if m==20 else [m,n]
    stats=[]
    with observe():
        prepare([14*k for k in use])
        tower=Small(asset)
        towers={k:Several(tower,14*k,(3,)) for k in use}
        for p in P:
            expired()
            stats.append(trial(job,ref,cache,p,towers))
            print(p,stats[-1],flush=True)
    table("checks.csv",stats)
    save("summary.json",dict(asset=asset,source=job,models=ref,cache=cache,first=m*14,last=n*14,
        coordinates=sum(v["coords"] for v in stats),mismatches=0,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        note="Fixed per-product VH. Counterfactual geometry only. No mask inputs. Eight-neighbor controls apply to first peak."))


if __name__=="__main__":
    main()
