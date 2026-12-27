"""C17a. Block-3 features for fixed views and the already acquired high view."""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,save,expired,parent_file
from scorecard import read,parents
from fastpixels import prepare,device_rgb
from evidence.verify import groups
from roles.data import load_rgb
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.check_peaks import Several
from smalltower.service import upload
from timing import observe
from subpatch.transfer import fetch
from subpatch.online import DELTA
from semanticpair.score_box import P

VIEWS={588:("588b12","588b12f"),784:("784b12f","shape50")}


def sites(pair,n):
    """First, original second, and two sets of 8 directions. Pad missing cells with first."""
    a,b=pair.T
    d=DELTA[np.any(DELTA,axis=1)]
    steps=np.vstack((d,d*round(n/20)))
    y,x=np.divmod(a,n)
    r=y[:,None]+steps[:,0]
    c=x[:,None]+steps[:,1]
    ok=(r>=0)&(r<n)&(c>=0)&(c<n)
    return np.column_stack((a,b,np.where(ok,r*n+c,a[:,None])))


@torch.inference_mode()
def main():
    asset,old,pixels=parents()[:3]
    cfg=read(old)
    total=0
    with observe():
        prepare(tuple(VIEWS))
        model=Small(asset)
        for side,views in VIEWS.items():
            assert read(pixels)["different"][str(side)]["gpu"]==0
            n=side//14
            perm=raster(torch.arange(n*n,device="cuda"),n)
            prog=Several(model,side,(3,))
            for p in P:
                rows,h,_,_=groups(p)
                dev=rows[16:]
                ids=[r["id"] for r in rows+h]
                prev=cfg["index"][p]
                assert read(prev)["ids"]==ids==read(cfg["fixed"],p+".json")["ids"]
                with np.load(parent_file(cfg["fixed"],p+".npz")) as f:
                    cells=np.stack([sites(fetch(f,k,n)[16:len(rows)],n) for k in views],axis=1)
                ix=perm[torch.tensor(cells,device="cuda")]
                values=[]
                for j,r in enumerate(dev):
                    expired()
                    x,=upload(prog,device_rgb(load_rgb(r)))
                    z=F.normalize(x.float().view(-1,384),dim=-1)
                    values.append(z[ix[j]].half().cpu().numpy())
                vals=np.stack(values)
                assert vals.shape==(len(dev),2,18,384) and np.isfinite(vals).all()
                with np.load(parent_file(prev,p+".npz")) as f:
                    for k,v in enumerate(views):
                        assert np.array_equal(vals[:,k,:2],f[v+".features"][16:len(rows),:,:384])
                np.savez(OUT/f"{p}.{side}.npz",ids=ids[16:len(rows)],views=views,cells=cells,values=vals)
                total+=len(dev)
                print(side,p,total,flush=True)
            del prog
    assert total==1012
    save("summary.json",dict(asset=asset,job=old,pixels=pixels,n=total,views=VIEWS,slots=18))
if __name__=="__main__":
    main()
