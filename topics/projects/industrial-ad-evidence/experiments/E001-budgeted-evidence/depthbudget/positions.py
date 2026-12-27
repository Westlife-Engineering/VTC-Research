"""D36b. All shallow exits get the same 406-input displacement head as the deep exit."""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from fastpixels import prepare,device_rgb
from evidence.verify import groups
from scorecard import read,parents
from subpatch.online import neighborhoods
from subpatch.features import quantize
from smalltower.check_peaks import Several
from smalltower.encoder import Small,TAPS
from smalltower.score import load,SUPPORT
from smalltower.peaks import raster
from smalltower.service import upload
from mapfusion.subpixel import move
from phasegrid.score import split
from roles.data import load_rgb
from timing import observe
from semanticpair.review_local import joined
from contrast.score import P

DEPTHS={336:(12,),504:(11,12),588:(6,9,11,12),672:(11,12),784:(6,9,11,12)}


def keys(side):
    return ("g2","far32") if side>=588 else ("g2",)


@torch.inference_mode()
def main():
    asset,prior=parents()[:2]
    cfg=read(prior)
    job=cfg["job"]
    ref=read(job)
    curve=read(cfg["curve"])["index"]
    total=0;matches=0
    with observe():
        prepare(tuple(DEPTHS))
        model=Small(asset)
        for side,depths in DEPTHS.items():
            n=side//14
            tab=neighborhoods(n)
            perm=raster(torch.arange(n*n,device="cuda"),n)
            prog=Several(model,side,(3,))
            for p in P:
                expired()
                rows=groups(p)[0]
                sl=slice(16,len(rows))
                tags=[f"{side}.{k}.{d}" for k in keys(side) for d in depths]
                with np.load(parent_file(prior,p+".npz")) as src:
                    ids=src["ids"].tolist()
                    assert ids==[r["id"] for r in rows]
                    ix=np.stack([src[k+".ix"][sl] for k in tags],axis=1)
                    stats=[(src[k+".raw"][:16].mean(),src[k+".raw"][:16].std()) for k in tags]
                loc=perm[torch.tensor(ix,device="cuda")]
                values=[]
                for i,r in enumerate(rows[16:]):
                    expired()
                    f,=upload(prog,device_rgb(load_rgb(r)))
                    q=F.normalize(f.float().view(-1,384),dim=-1)
                    values.append(q[loc[i]].half().cpu().numpy())
                field=load(curve[p][str(side)],"half",side)[sl,:,SUPPORT.index("global")]
                result=dict(ids=ids[16:],features=np.stack(values),tags=tags)
                with np.load(parent_file(ref["fit"],p+".models.npz")) as params, \
                     np.load(parent_file(job,p+".loc.npz")) as old:
                    for j,tag in enumerate(tags):
                        _,key,d=tag.split(".")
                        mu,sd=stats[j]
                        z=(split(field[:,TAPS.index(int(d))],side).astype(float)-mu)/sd
                        v=z[np.arange(len(z))[:,None,None],tab[ix[:,j]]]
                        feat=joined(result["features"][:,j].reshape(-1,384),v)
                        pos=move(ix[:,j],n,quantize((feat@params["VH.weight"]+params["VH.bias"]).reshape(-1,2,2)))
                        if d=="12":
                            base=str(side)+"b12"+("f" if key=="far32" else "")
                            np.testing.assert_array_equal(pos,old[base+".VH.ix"][sl])
                            matches+=len(pos)
                        result[tag]=pos
                        total+=len(pos)
                np.savez(OUT/f"{p}.{side}.npz",**result)
                print(side,p,total,flush=True)
            del prog
    assert matches==8*506
    save("summary.json",dict(asset=asset,job=job,source=prior,n=total,old=matches,depths=DEPTHS))
if __name__=="__main__":
    main()
