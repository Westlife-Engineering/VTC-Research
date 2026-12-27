"""D73b. Restore missing B3 and B11 neighborhoods in all original 672 folds."""
import numpy as np
import torch
from common import OUT,expired,parent_file,save
from contrast.score import P
from nativerange.dense import encode
from reexpand.dense import head
from reexpand.exit_depth import collect,DEPTHS
from reexpand.folds import data,observe
from fastpixels import prepare
from scorecard import parents,read,table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from subpatch.online import grid


def replay(p,base,info,t,prog,tab):
    rows,h,rest,refs=data(info["pool"],p,0)
    n=len(rows+h)
    members=refs+rest
    meta=read(base,p+".json")
    assert meta==dict(ids=[r["id"] for r in rows+h],members=[r["id"] for r in members])
    model=head(info["fit"],p)
    cache=encode(t,prog,rows+h+members)
    records=[];saved={}
    with np.load(parent_file(base,p+".npz")) as f:
        for fold in range(8):
            expired()
            a=n+fold*8
            bank=PeakBank(torch.stack([cache[j][-1] for j in range(a,a+8)]),672)
            out=[observe(cache[j][-1],cache[j][0],bank,tab) for j in range(n+64) if not a<=j<a+8]
            attrs=collect(out,48,model)
            prefix=f"f{fold}.s672.b11."
            checks=0
            for key,v in attrs.items():
                if fold==0 or key in ("s","ix","point"):
                    np.testing.assert_array_equal(v,f[prefix+key])
                    checks+=v.size
                if key in ("near","third"):
                    saved[prefix+key]=v
            records.append(dict(product=p,fold=fold,rows=len(out),checks=checks))
    print(p,n+56,flush=True)
    np.savez_compressed(OUT/(p+".npz"),**saved)
    save(p+".json",meta)
    return records


@torch.inference_mode()
def main():
    base,fit=parents()[:2]
    info=read(base)
    assert info["side"]==672 and not info["probe"] and DEPTHS[-1]==11
    assert read(fit)["native"]==base
    prepare(672)
    tower=Small(info["assets"])
    prog=Several(tower,672,(3,)+DEPTHS)
    tab=grid(672)
    results=[v for p in P for v in replay(p,base,info,tower,prog,tab)]
    table("replay.csv",results)
    save("summary.json",dict(inputs=parents(),base=base,jobs=info["sources"],checks=sum(v["checks"] for v in results),
         n=sum(v["rows"] for v in results),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
