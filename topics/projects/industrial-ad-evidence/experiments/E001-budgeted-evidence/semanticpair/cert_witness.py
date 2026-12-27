"""C15d. Verify selected rows and zero mass on every omitted small-grid query."""
from collections import Counter
import numpy as np
import torch
from common import expired,save
from fastpixels import prepare,device_rgb
from smalltower.stream import Program
from smalltower.service import upload
from smalltower.peaks import PeakBank
from smalltower.encoder import Small
from roles.data import load_rgb
from timing import observe
from scorecard import read,parents,table
from semanticpair.cert_plan import P,original
from semanticpair.cert_runtime import run,query
from semanticpair.cert import readout,MARGIN


@torch.inference_mode()
def main():
    asset,source=parents()[:2]
    ds=read(read(source)["curve"])
    checks=[];shapes=Counter()
    with observe():
        tower=Small(asset)
        prepare((336,))
        prog=Program(tower,336)
        for p in P:
            rows,refs,x,_,_=original(ds,p,336)
            def feature(row):
                return upload(prog,device_rgb(load_rgb(row))).clone()
            bank=PeakBank(torch.stack([feature(v) for v in refs]),336,tile=4)
            cut=max(query(d)["score"] for d in x[:16])
            for i,r in enumerate(rows):
                expired()
                f=feature(r)
                old=x[i]
                peak=query(old)
                for method in ("exact.median","alarm.median","exact.p25","alarm.p25","exact.pair"):
                    z,b,d,u=run(bank,f,method,cut)
                    shapes.update(b)
                    assert 128 not in b
                    mask=np.isfinite(d)
                    assert mask.sum()==sum(b)
                    assert np.array_equal(d[mask],old[mask]) and (u>=old).all()
                    max_omitted=float(u[~mask].max()) if not mask.all() else -1.
                    second=float(old.ravel()[peak["positions"][1]])
                    assert max_omitted<second
                    if "rect" in z:
                        mode=method.split(".")[1]
                        assert z==readout(old,mode,None)
                        mass=lambda m:np.maximum(m.astype(float)-z["tau"],0.)**2
                        assert max_omitted<z["tau"] and np.array_equal(mass(d),mass(old))
                        if mode=="median":
                            assert max_omitted<float(np.sort(old.ravel())[287])
                    else:
                        assert z==peak and (method=="exact.pair" or peak["score"]<=cut)
                    checks.append(dict(product=p,id=r["id"],role=r["role"],arm=method,work=sum(b),
                           all=int(mask.all()),with_rect=int("rect" in z),gap=float(np.max(old-u+MARGIN)),
                           max_omitted=max_omitted,second=second,baseline=z.get("tau","")))
            print(p,len(checks),flush=True)
    assert len(checks)==602*5
    table("checks.csv",checks)
    save("summary.json",dict(source=source,n=602,checks=len(checks),shapes=dict(shapes),
        margin=MARGIN,max_gap=max(e["gap"] for e in checks),full=sum(e["all"] for e in checks),
        windows=sum(e["with_rect"] for e in checks),verified=sum(e["work"] for e in checks)))
if __name__=="__main__":
    main()
