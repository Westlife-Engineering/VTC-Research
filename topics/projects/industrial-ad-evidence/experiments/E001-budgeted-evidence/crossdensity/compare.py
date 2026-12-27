"""NI01. Two images, two orders, first-step contrasts. No downstream generation."""
import numpy as np


def measure(views,outputs,tokens):
    margins=np.empty((2,2))
    valid=np.zeros((2,2),bool)
    hit=valid.copy()
    strict=valid.copy()
    for j,t in enumerate(views):
        assert len(t["options"])==4
        ix=["ABCD".index(x) for x in t["targets"]]
        for i,r in enumerate(outputs):
            gold,alt=ix[i],ix[1-i]
            a=np.asarray(r["scores"][j][:4],dtype=float)
            assert np.isfinite(a).all()
            margins[i,j]=a[gold]-a[alt]
            valid[i,j]=r["top"][j] in tokens[:4]
            hit[i,j]=r["top"][j]==tokens[gold]
            strict[i,j]=a[gold]>np.delete(a,gold).max()
    signed=margins.mean(0)
    return dict(evidence=signed.mean(),first_order=signed[0],swap_order=signed[1],abs_d=np.abs(signed).mean(),
                bias=np.abs(margins[0]-margins[1]).mean()*.5,mass=np.mean([r["mass"] for r in outputs]),
                sepboth=int(signed.min()>0),positive=int(signed.mean()>0),ties=int((signed==0).sum()),
                robust=int(margins.min()>0),valid=int(valid.sum()),strict=int(strict.sum()),
                hits=int(hit.sum()),four=int(hit.all()))
