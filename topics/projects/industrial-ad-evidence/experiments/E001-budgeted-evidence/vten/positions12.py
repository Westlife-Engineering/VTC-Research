"""V12c. Equally average six offsets before any clipping. Still no mask access."""
import numpy as np
from common import OUT,parent_file,save,sha
from crossdata.records import CATS,LOCK,V03,samples
from mapfusion.subpixel import SUB,move
from scorecard import parents,read,table
from subpatch.features import quantize


def main():
    source,old,ref,man,*taps = parents()[:6]
    cfg = read(source)
    assert man==V03 and read(old)["source"]==ref
    with np.load(parent_file(source,"readout.npz")) as w:
        weight,bias = w["weight"],w["bias"]
    assert cfg["weights"]==sha(weight.tobytes()) and cfg["bias"]==sha(bias.tobytes())
    assert weight.shape==(6,384,4) and bias.shape==(6,4)
    stats = []
    for job,(low,high) in zip(taps,read(old)["scales"],strict=True):
        tap = read(job)
        assert tap["models"]==source and tap["prior"]==ref and tap["side"]==low
        for p in CATS:
            _,rows = samples(p)
            record = read(job,p+".json")
            assert record["ids"]==[r["id"] for r in rows]
            with np.load(parent_file(job,p+".npz")) as x:
                sites,values = x["sites"],x["values"]
            assert sha(values.tobytes())==record["features"] and values.dtype==np.float16
            feat = values.reshape(-1,384).astype(float)
            heads = np.stack([feat@w+b for w,b in zip(weight,bias,strict=True)])
            mean = heads.mean(0).reshape(-1,2,4)
            assert np.isfinite(mean).all()
            n = low//14
            a,b = quantize(mean[:,:,:2]),quantize(mean[:,:,2:])
            with np.load(parent_file(old,f"{p}.{low}.npz")) as prev:
                assert np.array_equal(move(sites,n,np.zeros_like(a)),prev["zero"])
                ix = dict(zero=prev["zero"],median=prev["median"],linear=move(sites,n,a),
                          away=move(sites,n,-a),scramble=move(sites,n,b))
            np.savez_compressed(OUT/f"{p}.{low}.npz",**ix,mean=mean)
            for k,u,d in (("linear",a,mean[:,:,:2]),("scramble",b,mean[:,:,2:])):
                stats.append(dict(product=p,side=low,model=k,peaks=u[16:].size//2,
                    zero=(np.abs(u[16:]).sum(-1)==0).sum(),edge=(np.abs(d[16:])>=.5).any(-1).sum(),
                    mean_patch=np.linalg.norm(u[16:]/SUB,axis=2).mean()))
    table("V12-motion.csv",stats)
    save("summary.json",dict(source=ref,controls=old,weights=source,taps=taps,manifest=LOCK,
           scales=read(old)["scales"],sub=SUB,keys=list(ix),rule="all six continuous outputs, then one quantize"))


if __name__=="__main__":
    main()
