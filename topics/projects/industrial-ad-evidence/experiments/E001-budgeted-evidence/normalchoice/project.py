"""DINO31a. Only immutable trainfit summaries and positions are exported."""
import numpy as np
from common import OUT,PRODUCTS,EXPAND,parent_file,save,sha,expired
from scorecard import read,parents
P=PRODUCTS+EXPAND
SIDES=(280,392,588,784)
BLOCKS=tuple(f"{m}x{j}" for m in (8,32,64) for j in range(64//m))

def index(p):
    return sha(("DINO31/1/"+p).encode())[:12]

def load(views,p):
    data={}
    info=None
    for v in views:
        expired()
        meta=read(v)
        job=meta["source"]
        f=read(job)
        assert f["first"]==meta["first"] and f["last"]==meta["last"]
        assert not meta["mismatches"]
        a=read(job,p+".json")
        assert a["ids"]==read(v,p+".json")["ids"]
        if info is None:
            info=a
        else:
            assert (a["ids"],a["refs"])==(info["ids"],info["refs"])
        with np.load(parent_file(v,p+".npz")) as vh, np.load(parent_file(job,p+".npz")) as maps:
            for key,s in (("lo",f["first"]),("hi",f["last"])):
                n=s//14
                for b in BLOCKS:
                    root=key+"."+b+"."
                    code=str(s)+"."+b+"."
                    z=maps[root+"score"][:16]
                    assert z.shape==(16,) and abs(z.mean())<1e-8 and abs(z.std()-1)<1e-8
                    data[code+"score"]=z.copy()
                    peak=maps[root+"ix"][:16]
                    assert peak.shape==(16,2)
                    for typ,x,scale in (("median",maps[root+"center"][:16],15),
                                         ("VH",vh[root+"VH"][:16],15),("raw",peak,1)):
                        y,c=np.divmod(x,n*scale)
                        assert x.shape==peak.shape and np.all((x>=0)&(x<(n*scale)**2))
                        assert np.array_equal((y//scale)*n+c//scale,peak)
                        data[code+typ]=(np.stack([y,c],-1)+.5)*(1024/(n*scale))
                with np.load(parent_file(f["low" if key=="lo" else "high"],p+".npz")) as raw:
                    for b in BLOCKS:
                        y=raw["block"+b.replace("x",".")+".raw"][:16]
                        np.testing.assert_allclose((y-y.mean())/y.std(),data[str(s)+"."+b+".score"],atol=1e-8)
                        data[str(s)+"."+b+".dist"]=y.copy()
    assert len(data)==len(SIDES)*len(BLOCKS)*5
    path=OUT/(index(p)+".npz")
    np.savez(path,**data)
    return sha(path.read_bytes())

def main():
    jobs=parents()
    assert [(read(j)["first"],read(j)["last"]) for j in jobs]==[(280,784),(392,588)]
    fingerprints={index(p):load(jobs,p) for p in P}
    save("summary.json",dict(sources=jobs,anon=fingerprints,blocks=BLOCKS,sides=SIDES,n=16,
        role="T16 only. VH head fixed by source, LOO synthetic from other five products."))
if __name__=="__main__":
    main()
