"""D60a1. Fixed T16 templates. No masks or outcomes involved in selection."""
import numpy as np
from common import OUT,expired,parent_file,save
from crossdata.records import CATS,LOCK,V03,samples
from scorecard import parents,read,table
from shiftlight.plan import regular

SIZES=(98,392)


def normalize(x):
    q1,m,q3=np.percentile(x,[25,50,75],axis=1,keepdims=True)
    assert (q3>q1).all()
    return (x-m)/(q3-q1)


def rank(x):
    return np.argsort(np.argsort(-x,axis=1,kind="stable"),axis=1).astype(np.uint16)


def make(x,p):
    data=normalize(x)
    origin=np.median(x[:16],axis=0)
    normal=np.median(data[:16],axis=0)
    shuffled=np.random.default_rng([60,CATS.index(p)]).permutation(784)
    out={"original":x,"norm":data,"raw":x-origin,"subtract":data-normal,
         "add":data+normal,"offset":data-np.roll(normal.reshape(28,28),(14,14),axis=(0,1)).ravel(),
         "shuffle":data-normal[shuffled]}
    np.testing.assert_array_equal(rank(out["norm"]),rank(x))
    return normal,out


def trainfit(x,p):
    # A held-in T16 self-template can alter the spread of training scores.
    # Supply a cross-fit version for later diagnostic replay only.
    z=normalize(x[:16])
    return np.stack([z[i]-np.median(np.delete(z,i,axis=0),axis=0) for i in range(16)])


def diag(ranks,reg):
    t=ranks[16:]
    keep=t[reg]
    repeated=np.zeros_like(t)
    for j in range(len(t)):
        other=(reg==reg[j])&(np.arange(len(t))!=j)
        assert other.sum() in (5,6)
        repeated[j]=np.argsort(np.argsort(np.median(t[other],axis=0),kind="stable"),kind="stable")
    return np.r_[ranks[:16],keep],np.r_[ranks[:16],repeated]


def product(p,job):
    refs,rows=samples(p)
    meta=read(job,p+".json")
    assert meta["ids"]==[r["id"] for r in rows] and meta["refs"]==[r["id"] for r in refs]
    with np.load(parent_file(job,p+".npz")) as f:
        np.testing.assert_array_equal(regular(rows),f["reg"])
        x=f["b3"].astype(float)
        assert x.shape==(len(rows),784) and np.isfinite(x).all()
        template,fields=make(x,p)
        ranks={k:rank(v) for k,v in fields.items()}
        for k in ("original","subtract"):
            ranks[k+"_lock"],ranks[k+"_cross"]=diag(ranks[k],f["reg"][16:]-16)
        for k in SIZES:
            for name,arm in (("original","live"),("original_lock","locked")):
                np.testing.assert_array_equal(np.argsort(ranks[name],axis=1)[:,:k],f[arm+str(k)+".cells"])
    for v in ranks.values():
        assert (np.sort(v,axis=1)==np.arange(784)).all()
    np.savez_compressed(OUT/(p+".npz"),**ranks,template=template,loo=rank(trainfit(x,p)))
    save(p+".json",meta)
    return dict(product=p,arms=len(ranks),items=len(rows),checks=len(rows)*4,
                med_template=float(np.median(template)),sd_template=float(template.std()))


def main():
    manifest,job=parents()[:2]
    assert manifest==V03 and read(job)["manifest"]==LOCK
    by=[]
    for p in CATS:
        expired()
        by.append(product(p,job))
    table("by.csv",by)
    save("summary.json",dict(manifest=LOCK,source=job,sizes=SIZES,products=by,
         use="16 normals, no labels. Lock and cross use other lighting for diagnostics only."))
if __name__=="__main__":
    main()
