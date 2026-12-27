"""D66a. Capture only the early grid and the native peak labels for normal training workpieces."""
import numpy as np
from common import OUT,expired,parent_file,save,product_rows
from contrast.score import P
from scorecard import parents,read


def main():
    jobs=parents()
    prior=jobs[8]
    assert jobs[:8]==read(prior)["inputs"][9:]
    seen=set()
    for p in P:
        tr=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
        train=[x["id"] for x in tr]
        assert len(train)==16 and all(not x["label"] and x["official_pool"]=="train" for x in tr)
        groups=read(prior,p+".json")
        ids=train+[v["id"] for v in groups["ids"]]
        assert train==groups["train"] and len(set(ids))==len(ids) and seen.isdisjoint(ids)
        seen.update(ids)
        save(p+".json",groups)
        refs=[]
        for f,job in enumerate(jobs[:8]):
            expired()
            assert read(job)["fold"]==f
            meta=read(job,p+".json")
            assert meta["ids"][:len(ids)]==ids
            assert len(meta["rest"])==56 and len(meta["refs"])==8
            refs.extend(meta["refs"])
            assert not set(ids).intersection(meta["rest"]+meta["refs"])
            keep=np.r_[np.arange(len(ids)),np.arange(len(meta["ids"]),len(meta["ids"])+56)]
            with np.load(parent_file(job,p+".npz")) as a:
                raw=a["aligned"][keep].astype(float)
                ix=a["s784.b11.ix"][:16].astype(int)
            assert raw.shape==(len(keep),784) and ix.shape==(16,2)
            assert ix.min()>=0 and ix.max()<56*56 and np.isfinite(raw).all()
            peaks=ix//112*28+ix%56//2
            check=np.arange(784).reshape(28,28).repeat(2,0).repeat(2,1).ravel()
            assert np.array_equal(check[ix],peaks)
            np.savez_compressed(OUT/f"{p}-{f}.npz",raw=raw,peaks=peaks)
        assert len(set(refs))==64
    assert len(seen)==602
    save("summary.json",dict(inputs=jobs,source=prior,items=len(seen),training=96,folds=8))


if __name__=="__main__":
    main()
