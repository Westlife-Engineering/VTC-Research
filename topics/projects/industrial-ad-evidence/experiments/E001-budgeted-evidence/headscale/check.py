"""D73a: re-estimate former D26 heads and reproduce all service decisions before refitting."""
import numpy as np
from common import save,expired,parent_file
from contrast.score import P
from headscale.commonfit import olddata,train,real,features,predict,headpos
from headscale.extract import MAIN,PATHS
from reexpand.dense import head
from scorecard import parents,read,table


def main():
    fit,full,native,gold=parents()[:4]
    historical=olddata(fit)
    checks=[]
    for p in P:
        expired()
        model=train(historical,p,"old")
        for a,b in zip(model[:2],head(fit,p),strict=True):
            np.testing.assert_allclose(a,b,atol=1.e-11,rtol=0)
        old=read(read(fit)["index"][p])
        meta=read(full,p+".json")
        assert old["ids"]==meta["ids"] and old["refs"]==meta["refs"]
        assert set(old["bases"]).isdisjoint(meta["refs"]+meta["ids"])
        for k in MAIN:
            *items,point=real(k,full,native,p)
            n=PATHS[k].side//14
            centers=headpos(items[1],n,predict(features(items),model,"VH"))
            np.testing.assert_array_equal(centers,point)
            with np.load(parent_file(gold,p+".npz")) as f:
                arm={"N672":"native672","N784":"native784","M392":"M392"}[k]
                q=read(gold)["arms"].index(arm)
                l=len(f["normal"])
                np.testing.assert_array_equal(f["scores"][0,q],np.r_[items[0][16:16+l],items[0][-56:]])
            checks.append(dict(product=p,path=k,n=len(centers),peaks=point.size,
                         train=model[-1],base_donor_overlap=len(set(old["bases"])&set(meta["rest"])),
                         bases=16,side=PATHS[k].side))
    table("regression.csv",checks)
    save("summary.json",dict(inputs=parents(),positions=sum(v["peaks"] for v in checks),exact=True))


if __name__=="__main__":
    main()
