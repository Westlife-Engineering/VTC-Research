"""Post hoc score of the two radial controls using the same rank law."""
import numpy as np
import pandas as pd
from common import OUT,parent_file,save,expired
from contrast.score import P
from learnallocation.score import files
from peakbudget.controlscore import one
from scorecard import parents,read


def main():
    model,source,previous,before,extra,original,early=parents()
    checked=0
    rows=[]
    for p in P:
        for f in range(8):
            expired()
            data=files(source,p,f)
            ids=read(early,p+".json")
            assert len(ids["train"])==16 and len(ids["ids"])==len(data["tiny"])
            for other in (model,extra,original):
                path=f"{p}-{f}"+(".predict" if other==original else "")+".npz"
                with np.load(parent_file(other,path)) as pack:
                    score=pack["scores"]
                    assert len(score)==16+len(data["tiny"])+56
                    derived=np.partition(score[:16],11,axis=0)[11]
                    np.testing.assert_array_equal(derived,pack["cuts"])
                for j in (0,1):
                    name=f"{p}-{f}.mean.{j}.npz"
                    with np.load(parent_file(other,name)) as locked:
                        ix=locked["ix"]
                        v=np.r_[score[:16],score[16+ix],score[-56:]]
                        np.testing.assert_array_equal((v[:16,None,:]>=v[None,:,:]).sum(0)<5,locked["online"])
                        if other==original:
                            count=(v[:16,None,4]>=v[None,:,4]).sum(0)
                            np.testing.assert_array_equal(count<4,locked["high4"])
                        if other==model:
                            with np.load(parent_file(before,name)) as former:
                                np.testing.assert_array_equal(locked["quota"],former["quota"])
                        checked+=1
            for h in (0,1):
                with np.load(parent_file(model,f"{p}-{f}.mean.{h}.npz")) as z:
                    for mode in ("quota","online"):
                        vals=one(data,z["ix"],z[mode][16:])
                        for j,k in enumerate(read(model)["names"]):
                            rows.append(dict(mode=mode,arm=k,fold=f,product=p,
                                         **{a:v[:,j].sum() for a,v in vals.items() if a!="changed"}))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"radial-by.csv",index=False)
    avg=df.drop(columns=["product","fold"]).groupby(["mode","arm"]).sum()/8
    avg["d"]/=12
    avg.reset_index().to_csv(OUT/"radial.csv",index=False)
    save("summary.json",dict(inputs=parents(),arms=len(avg),checks=checked))


if __name__=="__main__":
    main()
