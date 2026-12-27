"""N01c. Keep the same rank maps, changing only summation order or rank ties."""
import numpy as np
from scipy.stats import rankdata
from concordance.evaluate import evaluate,select
from concordance.rank import transform


def build(a,b,alt,k):
    u,_=transform(a)
    v,_=transform(b)
    n=b.shape[1]
    out={"b20":select(b,k)}
    for kind in ("average","ordinal"):
        if kind=="ordinal":
            u,v=(-np.log(rankdata(-x,axis=1,method=kind)/n) for x in (a,b))
        for key,x in [("rank",np.minimum(u,v)),("self",v),("rot",np.minimum(u,v[:,::-1]))]:
            ix,z=select(x,k)
            exact=np.take_along_axis(x,ix,axis=1).mean(1)
            assert abs(exact-z).max()<1e-12
            if key=="self" and kind=="ordinal":
                assert len(np.unique(exact))==1
            out[key+"_"+kind+"_partition"]=ix,z
            out[key+"_"+kind+"_sorted"]=ix,exact
    return out


if __name__=="__main__":
    evaluate(build)
