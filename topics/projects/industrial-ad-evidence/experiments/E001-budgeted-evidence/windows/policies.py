"""L02. Counterfactual routing on a complete, same-input feature path."""
import numpy as np
from common import sha
from vision.analyze import reduce


def scaling(full):
    q=np.percentile(reduce(full[:16],2),[25,50,75])
    assert q[2]>q[0]
    return [float(q[1]),float(q[2]-q[0])]


def normalize(x):
    loc,span=scaling(x)
    return (x.astype(float)-loc)/span


def routes(rows,order,seeds=4):
    n=len(rows)
    assert order.shape==(n,36)
    y,x=np.indices((6,6))
    middle=np.argsort(((y-2.5)**2+(x-2.5)**2).ravel(),kind="stable")
    out={"heat":order,"middle":np.broadcast_to(middle,order.shape)}
    for s in range(seeds):
        def seed(r):
            return int(sha(f"L02/{s}/{r['id']}".encode())[:16],16)
        out[f"random{s}"]=np.stack([np.random.default_rng(seed(r)).permutation(36) for r in rows])
        swap=np.empty(n,dtype=int)
        for role in ("trainfit","dev","hidden"):
            ii=[i for i,r in enumerate(rows) if r["role"]==role]
            assert len(ii)>=2
            ii=sorted(ii,key=lambda i:seed(rows[i]))
            swap[ii]=np.roll(ii,1)
        assert np.all(swap!=np.arange(n)) and sorted(swap)==list(range(n))
        out[f"swap{s}"]=order[swap]
    return out


def selected(order,cells,m):
    chosen=np.zeros((len(order),576),dtype=bool)
    chosen[np.arange(len(order))[:,None,None],cells[order[:,:m]]]=True
    assert np.all(chosen.sum(1)==m*16)
    return chosen


def policies(rows,order,cells,full):
    for k,x in full.items():
        yield f"fixed.{k}",x
    z={k:normalize(x) for k,x in full.items() if k!=24}
    for name,ranking in routes(rows,order).items():
        for m in (1,4,9,18):
            if m!=9 and name not in ("heat","middle","random0","swap0"):
                continue
            pick=selected(ranking,cells,m)
            if name=="heat":
                yield f"{name}.{m}.16.only",np.where(pick,full[16],-np.inf)
            for depth in (20,23):
                head=f"{name}.{m}.{depth}"
                yield head+".mix",np.where(pick,z[depth],z[16])
                if name=="heat":
                    yield head+".raw",np.where(pick,full[depth],full[16])
                    yield head+".only",np.where(pick,full[depth],-np.inf)
