"""L15. Product-local readouts and gates. No thresholds inferred from dev."""
import numpy as np

FIXED=("stop","local","full")
POLICIES=("risk","border","spread")


def decide(mode,r,u,c):
    q1,q2,q3,maximum=c["risk"]
    if mode in FIXED:
        return FIXED.index(mode)
    if mode=="risk":
        return 0 if r<=q3 else 1 if r<=maximum else 2
    if mode=="border":
        return 0 if r<=q1 or r>maximum else 1 if r<=q3 else 2
    if mode=="spread":
        return 2 if u>c["outside"] else 0 if r<=q2 else 1
    raise ValueError(mode)


def scales(scores,outside):
    q=np.percentile(scores[:16],[25,50,75,100],axis=0)
    assert (q[2]>q[0]).all()
    return dict(risk=q[:,0].tolist(),outside=float(np.percentile(outside[:16],75)),
                offsets=q[3].tolist(),steps=(q[2]-q[0]).tolist())


def allocate(scores,outside,cfg):
    result={}
    for name in FIXED+POLICIES:
        result[name]=np.array([decide(name,r,u,cfg) for r,u in zip(scores[:,0],outside,strict=True)])
    return result


def shuffle(a,m,seed):
    rng=np.random.default_rng(seed)
    out=a.copy()
    for sl in (slice(0,16),slice(16,m),slice(m,None)):
        out[sl]=rng.permutation(a[sl])
    return out
