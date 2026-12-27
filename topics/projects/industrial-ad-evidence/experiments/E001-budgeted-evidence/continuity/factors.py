"""Contrasts over the 16 query-reference cells, rows and columns AA AB BA BB."""
import numpy as np
from continuity.cross import PATHS


def weights():
    eye=np.eye(4)
    sign=np.array([1.,-1.,-1.,1.])
    z=np.ones(4)
    e=np.array([1.,1.,-1.,-1.])
    l=np.array([1.,-1.,1.,-1.])
    def diag(a):
        return np.diag(a)/2
    w=dict(
        observed=diag(2*(eye[0]-eye[1])),
        matched=diag(sign),
        late=diag(l),
        first=diag(e),
        query=np.outer(sign,z)/8,
        ref=np.outer(z,sign)/8,
        qlate_rfirst=np.outer(l,e)/8,
        qfirst_rlate=np.outer(e,l)/8,
        qfirst=np.outer(e,z)/8,
        qlate=np.outer(l,z)/8,
        match_first=np.outer(e,e)/8,
        match_late=np.outer(l,l)/8,
        match_both=np.outer(sign,sign)/8,
        reverse=diag(sign)[:,[0,2,1,3]])
    assert np.array_equal(w["observed"],w["matched"]+w["late"])
    # Expand indicator of matched assignments = (1+eE)(1+lL)/4.
    assert np.array_equal(w["matched"],w["query"]+w["ref"]+w["qfirst_rlate"]+w["qlate_rfirst"])
    for i,k in enumerate(PATHS):
        w["query_ref"+k]=np.outer(sign,eye[i])/2
        w["ref_query"+k]=np.outer(eye[i],sign)/2
    for mask in w.values():
        assert mask.sum()==0 and np.abs(mask).sum()==2
    return w


def summarize(stats,columns):
    data=np.array([[stats[q,r][k] for k in columns] for q in PATHS for r in PATHS])
    out={}
    for name,w in weights().items():
        out[name]=dict(zip(columns,w.flatten()@data,strict=True))
    return out


def exposure(rank,mode,truth,tiny,kept):
    # Report masks as diagnostics only. They never enter the choice of either layout.
    a,b=(kept[k] for k in "AB")
    for i in np.flatnonzero(tiny):
        ix=truth[i][0].astype(int)
        y,x=np.divmod(ix,1024)
        ids=(2*y+1)*28//2048*28+(2*x+1)*28//2048
        rr=np.argsort(rank[i])[ids]
        common=(a&b)[rr].mean()
        av=(a&~b)[rr].mean()
        bv=(b&~a)[rr].mean()
        typ=("shared" if common>=.5 else "one" if max(av,bv)>=.5 else
             "neither" if av+bv+common==0 else "mixed")
        yield i,dict(group=typ,A=av,B=bv,both=common,neither=1-av-bv-common)
