"""R28. A balanced intervention on cells where A192 and J disagree. No label access."""
from __future__ import annotations
import hashlib
import numpy as np

MODES={"r28_nn":("near","near"),"r28_nf":("near","far"),
       "r28_fn":("far","near"),"r28_ff":("far","far"),
       "r28_top":("top","top"),"r28_blind":("blind","blind")}
ARMS=list(MODES)
PARENT="c18_p_j"
STATIC="c18_p_a"


def distance(center):
    cells=np.arange(576)
    return (cells%24-center%24)**2+(cells//24-center//24)**2


def bit(visual,side,i):
    assert len(visual)==64 and side in ("S","J") and i>=0
    token=f"42|R28|{visual}|{side}|{i}".encode("ascii")
    return hashlib.sha256(token).digest()[0]&1


def ordered(a,ids):
    return ids[np.lexsort((ids,-a[ids]))]


def pool(a,chosen,visual):
    assert a.shape==(576,) and a.dtype==np.float32 and np.isfinite(a).all()
    assert chosen.shape==(192,) and chosen.dtype==np.int64
    assert len(set(chosen))==192 and chosen.min()>=0 and chosen.max()<576
    assert len(visual)==64 and int(visual,16)>=0
    static=np.argsort(-a,kind="stable")[:192]
    assert chosen[0]==static[0]
    common=np.intersect1d(static,chosen)
    m=192-len(common)
    d=distance(int(chosen[0]))
    sides={};fixed=common
    meta={}
    for name,own,other in (("S",static,chosen),("J",chosen,static)):
        cells=ordered(a,np.setdiff1d(own,other))
        assert len(cells)==m
        if m%2 and name=="J":
            fixed=np.r_[fixed,cells[-1]]
        pair=cells[:2*(m//2)].reshape(-1,2)
        rank=np.arange(len(pair))
        near=d[pair].argmin(1)
        far=d[pair].argmax(1)
        blind=np.asarray([bit(visual,name,i) for i in rank],dtype=np.int64)
        sides[name]=dict(near=pair[rank,near],far=pair[rank,far],top=pair[:,0],blind=pair[rank,blind])
        meta[name]=dict(groups=len(pair),changed=int((near!=far).sum()),
                        near_top=int((near==0).sum()),far_top=int((far==0).sum()))
    return dict(static=static,chosen=chosen,visual=visual,common=common,fixed=fixed,
                m=m,d=d,sides=sides,meta=meta,a=a)


def pick(p,arm):
    left,right=MODES[arm]
    rows=np.concatenate((p["fixed"],p["sides"]["S"][left],p["sides"]["J"][right]))
    result=ordered(p["a"],rows)
    assert len(result)==len(set(result))==192 and result[0]==p["chosen"][0]
    assert len(np.intersect1d(result,p["chosen"]))==192-p["m"]//2
    assert len(np.intersect1d(result,p["static"]))==192-(p["m"]+1)//2
    return result


def describe(p,arm):
    left,right=MODES[arm]
    record=dict(m=p["m"],common=len(p["common"]),changed_vs_j=p["m"]//2,
                changed_vs_s=(p["m"]+1)//2)
    for side,mode in (("S",left),("J",right)):
        subset=p["sides"][side][mode]
        record[side]=dict(**p["meta"][side],squared_distance=int(p["d"][subset].sum()),
                          chosen_a=float(p["a"][subset].sum(dtype=np.float64)))
    return record
