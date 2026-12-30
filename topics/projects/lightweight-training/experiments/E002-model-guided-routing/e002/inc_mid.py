"""T2. One-pass reference footprints at costs close to T1's observed two-pass averages."""
import sys
import torch
from . import inc_routes as base
from .signals import pool_reference

CANDIDATES=("q16.avg196","q16.raw196","late24.avg225","late24.raw225","q16.avg144","late24.avg144")


def partition(z,n):
    if 24%n==0:
        return pool_reference(z,(24,24),n,n)
    # pool_reference uses a rectangular index and only supports equal-sized bins.
    edges=[24*i//n for i in range(n+1)]
    groups=[[y*24+x for y in range(edges[r],edges[r+1]) for x in range(edges[c],edges[c+1])]
            for r in range(n) for c in range(n)]
    assert sorted(j for group in groups for j in group)==list(range(576))
    sizes=torch.tensor([len(group) for group in groups],device=z.device)
    width=max(map(len,groups))
    neighbors=torch.tensor([group+[0]*(width-len(group)) for group in groups],device=z.device)
    use=torch.arange(width,device=z.device)<sizes[:,None]
    pooled=(z[neighbors].float().masked_fill(~use[:,:,None],0.).sum(1)/sizes[:,None]).to(z.dtype)
    return pooled,neighbors[:,0]


def route(arm,x,z,seed):
    if arm not in CANDIDATES:
        return base.route(arm,x,z,seed)
    name,style=arm.split(".")
    n={144:12,196:14,225:15}[int(style[3:])]
    v=base.select(name,x,seed)
    query=x["z"].index_select(0,v)
    pooled,idx=partition(z,n)
    lens=[24*(i+1)//n-24*i//n for i in range(n)]
    sizes=[a*b for a in lens for b in lens]
    assert sum(sizes)==576 and len(sizes)==idx.numel()==n*n
    r=z[idx] if style.startswith("raw") else pooled
    assert int(idx.min())==0 and int(idx.max())<576 and bool((idx.diff()>0).all())
    assert torch.isfinite(r).all() and torch.isfinite(query).all()
    assert r.dtype==query.dtype==torch.bfloat16
    return r,idx,query,v,dict(query_mode=name,query_cells=v.tolist(),ref_mode=style,ref_anchors=idx.tolist(),
        reference=dict(source=style[:3],axis_segments=lens,area_histogram={str(i):sizes.count(i) for i in set(sizes)}),
        expression=None,reference_stats=base.descriptor(r),query_stats=base.descriptor(query))


def main():
    from . import inc_native
    old=inc_native.routes
    inc_native.routes=sys.modules[__name__]
    try:
        inc_native.run(inc_native.arguments())
    finally:
        inc_native.routes=old


if __name__=="__main__":
    main()
