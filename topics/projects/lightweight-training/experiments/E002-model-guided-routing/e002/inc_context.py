"""Additional controls for the 12+12 split of the high-deviation query budget."""
import torch
from .inc_rank import agree
from .signals import topk_stable,random_control


def context_rows(name, x, seed):
    order = topk_stable(agree(x), 24)
    core = order[:12]
    if name == "core12":
        return torch.tensor(sorted(core),device=x["z"].device)
    if name.startswith("rand12_"):
        tag=int(name.split("_")[1])
        if not 1<=tag<=4:
            raise ValueError("use the four prespecified replicates")
        extra=random_control(seed,"agree-12-seed-"+str(tag),576,core,12)
    elif name=="frame12":
        # Nearest unused physical cell to each of 3 x 4 grid centers.
        targets=[(4+8*i,3+6*j) for i in range(3) for j in range(4)]
        used=set(core)
        extra=[]
        for y,x0 in targets:
            def distance(c):
                a,b=divmod(c,24)
                return ((2*a+1-2*y)**2+(2*b+1-2*x0)**2,c)
            pick=min((c for c in range(576) if c not in used),key=distance)
            used.add(pick)
            extra.append(pick)
    else:
        raise ValueError(name)
    assert len(set(core+extra))==24
    return torch.tensor(sorted(core+extra),device=x["z"].device)

def route(arm,x,z,seed):
    from . import inc_routes as base
    mode,ref,*rest=arm.split(".")
    if not (mode.startswith("rand12_") or mode in ("frame12","core12")):
        return base.route(arm,x,z,seed)
    if rest or (ref not in ("pool","avg64") and (mode,ref)!=("core12","full")):
        raise ValueError("invalid context protocol")
    vi=context_rows(mode,x,seed)
    v=x["z"].index_select(0,vi)
    r,ri,meta=base.reference(ref,z,x["z"],vi)
    assert r.dtype==v.dtype==z.dtype==torch.bfloat16
    assert torch.isfinite(v).all() and torch.isfinite(r).all()
    assert bool((vi.diff()>0).all()) and bool((ri.diff()>0).all())
    return r,ri,v,vi,dict(query_mode=mode,query_cells=vi.tolist(),ref_mode=ref,ref_anchors=ri.tolist(),
                           reference=meta,expression=None,reference_stats=base.descriptor(r),query_stats=base.descriptor(v))


def main():
    # This CLI runs alone in a fresh worker. Keep inc_native's frozen cache/packing/dispatch code intact.
    import sys
    from . import inc_native
    args=inc_native.arguments()
    frozen=inc_native.routes
    inc_native.routes=sys.modules[__name__]
    try:
        inc_native.run(args)
    finally:
        inc_native.routes=frozen


if __name__=="__main__":
    main()
