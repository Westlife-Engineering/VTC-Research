"""U2. Cross normal vector source and M-RoPE coordinates without moving inspection tokens."""
from __future__ import annotations

from .paired_reference import slots as paired

CROSS = {"cross_match_grid": ("match","grid"), "cross_grid_match": ("grid","match"),
         "cross_match_shuffle": ("match","match")}
NAMES = ("ref_pool","ref_grid","ref_match","ref_aligned","ref_ring",*CROSS)


def slots(routes, name, k, c):
    if k!=16 or c["action"]!="eval" or name not in CROSS:
        raise ValueError("U2 is evaluation only at 16 inspection tokens")
    values, anchors = CROSS[name]
    src, query = paired(routes,"ref_"+values,k,c['ref_k'])
    dest = src if values==anchors else paired(routes,"ref_"+anchors,k,c['ref_k'])[0]
    perm = list(range(16))
    if name=="cross_match_shuffle":
        perm = perm[8:]+perm[:8]
    # Keep the raster order within the selected sets. The crossed combinations use
    # the same vector sequence as a parent and position sequence as the other.
    meta = dict(name=name,k=16,hw=[16,16],diagnostic=True,values=values,anchors=anchors,
                permutation=perm,source_idx=src["idx"].tolist())
    return [dict(z=src["z"][perm],idx=dest["idx"],
                 sources=[src["sources"][j] for j in perm],meta=meta),query]
