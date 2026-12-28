"""K7b. Restrict K7's cycle to each gap between fixed core positions."""
from bisect import bisect_left

import torch

from . import extra_content, key_depth
from .host import make_slots, tensor_hash
from .score_io import check

VERSION = "prefix-preserve-v1"
MODE = "prefix"


def parent_config(c):
    w, base = c["content_weight"], c["key_depth"]
    check(c["content_version"] == VERSION and c["extra_content"] == MODE
          and c["adapter"] == f"k7b_{w}_prefix" and c["label"] == f"K7b-{w}-{base}-prefix"
          and not any(c.get(k) for k in ("context_residual", "offset_version", "fit_probe")),
          "K7b method")
    # Use K7's validation only. Keep the actual intervention name in the K4 row.
    extra_content.parent_config(dict(c, content_version=extra_content.VERSION, extra_content="permute",
                                     adapter=f"k7_{w}_permute", label=f"K7-{w}-{base}-permute"))
    return dict(c, adapter="k4_"+w)


def donors(extra, core):
    """Visit the 48 non-core ranks in K7 cycle order and close each gap separately."""
    successor = extra_content.permutation()
    gaps = [[] for _ in range(len(core)+1)]
    rank = 0
    for _ in range(len(extra)):
        gaps[bisect_left(core, extra[rank])].append(rank)
        rank = successor[rank]
    donor = [None]*len(extra)
    for gap in gaps:
        for i, j in zip(gap, gap[1:]+gap[:1], strict=True):
            donor[i] = extra[j]
    check(sorted(donor) == extra and all(
        sorted(d for i, d in zip(extra, donor) if i < c) == [i for i in extra if i < c]
        for c in core), "K7b core prefix drift")
    return donor


def replace(q, core):
    z = q["z"]
    idx, inner = q["idx"].tolist(), core["idx"].tolist()
    check(q["idx"].dtype == core["idx"].dtype == torch.long and len(idx) == 64
          and idx == sorted(set(idx)) and 0 <= idx[0] and idx[-1] < 256
          and len(inner) == 16 and inner == sorted(set(inner)) and set(inner) < set(idx)
          and q["sources"] == [[i] for i in idx] and z.shape == (64, 3584)
          and z.dtype == core["z"].dtype == torch.bfloat16, "K7b original content")
    rows = {i:j for j, i in enumerate(idx)}
    check(torch.equal(z[[rows[i] for i in inner]], core["z"]), "K7b core is a subset")
    extra = [i for i in idx if i not in inner]
    donor = donors(extra, inner)
    lookup = dict(zip(extra, donor, strict=True))
    origin = [lookup.get(i, i) for i in idx]
    out = z[[rows[i] for i in origin]]
    info = dict(mode=MODE, core=inner, extra=extra, donor_idx=donor,
                extra_source="query", original=tensor_hash(z))
    return dict(q, z=out, sources=[[i] for i in origin], meta=dict(q["meta"], extra_content=info))


@torch.no_grad()
def slots(routes, name, k, c):
    parent_config(c)
    check(name == c["key_depth"] and k == 64 and routes.hw == (16, 16) and len(routes.refs) == 1,
          "K7b images and budget")
    ref, q = make_slots(routes, name, k, c["ref_k"])
    return [ref, replace(q, routes.route(name, 16))]


class Row(extra_content.Row):
    """Inherit K7's content checks and K4's layer schedule and trace."""

    def __init__(self, c, host, routes, row):
        key_depth.Row.__init__(self, parent_config(c), host, routes, row)
        self.content = MODE
