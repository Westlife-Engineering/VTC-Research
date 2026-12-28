"""R5. Hold a two-support wide query fixed, vary only reference content and prompt slots."""
from __future__ import annotations

import torch

from .routes import route


NAMES = ("fused_a_1", "fused_b_1", *(
    f"fused_{kind}_{n}" for kind in ("mean","ab","ba","zipab","zipba") for n in (1,2)
))


def parse(name):
    if name not in NAMES:
        raise ValueError("unknown R5 reference representation")
    _, kind, count = name.split("_")
    return kind, int(count)


def _plan(kind):
    """Return (physical contributors, local pooled index) in *presentation* order."""
    if kind in ("a","b","mean"):
        donors = {"a":(0,), "b":(1,), "mean":(0,1)}[kind]
        return 16, [(donors,i) for i in range(16)]
    order = (0,1) if kind.endswith("ab") else (1,0)
    if kind.startswith("zip"):
        return 8, [((s,),i) for i in range(8) for s in order]
    return 8, [((s,),i) for s in order for i in range(8)]


@torch.no_grad()
def inputs(pair, name, k, c):
    """Return reference slots followed by an unmodified wide query. Add map in learn.inputs."""
    kind, count = parse(name)
    if (pair.hw!=(16,16) or len(pair.refs)!=2 or pair.refs[0] is pair.refs[1]
            or k!=64 or c["slots"]!=[0,1] or c["ref_k"]!=[8,8]):
        raise ValueError("R5 requires two different 448 references in physical AB order and K64")
    if (c["action"]!="eval" or c.get("feature") not in (None,"map") or
            any(c.get(key) for key in ("mass_base","pool","bridge","spatial","resolution"))):
        raise ValueError("R5 is an isolated evaluation")
    width, plan = _plan(kind)
    pooled = {s:route("pool",pair.refs[s],[],width)
              for s in sorted({s for donors,_ in plan for s in donors})}
    # Unchanged R2 pooling including its first BF16 rounding. Average paired cells in FP32.
    if kind=="mean":
        a,b = pooled[0]["z"],pooled[1]["z"]
        z = ((a.float()+b.float())*.5).to(a.dtype)
    elif width==16:
        z = pooled[plan[0][0][0]]["z"]
    else:
        banks = [pooled[s]["z"] for s in (0,1)]
        permutation = [donors[0]*width+i for donors,i in plan]
        z = torch.cat(banks,dim=0)[permutation]
    # Both banks use the same local grid. Repeated coordinates in the single slot are intentional.
    groups = next(iter(pooled.values()))["sources"]
    sources = [list(groups[i]) for _,i in plan]
    idx = torch.tensor([g[0] for g in sources],dtype=torch.long,device=z.device)
    result = []
    for j in range(count):
        sl = slice(j*16//count,(j+1)*16//count)
        meta = dict(name=name,kind=kind,hw=[16,16],grid=[width//4,4],k=16//count,
                    slot=j,slots=count,physical_shot=2,diagnostic=True,
                    donors=[list(d) for d,_ in plan[sl]])
        result.append(dict(z=z[sl],idx=idx[sl],sources=sources[sl],meta=meta))
    return result+[pair.route("wide",k)]


def accounting(row, name, slots):
    """Keep physical exposure, reference-slot lengths and rendering contributions distinct."""
    kind, count = parse(name)
    for keys,own in (("support_group_ids","group_id"),("support_view_ids","view_id"),
                     ("support_sha256s","image_sha256")):
        refs = row[keys]
        if len(refs)!=2 or len(set(refs))!=2 or row[own] in refs:
            raise ValueError("two independent physical supports required")
    if len(slots)!=count+1:
        raise ValueError("incorrect number of prompt slots")
    widths = [len(s["z"]) for s in slots[:-1]]
    if widths!=[16//count]*count:
        raise ValueError("incorrect reference budget")
    donors = []
    for j,slot in enumerate(slots[:-1]):
        meta = slot["meta"]
        if (meta["name"]!=name or meta["slot"]!=j or meta["slots"]!=count or
                meta["physical_shot"]!=2 or len(meta["donors"])!=widths[j]):
            raise ValueError("reference provenance mismatch")
        donors.extend(meta["donors"])
    if donors != [list(ds) for ds,_ in _plan(kind)[1]]:
        raise ValueError("incorrect physical source order")
    return dict(kr=[8,8],slot_kr=widths,physical_shot=2,
                rendered_kr=[sum(i in ds for ds in donors) for i in (0,1)],
                rendered_weight=[sum(1./len(ds) for ds in donors if i in ds) for i in (0,1)])
