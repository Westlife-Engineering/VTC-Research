"""Additional reference/role-allocation and evidence-expression controls."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from .config import hkey
from .signals import pool_reference, diversity, near_mask, topk_stable
from .deep_ref_followup import match_rows, same_norm, shuffled_matches
from .deep_iterate import align_angle

R4 = ("far", "high", "match", "rdiv", "facility", "support")
GRAINS = {36: (6, 6), 64: (8, 8)}
A1 = ("k52.avg36", "k52.tile36", "k24.avg64", "k24.tile64")
B3 = ("enhance", "self", "shuffle", "angle", "selfangle")


def facility(x, probes, k):
    """Greedy maximum coverage of target unit vectors by real reference rows."""
    scores = F.normalize(x.float()) @ F.normalize(probes.float()).T
    best = scores.new_full((len(probes),), -1.0)
    chosen = []
    for _ in range(k):
        gain = (scores-best).clamp_min(0.).sum(1)
        gain[chosen] = -torch.inf
        nxt = int(gain.argmax())
        chosen.append(nxt)
        best = torch.maximum(best, scores[nxt])
    return torch.tensor(sorted(chosen), device=x.device), float(best.mean())


def reference(mode, z, q, cells, b, anchors, reps):
    if mode.startswith(("avg", "tile")):
        k = int(mode.replace("avg","").replace("tile",""))
        ny, nx = GRAINS[k]
        pooled, idx = pool_reference(z, (24,24), ny, nx)
        if mode.startswith("avg"):
            return pooled, idx, dict(source="pool", grid=[ny,nx])
        pick = idx+((24//ny-1)//2)*24+(24//nx-1)//2
        return z[pick], idx, dict(source=pick.tolist(), grid=[ny,nx])
    info = {}
    if mode in ("far", "high", "match"):
        unit = F.normalize(z.float())[b]
        if mode == "far":
            h = -(unit * unit.mean(1, keepdim=True)).sum(-1)
        elif mode == "high":
            h = z[b].float().norm(dim=-1)
        else:
            # Same region and one-cell halo. Only the selected query rows vote.
            y, x = (anchors // 24)[:,None], (anchors % 24)[:,None]
            yy, xx = cells // 24, cells % 24
            used = ((yy >= y-1) & (yy <= y+6) & (xx >= x-1) & (xx <= x+6))
            total = used.float() @ F.normalize(q[cells].float())
            h = (unit * total[:,None,:]).sum(-1)
            info["votes"] = used.sum(1).tolist()
        pick = b.gather(1,h.argmax(1,keepdim=True)).flatten()
        if mode == "match":
            pick = torch.where(used.any(1), pick, reps)
    elif mode == "rdiv":
        pick = torch.tensor(sorted(diversity(z,16)), device=z.device)
    elif mode in ("facility", "support"):
        pick, score = facility(z, q[cells] if mode == "facility" else z, 16)
        info["score"] = score
    else:
        raise KeyError(mode)
    assert pick.unique().numel() == 16
    return z[pick], anchors, dict(info, source=pick.tolist())


def expression(expr, q, ref, cells, seed):
    # Use the usual adjusted-vector norm, and match angle on both nuisance paths.
    raw = q[cells]
    hood = near_mask((24,24)).to(q.device)[cells]
    idx = match_rows(raw, ref, hood)
    source = idx
    slot = "ref"
    base = raw.float()
    matched, _, _ = same_norm(base + (base - ref[idx].float()), raw)
    if expr in ("self", "selfangle"):
        source = match_rows(raw, q, hood & (cells[:,None] != torch.arange(576,device=q.device)))
        val = q[source]
        slot = "query"
    elif expr in ("shuffle","angle"):
        source = shuffled_matches(idx, seed, cells.tolist(), 42)
        val = ref[source]
    elif expr == "enhance":
        val = ref[idx]
    else:
        raise KeyError(expr)
    out, fallback, error = same_norm(base + (base-val.float()), raw)
    info = dict(mode=expr, source=source.tolist(), source_slot=slot, matched=idx.tolist(),
                overlaps=int((source==idx).sum()) if slot=="ref" else None, fallback=int(fallback.sum()))
    if expr in ("angle", "selfangle"):
        out, detail = align_angle(raw, matched, out)
        info.update(detail)
    diff = (out.float().norm(dim=-1)/base.norm(dim=-1)-1).abs()
    info.update(max_norm_fraction=float(diff.max()), changes=int((out!=raw).any(1).sum()),
                rotation_rad=float(F.cosine_similarity(base,out.float()).clamp(-1,1).acos().mean()))
    assert info["max_norm_fraction"] < .01 and info["changes"] == len(raw)
    return out, info
