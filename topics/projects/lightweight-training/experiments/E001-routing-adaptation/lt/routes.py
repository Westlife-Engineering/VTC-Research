"""Frozen per-image routes. Inputs are in raster order *after* inverse windowing."""
from __future__ import annotations

from functools import cached_property, lru_cache
from math import isfinite, isqrt

import torch
from torch.nn import functional as F

from .routes_detail import detail_layout
from .routes_expected import expected


@lru_cache(maxsize=32)
def _bins(h, w, rows, cols):
    if not (1 <= rows <= h and 1 <= cols <= w):
        raise ValueError("empty spatial bins")
    return tuple(
        tuple(y * w + x for y in range(i*h//rows, (i+1)*h//rows)
              for x in range(j*w//cols, (j+1)*w//cols))
        for i in range(rows) for j in range(cols)
    )


def _means(z, groups):
    # Group by area so non-divisible bins never overlap or include padding.
    by_area = {}
    for i, group in enumerate(groups):
        by_area.setdefault(len(group), []).append(i)
    out = z.new_empty(len(groups), z.size(1))
    for indices in by_area.values():
        src = torch.tensor([groups[i] for i in indices], device=z.device)
        out[indices] = z[src].float().mean(1).to(z.dtype)
    return out


def _diversity(z, k):
    """E007 trajectory with lambda=0. Move Gram once to avoid K GPU syncs."""
    x = F.normalize(z.float(), dim=-1, eps=1e-8)
    dist = (1 - x @ x.T).cpu()
    if not torch.isfinite(dist).all():
        raise ValueError("nonfinite DIV distance")
    dist.fill_diagonal_(torch.inf)
    priority = dist.amin(0)
    dist.fill_diagonal_(-torch.inf)
    selected = []
    for step in range(k):
        i = int(priority.argmax())
        selected.append(i)
        priority = dist[i] if not step else torch.minimum(priority, dist[i])
    return selected


def _top(scores, k, hw=None):
    """Stable score order, optionally taking one spatial rank at a time."""
    ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    if hw is not None:
        _, w = hw
        counts = {}
        ranks = {}
        for i in ranked:
            tile = (i // w // 2, i % w // 2)
            ranks[i] = counts.get(tile, 0)
            counts[tile] = ranks[i] + 1
        ranked.sort(key=ranks.__getitem__)
    return ranked[:k]


class Routes:
    """Scope to one immutable query and its ordered supports. Reuse across arms/budgets."""

    def __init__(self, q, refs):
        self.q, self.refs = q, tuple(refs)
        self._layouts = {}
        self.hw = h, w = tuple(map(int, q["hw"]))
        self.z = q["z"]
        self.n = h * w
        if min(h, w) < 1 or self.z.ndim != 2 or len(self.z) != self.n:
            raise ValueError("invalid merger grid")
        if len(refs) > 2:
            raise ValueError("at most two supports")
        for ref in self.refs:
            if tuple(ref["hw"]) != self.hw or ref["z"].shape != self.z.shape:
                raise ValueError("unaligned supports")
            if ref["z"].device != self.z.device or ref["z"].dtype != self.z.dtype:
                raise ValueError("support dtype/device mismatch")

    @cached_property
    def far(self):
        ids = torch.arange(self.n, device=self.z.device)
        xy = torch.stack([ids // self.hw[1], ids % self.hw[1]], dim=-1)
        return (xy[:, None] - xy[None]).abs().amax(-1) > 1

    @cached_property
    def deviation(self):
        """Best local match per subpatch, worst subpatch, then best support."""
        def features(item):
            t = item["h16"]
            if t.shape[:2] != (self.n, 4) or t.ndim != 3 or t.device != self.z.device:
                raise ValueError("expected h16[N,4,C] on merger device")
            return F.normalize(t.float().flatten(0, 1), dim=-1)

        a = features(self.q)
        values = []
        for ref in self.refs:
            sim = (a @ features(ref).T).view(self.n, 4, self.n, 4)
            sim.masked_fill_(self.far[:, None, :, None], -torch.inf)
            values.append((1 - sim.amax((2, 3))).amax(-1))
        scores = torch.stack(values).amin(0).tolist()
        if not all(map(isfinite, scores)):
            raise ValueError("nonfinite h16 deviation")
        return scores

    @cached_property
    def wide(self):
        """Single normal support, or best per-cell explanation among two supports."""
        from .routes_map import spatial_evidence
        if len(self.refs) == 1:
            return spatial_evidence(self, 'wide')[1].tolist()
        fields = [spatial_evidence(Routes(self.q,[r]), 'wide')[1] for r in self.refs]
        return torch.stack(fields).amin(0).tolist()

    @cached_property
    def similarity(self):
        # Query x support x reference location. Indexing keeps each support separate.
        query = F.normalize(self.z.float(), dim=-1)
        ref = F.normalize(torch.cat([r["z"] for r in self.refs]).float(), dim=-1)
        return (query @ ref.T).view(self.n, len(self.refs), self.n)

    @cached_property
    def merger_scores(self):
        scores = (1 - self.similarity.amax((1, 2))).tolist()
        if not all(map(isfinite, scores)):
            raise ValueError("nonfinite merger deviation")
        return scores

    def _express(self, name, anchors):
        loc = self.similarity[anchors].masked_fill(self.far[anchors, None], -torch.inf)
        match = loc.argmax(-1)
        if name == "enhance_shuffle":
            match = match.roll(len(anchors) // 2, dims=0)
        ref = torch.stack([r["z"][match[:, i]].float() for i, r in enumerate(self.refs)]).mean(0)
        src = self.z[anchors].float()
        value = src - ref
        if name != "residual":
            value = src + value
        norm = value.norm(dim=-1, keepdim=True)
        target = src.norm(dim=-1, keepdim=True)
        value = torch.where(norm > 1e-6, value * (target / norm.clamp_min(1e-6)), src)
        return value.to(self.z.dtype), match.tolist()

    @torch.no_grad()
    def route(self, name, k):
        z = self.z
        meta = {"name": name, "hw": list(self.hw), "k": self.n if name == "full" else k}
        if name != "full" and not (isinstance(k, int) and 1 <= k <= self.n):
            raise ValueError("invalid route budget")
        if not self.refs and name not in ("full", "pool", "div"):
            raise ValueError(f"{name} requires supports")
        with torch.autocast(device_type=z.device.type, enabled=False):
            if name == "innovation":
                from .routes_geometry_residual import innovation_slot
                return innovation_slot(self, k)
            if name == "geometry":
                from .routes_geometry import geometry_slot
                return geometry_slot(self, k)
            if name.startswith("exchange_"):
                from .exchange import challenge
                return challenge(self,k,name)
            if name.startswith("tree_"):
                from .tree_pool import tree_slot
                return tree_slot(self, name, k)
            if name.startswith("rest_"):
                from .routes_remainder import remainder_slot
                return remainder_slot(self, name, k)
            if name.startswith("action_"):
                from .routes_action import action_slot
                return action_slot(self, name, k)
            if name.startswith(("merge_","reserve_")):
                from .routes_merge import merge_slot
                return merge_slot(self, name, k)
            if name == "full":
                anchors = list(range(self.n))
                sources = [[i] for i in anchors]
                out = z
            elif name == "pool":
                rows, cols = (2, 4) if k == 8 else (isqrt(k), isqrt(k))
                if rows * cols != k:
                    raise ValueError("pool needs a square budget or 8")
                sources = [list(g) for g in _bins(*self.hw, rows, cols)]
                anchors = [s[0] for s in sources]
                meta["grid"] = [rows, cols]
                out = _means(z, sources)
            elif name == "wide_detail":
                sources, _, plan = detail_layout(self.wide, self.hw, k)
                anchors = [s[0] for s in sources]
                meta.update(plan)
                out = _means(z, sources)
            elif name in ("detail", "detail_repeat", "detail_normal", "detail_peak"):
                if k not in self._layouts:
                    self._layouts[k] = detail_layout(self.deviation, self.hw, k)
                sources, repeat, plan = self._layouts[k]
                anchors = [s[0] for s in sources]
                meta.update(plan)
                if name == "detail_peak":
                    picks = [max(s, key=self.deviation.__getitem__) for s in sources]
                    meta["value_rows"] = picks
                    out = z[picks]
                elif name == "detail_normal":
                    meta["value_support"] = 0
                    out = _means(self.refs[0]["z"], sources)
                elif name == "detail_repeat":
                    meta["value_groups"] = repeat
                    out = _means(z, repeat)
                else:
                    out = _means(z, sources)
            else:
                if name == "div":
                    order = _diversity(z, k)
                elif name in ("expected", "expected_center", "expected_shuffle"):
                    order, meta["landmarks"] = expected(
                        name, self.hw, self.refs, self.similarity, _top(self.merger_scores, self.n), k)
                elif name in ("lf", "ub", "r69-1s", "r69-2s"):
                    from .routes_r69 import select
                    order, decision = select(self, name, k)
                    meta.update(decision)
                elif name == "quad":
                    from .quadrants import select
                    order, plan = select(self,k)
                    meta.update(plan)
                elif name in ("wide", "wide_partition"):
                    order = _top(self.wide, k, self.hw if name == "wide_partition" else None)
                elif name == "knn4":
                    from .routes_map_mix import mix_evidence
                    field = mix_evidence(self, "knn4")[1].tolist()
                    order = _top(field, k)
                    meta["selected_knn4"] = [field[i] for i in sorted(order)]
                elif name == "merger":
                    order = _top(self.merger_scores, k)
                elif name in ("global", "partition", "enhance", "residual", "enhance_shuffle"):
                    order = _top(self.deviation, k, self.hw if name == "partition" else None)
                else:
                    raise ValueError(f"unknown route {name}")
                anchors = sorted(order)
                sources = [[i] for i in anchors]
                if name in ("enhance", "residual", "enhance_shuffle"):
                    out, meta["support_matches"] = self._express(name, anchors)
                else:
                    out = z[anchors]
            idx = torch.tensor(anchors, device=z.device, dtype=torch.long)
        return {"z": out, "idx": idx, "sources": sources, "meta": meta}


def route(name, q, refs, k, *, gate=None):
    """Return one slot. 'full' always retains every row regardless of nominal k."""
    run = Routes(q, refs)
    run.gate = gate
    return run.route(name, k)
