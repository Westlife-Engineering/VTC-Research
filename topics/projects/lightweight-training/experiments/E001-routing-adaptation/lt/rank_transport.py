"""X6. Transport only E1's relative block on the original 64 wide locations."""
from __future__ import annotations

import torch

from .map_factor import POLICIES, MapFactorHost, add_map as add_x5, validate as validate_x5


VERSION = "rank-transport-v1"
ROLES = ("rank", "value", "normalization")


def validate(c):
    if c.get("rank_transport") not in POLICIES or c.get("map_factor"):
        raise ValueError("X6 requires one three-bit rank/value/normalization plan")
    validate_x5(dict(c, map_factor="000"))


class RankTransportHost(MapFactorHost):
    """Native language and selection, X5 source fields from read-only X2 caches."""

    def __init__(self, host, plan):
        if plan not in POLICIES:
            raise ValueError("expected a three-bit X6 plan")
        super().__init__(host, "0"+plan[1]+"0")
        self.rank_plan = plan

    def images(self, row, slots=(0,), *, cache=True, must_hit=True):
        pair = super().images(row, slots, cache=cache, must_hit=must_hit)
        pair.rank_plan = self.rank_plan
        return pair

    def trace(self, row):
        info = super().trace(row)
        a, b = info["native"]["key"], info["ref_v"]["key"]
        roles = dict(language=a, selection=a, raw=a, **{"global": a})
        roles.update({key: (a, b)[int(bit)] for key, bit in zip(ROLES, self.rank_plan, strict=True)})
        return dict(info, plan=self.rank_plan, version=VERSION, roles=roles)


@torch.no_grad()
def add_map(routes, slot, plan):
    """The v order refines all clipping ties. Equal raw scores use ascending original index."""
    if plan not in POLICIES or getattr(routes, "rank_plan", None) != plan:
        raise ValueError("missing or inconsistent X6 plan")
    # X5 validates the selection and constructs native raw/global with the value
    # source's relative channels. Reuse those exact bytes for both endpoints.
    add_x5(routes, slot, "0"+plan[1]+"0")
    idx, extra, meta = slot["idx"], slot["extra"], slot["meta"]
    fields = meta.pop("map_factor")["fields"]
    full = extra.new_tensor(fields)
    rank, value, norm = map(int, plan)
    selected = full[:, idx]
    order = selected.argsort(dim=1, descending=True, stable=True)
    # At each receiver, take the donor of the same within-selection rank.
    donors = order[value][order[rank].argsort()]
    levels = extra[:, 1:5]
    if norm != value:
        median = full[norm].median()
        scale = (full[norm]-median).abs().median().clamp_min(1e-4)*1.4826
        rel = ((selected[value]-median)/scale).clamp(-4, 12)
        levels = torch.stack([rel/4, rel.relu()/4, (rel-2).relu()/4, (rel-4).relu()/4], dim=1)
    extra[:, 1:5] = levels.index_select(0, donors)
    meta["rank_transport"] = dict(plan=plan, fields=fields, donors=idx[donors].tolist(),
                                  channels=extra.tolist())
    return slot
