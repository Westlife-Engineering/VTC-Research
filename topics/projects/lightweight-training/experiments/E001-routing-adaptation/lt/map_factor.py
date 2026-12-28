"""X5. Cross three E1 input blocks at the same 64 original wide locations."""
from __future__ import annotations

import torch

from .evidence import add_evidence
from .reference_factor import POLICIES, ReferenceFactorHost, validate as validate_x4


VERSION = "map-factor-v1"
ROLES = ("raw", "relative", "global")
BLOCKS = (slice(0, 1), slice(1, 5), slice(5, 8))


def validate(c):
    if (c.get("map_factor") not in POLICIES or c.get("reference_factor") or c.get("tile_views")
            or c.get("math_lm") or c.get("start", 0) != 0 or c.get("stop") is not None
            or c.get("stride", 1) != 1):
        raise ValueError("X5 needs a complete frozen E1-map panel and a three-bit map plan")
    validate_x4(dict(c, reference_factor="001"))


class MapFactorHost(ReferenceFactorHost):
    """Use the same three read-only cache lookups in every arm."""

    def __init__(self, host, plan):
        if plan not in POLICIES:
            raise ValueError("expected a three-bit X5 plan")
        # X4-001 exposes both fields, with native reference in the prompt and selection.
        super().__init__(host, "001")
        self.map_plan = plan

    def images(self, row, slots=(0,), *, cache=True, must_hit=True):
        pair = super().images(row, slots, cache=cache, must_hit=must_hit)
        pair.map_plan = self.map_plan
        return pair

    def trace(self, row):
        info = super().trace(row)
        a, b = info["native"]["key"], info["ref_v"]["key"]
        roles = dict(language=a, selection=a)
        roles.update({name: (a, b)[int(bit)] for name, bit in zip(ROLES, self.map_plan, strict=True)})
        return dict(info, version=VERSION, plan=self.map_plan, roles=roles)


@torch.no_grad()
def add_map(routes, slot, plan):
    """Replace the regular add_evidence call in learn.inputs. Never recompute rel after mixing."""
    if (plan not in POLICIES or getattr(routes, "map_plan", None) != plan or routes.plan != "001"
            or slot["meta"]["name"] != "wide" or slot["meta"]["k"] != 64
            or "selected_wide" in slot["meta"] or "extra" in slot):
        raise ValueError("expected a fresh X5 wide query slot")
    idx = slot["idx"].tolist()
    expected = sorted(sorted(range(256), key=lambda i: -routes.selection_wide[i])[:64])
    if idx != expected or slot["sources"] != [[i] for i in idx]:
        raise ValueError("X5 selection drift")
    # Each source uses the full add_evidence calculation with a fresh metadata
    # dictionary. In particular it cannot inherit the other source's selected_wide.
    sources = [add_evidence(source, dict(slot, meta=slot["meta"].copy()), "map")
               for source in (routes._selection, routes)]
    extra = torch.cat([sources[int(bit)]["extra"][:, block]
                       for bit, block in zip(plan, BLOCKS, strict=True)], dim=1)
    slot["extra"] = extra
    slot["meta"].update(sources[int(plan[0])]["meta"])
    # Archived strings are JSON numbers. The observed matrix permits exact byte
    # verification independent of CPU vs GPU rounding in the standardization.
    slot["meta"]["map_factor"] = dict(plan=plan, fields=[routes.selection_wide, routes.wide],
                                       channels=extra.tolist())
    return slot
