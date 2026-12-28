"""Paired Z5 readout with or without a routing response to the modified visual tower."""
import torch

from .evidence import add_evidence
from .host import make_slots
from .vision_position import validate


ROUTES = ("vp_fixed", "vp_active")


@torch.no_grad()
def inputs(pair, name, k, c):
    validate(c)
    if not (c.get("action") == "eval" and name in ROUTES and tuple(c["routes"]) == ROUTES
            and c["vision_position"] == pair.vision_position and k == c["k"]
            and not any(c.get(t) for t in ("coordinate_edit", "tile_factor", "key_access", "selector"))):
        raise ValueError("invalid Z5 position exposure")
    base = pair.native
    if not (base.hw == pair.hw == (16, 16) and len(base.refs) == len(pair.refs) == 1
            and base.refs[0] is pair.refs[0]):
        raise ValueError("different Z5 reference or coordinates")
    # Derive all routing signals and the comparison side input from one source.
    selection = base if name == "vp_fixed" else pair
    slots = make_slots(selection, "wide", k, c["ref_k"])
    query = slots[-1]
    idx = query["idx"]
    if len(idx) != k or idx.tolist() != sorted(set(idx.tolist())):
        raise ValueError("Z5 query positions")
    if c.get("feature"):
        add_evidence(selection, query, "map")
    # Change only the merger outputs at the selected indices after evidence is fixed.
    query["z"] = pair.z[idx]
    return slots
