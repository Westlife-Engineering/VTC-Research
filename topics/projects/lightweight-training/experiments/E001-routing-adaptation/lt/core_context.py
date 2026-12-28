"""K6. Read off-core merger features before a physically short language prefix."""
from __future__ import annotations

from functools import lru_cache
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from .host import WIDTH, tensor_hash
from .routes import route
from .score_io import check


VERSION = "core-context-v2"
EXTERNAL = ("cross", "both", "future")
MODES = (*EXTERNAL, "self", "project")
CONTROLS = ("aligned", "shuffle", "position", "reverse", "off")
RANK = 64
SEED = 20261228
MASS_ARMS = ("wide__native", "wide__zero", "wide__tail4")


def validate(c):
    mode, action = c["core_context"], c["action"]
    check(mode in MODES and c["core_version"] == VERSION and c["arch"] == "m512"
          and action in ("train", "eval") and c["side"] == 448 and c["slots"] == [0]
          and c["taps"] == [16] and c["k"] == 16 and c["ref_k"] == [16],
          "K6 requires a single 448 pair, layer 16, m512 and a real 16 + 16 prefix")
    check(not any(c.get(k) for k in (
        "feature", "pool", "control", "budgets", "route_k", "binding_signal", "auxiliary", "contrast",
        "pair_mode", "menu", "train_mass", "selector", "key_access", "key_share", "key_depth",
        "pixel_mirror", "map_factor", "rank_transport", "tile_factor", "tile_views", "vision_position",
        "coordinate_edit", "coordinate_cue", "reference_factor", "context_template", "context_transfer",
        "spatial", "scan_order", "prefix_distance", "resolution", "bridge", "project", "split_signal",
        "exchange_labels", "distractors", "w2", "readout")), "incompatible K6 option")
    names = c["routes"]
    allowed = CONTROLS if mode == "cross" else ("aligned", "off")
    control = c.get("core_control", "aligned")
    check(names and len(set(names)) == len(names) and control in allowed, "invalid K6 controls")
    if action == "train":
        check(names == ["wide"] and not c.get("mass_base") and control == "aligned",
              "K6 trains a single aligned policy")
    elif c.get("mass_base"):
        check(c["mass_base"] == "wide" and set(names) <= set(MASS_ARMS), "K6 gain control")
    elif names != ["wide"]:
        check("core_control" not in c and set(names) <= {"wide__"+a for a in allowed},
              "K6 evaluation route controls")


def model(base, state, c, device):
    """Called after learn.frozen_init verifies and loads c['init']."""
    from .worker import restore
    validate(c)
    if c["action"] == "train":
        restore(state, base)
    result = CoreContext(base, c["core_context"]).to(device)
    if c["action"] == "eval":
        restore(state, result)
    return result


@lru_cache(maxsize=49)
def _permutation(n):
    # A seeded single cycle has no fixed point for n>1. Never touch training RNG.
    order = list(range(48))
    if n > 1:
        cycle = random.Random(SEED+n).sample(range(n), n)
        for i, j in enumerate(cycle):
            order[j] = cycle[i-1]
    return tuple(order)


def geometry(core, keys, mode, control, device):
    """Consumer and donor coordinates are dense pre-compression raster indices."""
    check(mode in MODES and control in (CONTROLS if mode=="cross" else ("aligned","off")),
          "unsupported K6 intervention")
    check(len(core)==16 and core==sorted(set(core)) and len(keys)==48
          and all(type(i) is int and 0<=i<256 for i in core+keys), "invalid K6 anchors")
    if mode in EXTERNAL:
        check(keys==sorted(set(keys)) and not set(core).intersection(keys), "invalid K6 donors")
    else:
        check(keys==core*3, "control may only see the original core")
    xy = torch.tensor(core+keys, dtype=torch.long, device=device)
    i, j = xy[:16,None], xy[None,16:]
    if mode=="both":
        valid = (j!=i)  # All 48 donors. Core identities have already been excluded.
    elif mode=="future" or control=="reverse":
        valid = (j>i)
    elif mode=="cross":
        valid = (j<i)
    else:
        valid = (j<=i) if mode=="self" else (j==i)
    # Position control changes only the spatial cost, never the causal mask.
    spatial = (255-j) if control=="position" else j
    cost = ((i//16-spatial//16).abs()+(i%16-spatial%16).abs()).float()*0.25
    return valid, cost


class CoreContext(nn.Module):
    def __init__(self, base, mode):
        super().__init__()
        check(base.name=="m512" and mode in MODES, "K6 expects m512 and a known mode")
        self.mode = mode
        self.name = f"{base.name}+{VERSION}+{mode}"
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(WIDTH, RANK, bias=False)
        self.up = nn.Linear(RANK, WIDTH, bias=False)
        nn.init.zeros_(self.up.weight)

    def residual(self, z, donors, core, keys, control="aligned"):
        """Return FP32 residual and effective weights in *original* donor order."""
        check(z.shape==(16,WIDTH) and donors.shape==(48,WIDTH) and z.device==donors.device
              and z.dtype==donors.dtype, "K6 feature mismatch")
        valid,cost = geometry(core, keys, self.mode, control, z.device)
        with torch.autocast(device_type=z.device.type, enabled=False):
            h = F.normalize(self.down(torch.cat((z,donors)).float()), dim=-1, eps=1e-6)
            q, kv = h[:16], h[16:]
            score = math.sqrt(RANK)*(q @ kv.T)
            if control=="shuffle":
                # Reassign K and V jointly within each causal prefix, leaving positions
                # in place. An inverse gather puts costs back in original donor order.
                perm = torch.tensor([_permutation(sum(j<i for j in keys)) for i in core],
                                    dtype=torch.long, device=z.device)
                cost = cost.gather(1,perm)
            logits = (score-cost).masked_fill(~valid, -torch.inf)
            # No all-minus-infinity softmax. Both the output and its Jacobian
            # vanish for a consumer with no available donor.
            logits = torch.where(valid.any(1,keepdim=True), logits, 0.)
            weights = logits.softmax(1).masked_fill(~valid, 0.)
            if control=="off":
                weights = torch.zeros_like(weights)
            update = self.up((weights @ kv)*math.sqrt(RANK))
        return update,weights

    def slots(self, routes, name, k, c):
        """Compute the side path once per image, shared by every independent prompt."""
        validate(c)
        check(k==16 and c["core_context"]==self.mode and len(routes.refs)==1
              and routes.hw==(16,16) and routes.z.shape==(256,WIDTH)
              and routes.z.dtype==torch.bfloat16, "K6 input drift")
        if c.get("mass_base"):
            check(name=="wide", "learn.evaluate strips the mass suffix before K6")
        else:
            check(name in c["routes"], "K6 route absent from configuration")
        control = c.get("core_control","aligned") if name=="wide" else name.split("__")[1]
        ref = route("pool",routes.refs[0],[],16)
        query = routes.route("wide",16)
        core = [i for i, in query["sources"]]
        if self.mode in EXTERNAL:
            reserved = set(core)
            dense = sorted(range(256), key=routes.wide.__getitem__, reverse=True)[:64]
            keys = sorted(i for i in dense if i not in reserved)
            donors = routes.z.detach()[keys]
        else:
            keys = core*3
            donors = query["z"].repeat(3,1)
        update,weights = self.residual(query["z"], donors, core, keys, control)
        query["extra"] = update
        # Feature and adapted hashes are added by host.slot_info after packing.
        query["meta"]["core_context"] = dict(
            version=VERSION, mode=self.mode, control=control, rank=RANK,
            keys=keys, additional=48 if self.mode in EXTERNAL else 0,
            permutation_seed=SEED if control=="shuffle" else None,
            donor_sha256=tensor_hash(donors), attention_sha256=tensor_hash(weights))
        return [ref,query]

    def forward(self, z, extra):
        check(z.shape==extra.shape==(16,WIDTH) and z.dtype==torch.bfloat16
              and extra.dtype==torch.float32 and z.device==extra.device, "K6 packed inputs")
        with torch.no_grad():
            base = self.base(z)
        return (base.float()+extra).to(z.dtype)

