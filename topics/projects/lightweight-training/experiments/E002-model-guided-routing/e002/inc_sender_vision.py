"""V1. Replace the block-8 sender in reads by U, without changing rank or phase.

Window order is retained through the ViT. SDPA still runs on each complete
image. Only U keeps its new attention context. Everything downstream of that
context is evaluated by the frozen model. The K dose is measured after RoPE,
so it includes the actual BF16 rounding seen by attention.
"""
from contextlib import ExitStack
from itertools import permutations, product
import math
import re

import torch
from torch.nn import functional as F

from . import vision
from .inc_isolate_vision import GLOBAL, HIDDEN, N, WIDTH, _exact, _regions, _require
from .inc_regrid_vision import coordinates
from .runlog import tensor_digest

RECEIVERS = "VNO"
GROUPS = ("t", "p")
KINDS = ("k", "v", "kv")
TAPS = ("context", "h8", "h16", "h24", "z")
HEADS = 16
BF = torch.bfloat16


def _arms():
    for r, d in permutations(RECEIVERS, 2):
        for g, k in product(GROUPS, KINDS):
            yield r, d, g, k


def _layout(ad, truth, placebo):
    """Offline layout derives row sets from raster cells, including the AD offset."""
    _require(type(ad) is bool, "expected boolean ad")
    groups, outside = _regions(truth, placebo)
    n = N * (1 + ad)
    number = [6 * (c // 96) + c % 24 // 4 for c in range(576)]
    cells = sorted(range(576), key=number.__getitem__)
    order = torch.tensor(cells + ([576+c for c in cells] if ad else []))
    xy = torch.tensor([(2*(c//24)+dy, 2*(c%24)+dx) for c in cells
                       for dy in (0, 1) for dx in (0, 1)])
    rows = {g: torch.tensor([n-N+4*i+j for i, c in enumerate(cells)
                             if number[c] in groups[g] for j in range(4)]) for g in GROUPS}
    set_outside = set(outside)
    rows["u"] = torch.tensor([n-N+4*i+j for i, c in enumerate(cells)
                              if c in set_outside for j in range(4)])
    rows["fixed"] = torch.cat((torch.arange(n-N), rows["t"], rows["p"])).sort().values
    rows["z"] = torch.tensor(outside)
    proof = dict(dim=[HIDDEN, WIDTH, HEADS], order=tensor_digest(order), xy=tensor_digest(xy),
                 local=list(range(0, n+1, 64)), full=list(range(0, n+1, N)),
                 rows={k: tensor_digest(t) for k, t in rows.items()})
    return proof, rows


class _SDPA(torch.overrides.TorchFunctionMode):
    """Observe torch's real SDPA boundary, scoped to this thread and this forward."""

    def __init__(self):
        self.live = False
        self.calls = []
        self.segments = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if self.live and func is F.scaled_dot_product_attention:
            _require(len(args) == 3 and kwargs == dict(attn_mask=None, dropout_p=0.0, is_causal=False,
                                                      scale=(HIDDEN // HEADS) ** -0.5), "unexpected SDPA")
            _require(all(t.shape == (1, HEADS, N, HIDDEN // HEADS) and t.dtype == BF
                         for t in (*args, out)), "SDPA segment shape")
            self.calls.append((*args, out))
            self.segments.append(out.shape[2])
        return out

    def read(self, context):
        _require(self.live and len(self.calls) * N == len(context), "missing SDPA segment")
        self.live = False
        tensors = [torch.cat([x[0].transpose(0, 1).reshape(N, HIDDEN) for x in parts])
                   for parts in zip(*self.calls)]
        _exact(tensors[3], context, "SDPA result differs from projection input")
        self.calls.clear()
        return dict(zip("qkv", tensors[:3]))


def _validate_stock(data, ad, layout, vi, order, xy):
    n = len(order) * 4
    _require(data["local"].tolist() == layout["local"] and data["full"].tolist() == layout["full"]
             and data["local"].dtype == data["full"].dtype == torch.int32, "stock segmentation")
    _exact(data.pop("patch").reshape(-1, 4, HIDDEN).index_select(0, order).reshape(n, HIDDEN),
           data.pop("h0"), "stock patch layout")
    _exact(data.pop("merged").index_select(0, order.argsort()),
           torch.cat((data["ref_z"], data["z"])) if ad else data["z"], "stock merger order")
    phases = vi.rotary_pos_emb(48)[xy].flatten(1).repeat(1+ad, 2)
    cos, sin = data["position"]
    _exact(cos, phases.cos(), "wrong cosine at physical row")
    _exact(sin, phases.sin(), "wrong sine at physical row")
    # Independently reconstruct the mapping from the unrotated linear output
    # to actual SDPA input, including the exact two halves of every head.
    for letter, raw in zip("qkv", data["projected"].chunk(3, dim=1)):
        if letter != "v":
            x = raw.reshape(n, HEADS, -1).float()
            left, right = x.chunk(2, dim=-1)
            raw = (x * cos[:, None].float() + torch.cat((-right, left), dim=-1)
                   * sin[:, None].float()).to(BF).reshape(n, HIDDEN)
        _exact(data["sdpa"][letter], raw, "SDPA routing " + letter)
    _require(data["z"].shape == (576, WIDTH) and data["z"].dtype == BF
             and all(torch.isfinite(data[key]).all() for key in ("h7", "projected", *TAPS)),
             "invalid stock features")


def _stock(host, ref_px, query, ad, layout, order, xy):
    vi = host.vi
    data, blocks = {}, []
    watch = _SDPA()
    n = len(order) * 4

    def record(key, x, width=HIDDEN):
        _require(key not in data and x.shape == (n, width) and x.dtype == BF, "stock " + key)
        data[key] = x

    def layer(number):
        def capture(module, args, kwargs, out):
            _require(number == len(blocks)+1 and args[0].shape == out.shape == (n, HIDDEN)
                     and out.dtype == BF, "stock block order or shape")
            blocks.append(number)
            key = "full" if number in GLOBAL else "local"
            cu, pos = kwargs["cu_seqlens"], kwargs["position_embeddings"]
            _require(data.setdefault(key, cu) is cu and data.setdefault("position", pos) is pos,
                     "stock layout changed across blocks")
            if number == 1:
                record("h0", args[0])
            if number in (7, 8, 16, 24, 32):
                record("h" + str(number), out)
        return capture

    def projected(module, args, out):
        record("projected", out, 3*HIDDEN)
        watch.live = True

    def context(module, args):
        record("context", args[0])
        data["sdpa"] = watch.read(args[0])

    with ExitStack() as hooks:
        hooks.enter_context(vi.patch_embed.register_forward_hook(lambda m, a, y: record("patch", y)))
        for i, block in enumerate(vi.blocks, 1):
            hooks.enter_context(block.register_forward_hook(layer(i), with_kwargs=True))
        attn = vi.blocks[7].attn
        hooks.enter_context(attn.qkv.register_forward_hook(projected))
        hooks.enter_context(attn.proj.register_forward_pre_hook(context))
        hooks.enter_context(vi.merger.register_forward_hook(lambda m, a, y: data.update(merged=y)))
        with watch:
            if ad:
                pair = host.pair(ref_px[0], query[0], taps=())
                data.update(ref_z=pair["ref"]["z"], z=pair["qry"]["z"],
                            compare=torch.stack((pair["cmp_ref"], pair["cmp_qry"])))
            else:
                data["z"] = host.features(*query, taps=())["z"]
    _require(len(blocks) == 32, "stock depth")
    _validate_stock(data, ad, layout, vi, order, xy)
    return data


def _drift(actual, base):
    """Row count is numerical. Exact invariants (including signed zeros) use _exact."""
    x = base.float()
    delta = actual.float() - x
    norm = float(x.norm(dim=1).double().norm())
    l2 = float(delta.norm(dim=1).double().norm())
    _require(norm > 0 and math.isfinite(norm) and math.isfinite(l2), "invalid dose or response")
    return dict(changed_rows=int((delta != 0).any(1).sum()), base_l2=norm, l2=l2, relative_l2=l2/norm)


def _first(block, stock, donor, rows, g, kind):
    """A real replacement also for the identity control, including restoration."""
    src, u = rows[g], rows["u"]
    watch = _SDPA()
    data = {}

    def swap(module, args, raw):
        _require(not watch.live and not data, "repeated qkv call")
        _exact(raw, stock["projected"], "replay drift before swap")
        out = raw.clone()
        for letter, x, y in zip("qkv", out.chunk(3, 1), donor["projected"].chunk(3, 1)):
            if letter in kind:
                x.index_copy_(0, src, y.index_select(0, src))
        watch.live = True
        return out

    def restore(module, args):
        raw = args[0]
        data["sdpa"] = watch.read(raw)
        if len(raw) > N:
            _exact(raw[:N], stock["context"][:N], "AD context changed before restoration")
        if stock is donor:
            _exact(raw, stock["context"], "identity before restoration")
        context = stock["context"].clone()
        data["raw_u"] = raw.index_select(0, u)
        context.index_copy_(0, u, data["raw_u"])
        return (context,)

    def observe(module, args, out):
        _require("context" not in data and out.shape == stock["h8"].shape and out.dtype == BF,
                 "projection shape")
        _exact(args[0].index_select(0, u), data.pop("raw_u"), "U context altered")
        data["context"] = args[0]

    with block.attn.qkv.register_forward_hook(swap), block.attn.proj.register_forward_pre_hook(restore), \
            block.attn.proj.register_forward_hook(observe), watch:
        data["h8"] = block(stock["h7"], cu_seqlens=stock["full"], position_embeddings=stock["position"])

    # Verify after the native rotary mapping and split, independently of the
    # index_copy_ above. All Q and every out-of-scope K/V must match bitwise.
    sdpa = data.pop("sdpa")
    _exact(sdpa["q"], stock["sdpa"]["q"], "changed query")
    dose, hashes = {}, {}
    for s in "kv":
        base = stock["sdpa"][s]
        expected = base.clone()
        if s in kind:
            expected[src] = donor["sdpa"][s][src]
        _exact(sdpa[s], expected, "wrong SDPA sender " + s)
        actual = sdpa[s].index_select(0, src)
        hashes[s] = tensor_digest(actual)
        dose[s] = _drift(actual, base.index_select(0, src))
    for key in ("context", "h8"):
        _exact(data[key].index_select(0, rows["fixed"]), stock[key].index_select(0, rows["fixed"]),
               "non-U leak at " + key)
    return data, dose, hashes, watch.segments


def _replay(vi, ad, stock, donor, order, rows, g, kind):
    data, dose, hashes, segments = _first(vi.blocks[7], stock, donor, rows, g, kind)
    x = data["h8"]
    lengths, boundaries = [len(x)], [stock["full"].tolist()]
    for i in range(9, 33):
        cu = stock["full" if i in GLOBAL else "local"]
        lengths.append(len(x))
        if i in GLOBAL:
            boundaries.append(cu.tolist())
        x = vi.blocks[i-1](x, cu_seqlens=cu, position_embeddings=stock["position"])
        _require(x.shape == stock["h7"].shape and x.dtype == BF, "replay block shape or dtype")
        if i in (16, 24, 32):
            data[f"h{i}"] = x
    if ad:
        compare = vi.compare_visual_encoder(torch.split(x, N))
        _require(compare.shape == (2, 100, WIDTH) and torch.isfinite(compare).all(), "invalid comparison")
        _exact(compare[0], stock["compare"][0], "changed support comparison")
        if stock is donor:
            _exact(compare, stock["compare"], "identity comparison")
        for key in ("h16", "h24", "h32"):
            _exact(data[key][:N], stock[key][:N], "reference changed at " + key)
    z = vision.merge(vi, x, order)
    _require(z.shape == (len(order), WIDTH) and z.dtype == BF and torch.isfinite(z).all(),
             "invalid merger")
    if ad:
        _exact(z[:576], stock["ref_z"], "reference changed at z")
    data["z"] = z[-576:].clone() if ad else z
    if stock is donor:
        for key in (*TAPS, "h32"):
            _exact(data[key], stock[key], "identity drift at " + key)
    delta = {}
    for key in TAPS:
        ids = rows["z" if key == "z" else "u"]
        delta[key] = _drift(data[key].index_select(0, ids), stock[key].index_select(0, ids))
    proof = dict(z=tensor_digest(data["z"]), u=tensor_digest(data["z"].index_select(0, rows["z"])),
                 sources=hashes, dose=dose, delta=delta, lengths=lengths, boundaries=boundaries,
                 fixed_rows=len(rows["fixed"]), source_rows=len(rows[g]), sdpa=segments)
    return data["z"], proof


def _counts(ad):
    return {"paired_tower" if ad else "query_vision": 3,
            "replay_blocks": 39*25, "replay_merger": 39, "replay_compare": 39 if ad else 0}


@torch.no_grad()
def encode(host, ref_px, queries, ad, truth, placebo):
    """Return reference z (AD only), stock z by r, z by (r,d,g,k) and JSON evidence.

    'r' and 'd' are distinct members of VNO, 'g' is t or p and 'k' is k, v
    or kv. The independent Qwen support call stays with the caller. Every
    returned z is the full 576-cell raster including the unread T and P.
    """
    layout, rows = _layout(ad, truth, placebo)
    vi = host.vi
    _require(len(vi.blocks) == 32 and not vi.training and vi.spatial_merge_unit == 4
             and tuple(i+1 for i in vi.fullatt_block_indexes) == GLOBAL
             and all(not b.training and not b.attn.training and b.attn.config._attn_implementation == "sdpa"
                     and b.attn.num_heads == HEADS and b.attn.head_dim * HEADS == HIDDEN for b in vi.blocks),
             "unexpected vision tower")
    _require(set(queries) == set(RECEIVERS), "expected V/N/O")
    for item in [*queries.values(), *([ref_px] if ad else [])]:
        _require(item is not None and item[0].shape == (N, 1176) and item[0].dtype == BF
                 and item[1].tolist() == vision.GRID, "expected 672 square image")

    device = queries["V"][0].device
    cells, xy = coordinates(24, device)
    order = torch.cat((cells, cells+576)) if ad else cells
    _require(tensor_digest(order) == layout["order"] and tensor_digest(xy) == layout["xy"],
             "window map differs from raster derivation")
    _exact(cells.argsort(), host.inverse, "host inverse")
    rows = {k: t.to(device) for k, t in rows.items()}
    trace = dict(layout=layout, counts=_counts(ad), stocks={}, identity={}, variants={},
                 ref_pixels=tensor_digest(ref_px[0]) if ad else None, ref_z=None)
    states = {}
    for r in RECEIVERS:
        s = states[r] = _stock(host, ref_px, queries[r], ad, layout, order, xy)
        sources = {g: {k: tensor_digest(s["sdpa"][k].index_select(0, rows[g])) for k in "kv"}
                   for g in GROUPS}
        trace["stocks"][r] = dict(pixels=tensor_digest(queries[r][0]), z=tensor_digest(s["z"]),
                                  u=tensor_digest(s["z"].index_select(0, rows["z"])),
                                  h7=tensor_digest(s["h7"]), sources=sources,
                                  cos=tensor_digest(s["position"][0]), sin=tensor_digest(s["position"][1]))
        if ad:
            for key in ("h7", "h8", "h16", "h24", "h32", "ref_z"):
                _exact(s[key][:N], states["V"][key][:N], "stock reference " + key)
            trace["ref_z"] = tensor_digest(s["ref_z"])

    variants = {}
    for r in RECEIVERS:
        _, trace["identity"][r] = _replay(vi, ad, states[r], states[r], order, rows, "t", "kv")
    for arm in _arms():
        r, d, g, k = arm
        variants[arm], trace["variants"]["".join(arm)] = _replay(vi, ad, states[r], states[d], order, rows, g, k)
    check_trace(trace, ad, truth, placebo)
    return states["V"].get("ref_z"), {r: s["z"] for r, s in states.items()}, variants, trace


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid tensor digest")


def _check_drift(d, n, exact):
    _require(set(d) == {"changed_rows", "base_l2", "l2", "relative_l2"}
             and type(d["changed_rows"]) is int and 0 <= d["changed_rows"] <= n
             and all(type(d[k]) is float and math.isfinite(d[k]) and d[k] >= 0
                     for k in ("base_l2", "l2", "relative_l2"))
             and d["base_l2"] > 0 and d["relative_l2"] == d["l2"]/d["base_l2"]
             and bool(d["changed_rows"]) == bool(d["l2"]) and (not exact or d["l2"] == 0),
             "invalid drift or exact control")


def check_trace(trace, ad, truth, placebo):
    """Recheck raster assignments, actual sender hashes, reciprocal doses and controls."""
    layout, rows = _layout(ad, truth, placebo)
    _require(trace["layout"] == layout and trace["counts"] == _counts(ad), "layout or counts")
    stocks = trace["stocks"]
    _require(set(stocks) == set(trace["identity"]) == set(RECEIVERS)
             and set(trace["variants"]) == {"".join(a) for a in _arms()}, "arm coverage")
    if ad:
        _digest(trace["ref_pixels"])
        _digest(trace["ref_z"])
    else:
        _require(trace["ref_pixels"] is trace["ref_z"] is None, "unexpected Qwen support")
    for s in stocks.values():
        for key in ("pixels", "h7", "z", "u", "cos", "sin"):
            _digest(s[key])
        _require(s["cos"] != s["sin"] and all(s[k] == stocks["V"][k] for k in ("cos", "sin")),
                 "different phases between images")
        _require(set(s["sources"]) == set(GROUPS), "missing stock source")
        for src in s["sources"].values():
            _require(set(src) == set("kv"), "missing stock K/V")
            for h in src.values():
                _digest(h)
    bases, doses, readable = {}, {}, {s["z"]: s["u"] for s in stocks.values()}
    identity = [(r, r, "t", "kv") for r in RECEIVERS]
    for r, d, g, k in [*identity, *_arms()]:
        a = trace["identity"][r] if d == r else trace["variants"][r+d+g+k]
        _digest(a["z"])
        _digest(a["u"])
        _require(readable.setdefault(a["z"], a["u"]) == a["u"], "inconsistent readable digest")
        _require(a["lengths"] == [N*(1+ad)]*25 and a["boundaries"] == [layout["full"]]*4
                 and a["fixed_rows"] == len(rows["fixed"]) and a["source_rows"] == len(rows[g])
                 and a["sdpa"] == [N]*(1+ad), "wrong physical path")
        _require(set(a["delta"]) == set(TAPS) and set(a["dose"]) == set(a["sources"]) == set("kv"),
                 "incomplete dose or response")
        for letter, dose in a["dose"].items():
            target = stocks[d if letter in k else r]["sources"][g][letter]
            _require(a["sources"][letter] == target, "wrong sender hash")
            _check_drift(dose, len(rows[g]), target == stocks[r]["sources"][g][letter])
            _require(bases.setdefault((r, g, letter), dose["base_l2"]) == dose["base_l2"],
                     "inconsistent dose denominator")
            if letter in k and d != r:
                key = (tuple(sorted((r, d))), g, letter)
                measured = (dose["changed_rows"], dose["l2"])
                _require(doses.setdefault(key, measured) == measured, "reciprocal dose mismatch")
        same = a["sources"] == stocks[r]["sources"][g]
        _require(not same or a["z"] == stocks[r]["z"], "unchanged input drifted")
        for tap, delta in a["delta"].items():
            _check_drift(delta, len(rows["z" if tap == "z" else "u"]),
                         same or (tap == "z" and a["u"] == stocks[r]["u"]))
            _require(bases.setdefault((r, tap), delta["base_l2"]) == delta["base_l2"],
                     "inconsistent response denominator")
