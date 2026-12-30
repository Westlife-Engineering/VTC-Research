"""V6. Observe all four global SDPA calls during one native Qwen image forward.

Only features are restored to raster cell order. Each captured q/k/v uses the
actual SDPA token order, with 36 consecutive windows of 64 rows each.
"""
from contextlib import ExitStack
import hashlib
import json

import torch

from . import inc_sender_vision as sender, vision
from .inc_isolate_vision import GLOBAL, N, _exact, _require
from .inc_regrid_vision import coordinates
from .runlog import tensor_digest


def _layout():
    # Offline derivation from raster IDs, independent of coordinates() and Qwen.
    cells = sorted(range(vision.CELLS), key=lambda c: (c // 96, c % 24 // 4))
    order = torch.tensor(cells)
    xy = torch.tensor([(2*(c//24)+dy, 2*(c%24)+dx) for c in cells
                       for dy in range(2) for dx in range(2)])
    return dict(grid=[[1, 48, 48]], local=list(range(0, N+1, 64)), full=[0, N],
                global_blocks=list(GLOBAL), depth=32, dtype="bfloat16",
                dim=[sender.HIDDEN, sender.WIDTH, sender.HEADS],
                order=tensor_digest(order), inverse=tensor_digest(order.argsort()),
                xy=tensor_digest(xy))


def _checksum(fields):
    return hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_trace(trace):
    """Validate a saved certificate offline. Tensor equality is checked live in stock."""
    fields = dict(trace)
    checksum = fields.pop("sha256", None)
    _require(set(fields) == {"pixels", "z", "cos", "sin", "layout", "taps", "layers"}
             and fields["layout"] == _layout(), "V6 layout")
    _require(set(fields["taps"]) == {f"h{i}" for i in vision.TAPS}
             and set(fields["layers"]) == {str(i) for i in GLOBAL}, "V6 coverage")
    for key in ("pixels", "z", "cos", "sin"):
        sender._digest(fields[key])
    _require(fields["cos"] != fields["sin"], "V6 phases")
    for digest in fields["taps"].values():
        sender._digest(digest)
    for layer in fields["layers"].values():
        _require(set(layer) == {"q", "k", "v", "sdpa"} and layer["sdpa"] == [N], "V6 global SDPA")
        for key in "qkv":
            sender._digest(layer[key])
    _require(checksum == _checksum(fields), "V6 certificate checksum")


@torch.no_grad()
def stock(host, pixels):
    """Return host.features, {one-based block: {q,k,v: BF16 [2304,1280]}}, JSON trace."""
    vi = host.vi
    px, thw = pixels
    hidden = sender.HIDDEN
    _require(px.shape == (N, 1176) and px.dtype == sender.BF and thw.tolist() == vision.GRID
             and px.device == thw.device and torch.isfinite(px).all(), "expected one 672 square image")
    _require(len(vi.blocks) == 32 and vi.spatial_merge_unit == 4
             and tuple(i+1 for i in vi.fullatt_block_indexes) == GLOBAL
             and all(not m.training for m in vi.modules())
             and all(not p.requires_grad and p.dtype == sender.BF and p.device == px.device
                     for p in vi.parameters())
             and all(b.attn.config._attn_implementation == "sdpa" and b.attn.num_heads == sender.HEADS
                     and b.attn.head_dim * sender.HEADS == hidden for b in vi.blocks),
             "expected frozen BF16 SDPA vision tower")

    layout = _layout()
    order, xy = coordinates(24, px.device)
    _require(tensor_digest(order) == layout["order"] and tensor_digest(xy) == layout["xy"],
             "window map differs from raster derivation")
    _exact(order.argsort(), host.inverse, "host inverse")

    watch = sender._SDPA()
    blocks, data, layers = [], {}, {}

    def record(key, out):
        _require(key not in data, "repeated " + key)
        data[key] = out

    def observe(i):
        def block(module, args, kwargs, out):
            _require(i == len(blocks)+1 and args[0].shape == out.shape == (N, hidden)
                     and out.dtype == sender.BF and not watch.live, "block order, shape or SDPA")
            blocks.append(i)
            key = "full" if i in GLOBAL else "local"
            cu, pos = kwargs["cu_seqlens"], kwargs["position_embeddings"]
            _require(data.setdefault(key, cu) is cu and data.setdefault("position", pos) is pos,
                     "layout changed across blocks")
            if i == 1:
                record("h0", args[0])
            if i in vision.TAPS:
                record(f"h{i}", out)
            if i in GLOBAL:
                _exact(args[0], data[f"h{i-1}"], "global input differs from preceding tap")
        return block

    def projected(i):
        def hook(module, args, out):
            _require(i == len(blocks)+1 and i not in layers and not watch.live
                     and out.shape == (N, 3*hidden) and out.dtype == sender.BF, "unexpected qkv")
            layers[i] = dict(projected=out)
            watch.live = True
        return hook

    def context(i):
        def hook(module, args):
            _require(i == len(blocks)+1 and args[0].shape == (N, hidden), "projection input")
            layers[i].update(context=args[0], sdpa=watch.read(args[0]))
        return hook

    with ExitStack() as hooks:
        hooks.enter_context(vi.patch_embed.register_forward_hook(lambda m, a, y: record("patch", y)))
        hooks.enter_context(vi.merger.register_forward_hook(lambda m, a, y: record("merged", y)))
        for i, b in enumerate(vi.blocks, 1):
            hooks.enter_context(b.register_forward_hook(observe(i), with_kwargs=True))
            if i in GLOBAL:
                hooks.enter_context(b.attn.qkv.register_forward_hook(projected(i)))
                hooks.enter_context(b.attn.proj.register_forward_pre_hook(context(i)))
        with watch:
            features = host.features(px, thw)

    _require(len(blocks) == 32 and tuple(layers) == GLOBAL and watch.segments == [N]*len(GLOBAL),
             "incomplete global path")
    taps = {}
    for i in vision.TAPS:
        name = f"h{i}"
        _exact(features[name].index_select(0, order), data[name].reshape(-1, 4, hidden),
               "incorrect raster order at " + name)
        taps[name] = tensor_digest(features[name])
    data["z"] = features["z"]
    cos, sin = data["position"]
    trace = dict(layout=layout, pixels=tensor_digest(px), z=tensor_digest(data["z"]),
                 cos=tensor_digest(cos), sin=tensor_digest(sin), taps=taps, layers={})
    captured = {}
    for i, segment in zip(GLOBAL, watch.segments):
        layer = layers[i]
        # V1 checks patch/merger order, actual phases, and reconstructs every
        # BF16 Q/K/V byte from this block's own pre-rotary linear projection.
        sender._validate_stock({**data, **layer}, False, layout, vi, order, xy)
        captured[i] = layer["sdpa"]
        hashes = {k: tensor_digest(t) for k, t in captured[i].items()}
        trace["layers"][str(i)] = dict(hashes, sdpa=[segment])
    trace["sha256"] = _checksum(trace)
    check_trace(trace)
    return features, captured, trace
