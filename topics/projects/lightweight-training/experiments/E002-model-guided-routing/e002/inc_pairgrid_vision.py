"""Z4. Share the state of subpatches while retaining every attention position.

In a short block only the attention module and the attention result *before*
the output projection see all four rows. The native block owns both residuals.
The full-row w control uses the same two means but broadcasts them in place.
"""
from contextlib import ExitStack
from functools import lru_cache
import math
import re

import torch

from . import inc_pairgrid_groups as groups, vision
from .inc_regrid_vision import coordinates, recover
from .runlog import tensor_digest


MODES = ("a", "f", "r", "p", "q", "w")
FULL = [8, 16, 24, 32]
ENTRY = (8, 16)
WIDTH, HIDDEN, OUTPUT, HEADS = 1280, 3420, 3584, 16
TAPS = ("h16", "h24", "z")
# Physical rows at each operation. "context" sees SDPA output before grouping.
COLUMNS = ("block", "norm1", "attention", "qkv", "context", "proj", "norm2",
           "gate", "up", "down", "mlp")


def _exact(x, y):
    assert x.dtype == y.dtype and x.shape == y.shape
    assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def _drift(x, ref):
    assert x.shape == ref.shape and x.dtype == ref.dtype == torch.bfloat16
    original = ref.reshape(-1, ref.size(-1)).float()
    delta = x.reshape_as(original).float() - original
    denom = original.norm(dim=-1).double().norm().clamp_min(1e-30)
    return dict(changed_rows=int((delta != 0).any(-1).sum()),
                relative_l2=float(delta.norm(dim=-1).double().norm() / denom))


def _layer(block, x, cu, position, group, wide):
    """Intercept only the modules in this call. Hooks also witness the actual GEMM inputs."""
    attn = block.attn
    assert attn.config._attn_implementation == "sdpa" and not block.training
    assert attn.num_heads == HEADS and attn.head_dim * HEADS == WIDTH
    short = group is not None and not wide
    n = 1152 if short else 2304
    calls = {}
    assert x.shape == (n, WIDTH) and x.dtype == torch.bfloat16

    def record(name, t, rows, width=WIDTH):
        assert name not in calls and t.shape == (rows, width) and t.dtype == x.dtype
        calls[name] = len(t)

    def inspect(name, inputs=WIDTH, outputs=WIDTH):
        def check(module, args, out):
            record(name, args[0], n, inputs)
            assert out.shape == (n, outputs) and out.dtype == x.dtype
        return check

    def enter(module, args, kwargs):
        assert kwargs["cu_seqlens"] is cu and kwargs["position_embeddings"] is position
        hidden = group.expand(args[0]) if short else args[0]
        record("attention", hidden, 2304)
        return (hidden,), kwargs

    def project(module, args):
        record("context", args[0], 2304)
        if group is not None:
            pooled = group.reduce(args[0])
            return (group.expand(pooled) if wide else pooled,)

    with ExitStack() as hooks:
        def observe(module, fn):
            hooks.enter_context(module.register_forward_hook(fn))

        record("block", x, n)
        observe(block.norm1, inspect("norm1"))
        hooks.enter_context(attn.register_forward_pre_hook(enter, with_kwargs=True))
        # The stock attention already read seq_length=2304. Check qkv before
        # re-expansion so the evidence describes the real linear operation.
        if short:
            hooks.enter_context(attn.qkv.register_forward_pre_hook(lambda m, a: (group.pick(a[0]),)))
        observe(attn.qkv, inspect("qkv", outputs=3*WIDTH))
        if short:
            observe(attn.qkv, lambda m, a, y: group.expand(y))
        hooks.enter_context(attn.proj.register_forward_pre_hook(project))
        observe(attn.proj, inspect("proj"))
        observe(block.norm2, inspect("norm2"))
        observe(block.mlp.gate_proj, inspect("gate", outputs=HIDDEN))
        observe(block.mlp.up_proj, inspect("up", outputs=HIDDEN))
        observe(block.mlp.down_proj, inspect("down", inputs=HIDDEN))
        observe(block.mlp, inspect("mlp"))
        out = block(x, cu_seqlens=cu, position_embeddings=position)
    assert tuple(calls) == COLUMNS and out.shape == x.shape and out.dtype == x.dtype
    return out, list(calls.values())


def _prefix(vi, px, grid):
    patch = []
    with vi.patch_embed.register_forward_hook(lambda m, a, y: patch.append(y)):
        x, position, full, local, window = vision.prefix(vi, px, grid)
    original, = patch
    assert x.shape == original.shape == (2304, WIDTH) and x.dtype == original.dtype == torch.bfloat16
    assert full.tolist() == [0, 2304] and local.tolist() == list(range(0, 2305, 64))
    cells, xy = coordinates(24, x.device)
    _exact(window.to(x.device), cells)
    _exact(recover(x, xy, "a"), original)
    phases = vi.rotary_pos_emb(48)[xy].flatten(1).repeat(1, 2)
    assert phases.shape == (2304, WIDTH // HEADS)
    _exact(position[0], phases.cos())
    _exact(position[1], phases.sin())
    hashes = dict(patch=tensor_digest(original), h0=tensor_digest(x), window=tensor_digest(cells),
                  xy=tensor_digest(xy), cos=tensor_digest(position[0]), sin=tensor_digest(position[1]))
    return x, position, full, local, cells.argsort(), hashes


def _forward(vi, px, grid, mode):
    x, position, full, local, inverse, hashes = _prefix(vi, px, grid)
    calls, probes, spans, outputs = [], [], {}, {}

    def run(rows, start, stop, group=None):
        assert len(calls) == start
        for k in range(start+1, stop+1):
            cu = full if k in FULL else local
            rows, observed = _layer(vi.blocks[k-1], rows, cu, position, group, mode == "w")
            calls.append(observed)
            # Fingerprint the first state of each window at every depth.
            probes.append(tensor_digest(rows.reshape(36, -1, WIDTH)[:, 0]))
        return rows

    x = run(x, 0, 8)
    for k in ENTRY:
        start = x
        h = dict(entry=tensor_digest(start))
        if mode == "a":
            x = run(start, k, k+7)
            cert = None
        else:
            group, cert = groups.choose(start, mode, k)
            y0 = group.reduce(start)
            _exact(group.restore(start, y0, y0), start)
            packed = group.expand(y0) if mode == "w" else y0
            raw = run(packed, k, k+7, group)
            y1 = group.pick(raw) if mode == "w" else raw
            if mode == "w":
                _exact(group.expand(y1), raw)
            x = group.restore(start, y0, y1)
            h.update(y0=tensor_digest(y0), y1=tensor_digest(y1))
        assert x.shape == start.shape and x.dtype == start.dtype and torch.isfinite(x).all()
        h["exit"] = tensor_digest(x)
        spans[str(k)] = dict(hashes=h, group=cert, update=_drift(x, start))
        # Re-enter the global block with every original subpatch restored.
        x = run(x, k+7, k+8)
        outputs[f"h{k+8}"] = x.reshape(576, 4, WIDTH).index_select(0, inverse)
    x = run(x, 24, 32)
    outputs["z"] = vi.merger(x).index_select(0, inverse)
    assert outputs["z"].shape == (576, OUTPUT)
    assert all(t.dtype == torch.bfloat16 and torch.isfinite(t).all() for t in outputs.values())
    hashes.update({key: tensor_digest(t) for key, t in outputs.items()})
    proof = dict(grid=grid[0].tolist(), patch=2304, merger=len(x), full=FULL, windows=local.tolist(),
                 dimensions=[WIDTH, HIDDEN, OUTPUT, HEADS], columns=list(COLUMNS), calls=calls,
                 probes=probes, spans=spans, hashes=hashes)
    return outputs, proof


@torch.no_grad()
def encode(vi, pixels):
    if not __debug__:
        raise RuntimeError("Z4 requires assertions")
    px, grid = pixels
    assert grid.tolist() == vision.GRID and px.shape == (2304, 1176) and px.dtype == torch.bfloat16
    assert not vi.training and vi.spatial_merge_unit == 4 and vi.dtype == torch.bfloat16
    assert len(vi.blocks) == 32 and [i+1 for i in vi.fullatt_block_indexes] == FULL
    features, modes = {}, {}
    for m in MODES:
        features[m], modes[m] = _forward(vi, px, grid, m)
    for m, outputs in features.items():
        for ref in ("a", "w"):
            modes[m]["vs_"+ref] = {key: _drift(t, features[ref][key]) for key, t in outputs.items()}
    assert len({p["spans"]["8"]["hashes"]["entry"] for p in modes.values()}) == 1
    assert modes["f"]["spans"]["8"]["group"]["choices"] == modes["w"]["spans"]["8"]["group"]["choices"]
    return features, dict(pixels_sha256=tensor_digest(px), modes=modes)


def _digest(value):
    assert isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


@lru_cache(maxsize=1)
def _layout():
    cells = [24*y+x for top in range(0, 24, 4) for left in range(0, 24, 4)
             for y in range(top, top+4) for x in range(left, left+4)]
    xy = [(2*(c//24)+dy, 2*(c%24)+dx) for c in cells for dy in (0, 1) for dx in (0, 1)]
    return tensor_digest(torch.tensor(cells)), tensor_digest(torch.tensor(xy))


def _check_drift(d, same, rows):
    assert set(d) == {"changed_rows", "relative_l2"}
    changed, rel = d["changed_rows"], d["relative_l2"]
    assert type(changed) is int and 0 <= changed <= rows
    assert type(rel) is float and math.isfinite(rel) and rel >= 0
    # +0 and -0 are equal numerically but may have different SHA-256 digests.
    assert (changed == 0) == (rel == 0) and (not same or changed == 0)


def _cost(p, mode):
    assert p["grid"] == [1, 48, 48] and p["patch"] == p["merger"] == 2304
    assert p["dimensions"] == [WIDTH, HIDDEN, OUTPUT, HEADS]
    assert p["full"] == FULL and p["windows"] == list(range(0, 2305, 64))
    assert p["columns"] == list(COLUMNS) and len(p["calls"]) == len(p["probes"]) == 32
    short_rows = 2304 if mode in ("a", "w") else 1152
    for k, row in enumerate(p["calls"], 1):
        n = short_rows if 9 <= k <= 15 or 17 <= k <= 23 else 2304
        assert row == [n, n, 2304, n, 2304, n, n, n, n, n, n]
        assert all(type(count) is int for count in row)
        _digest(p["probes"][k-1])
    totals = dict(zip(COLUMNS, map(sum, zip(*p["calls"]))))
    return dict(patch=p["patch"], merger=p["merger"], blocks=len(p["calls"]), block_rows=short_rows,
                layer_inputs=totals["block"], attention_rows=totals["attention"],
                qkv_rows=totals["qkv"], proj_rows=totals["proj"], mlp_rows=totals["mlp"])


def validate(info):
    """Check one image on CPU. The a control has zero placeholders for unavailable group fields."""
    if not __debug__:
        raise RuntimeError("Z4 requires assertions")
    _digest(info["pixels_sha256"])
    modes = info["modes"]
    assert set(modes) == set(MODES)
    base = modes["a"]
    fixed = ("patch", "h0", "window", "xy", "cos", "sin")
    assert (base["hashes"]["window"], base["hashes"]["xy"]) == _layout()
    assert base["hashes"]["cos"] != base["hashes"]["sin"]
    costs = {}
    h16_by_window, window_by_h16 = {}, {}
    cell_error, best_error = {}, {}
    for mode in MODES:
        p = modes[mode]
        stats = costs[mode] = _cost(p, mode)
        hashes, spans = p["hashes"], p["spans"]
        assert set(hashes) == set(fixed + TAPS) and set(spans) == {"8", "16"}
        for digest in hashes.values():
            _digest(digest)
        assert all(hashes[key] == base["hashes"][key] for key in fixed)
        assert p["probes"][:8] == base["probes"][:8]
        for k in ENTRY:
            span = spans[str(k)]
            h, cert = span["hashes"], span["group"]
            assert set(h) == ({"entry", "exit"} if mode == "a" else {"entry", "exit", "y0", "y1"})
            for digest in h.values():
                _digest(digest)
            if k == 8:
                assert h["entry"] == base["spans"]["8"]["hashes"]["entry"]
            else:
                # Window -> raster is a bijection, so equality must agree in both orders.
                assert h16_by_window.setdefault(h["entry"], hashes["h16"]) == hashes["h16"]
                assert window_by_h16.setdefault(hashes["h16"], h["entry"]) == h["entry"]
            _check_drift(span["update"], h["entry"] == h["exit"], 2304)
            stats.update({f"h{k}_update_"+key: value for key, value in span["update"].items()})
            if mode == "a":
                assert cert is None
                continue
            fields = groups.validate(cert, mode, k)
            assert cert["width"] == WIDTH
            family = (h["entry"], mode in ("p", "q"))
            assert cell_error.setdefault(h["entry"], fields["cell_sse"]) == fields["cell_sse"]
            assert best_error.setdefault(family, fields["optimal_sse"]) == fields["optimal_sse"]
            if h["y0"] == h["y1"]:
                assert h["entry"] == h["exit"]
            w = modes["w"]["spans"][str(k)]
            # A pair partition can never equal a singleton/triple partition.
            changes = 576 if mode in ("p", "q") else sum(
                i != j for i, j in zip(cert["choices"], w["group"]["choices"]))
            if mode == "f" and h["entry"] == w["hashes"]["entry"]:
                assert changes == 0 and h["y0"] == w["hashes"]["y0"]
            stats[f"h{k}_group_changes_vs_w"] = changes
            stats.update({f"h{k}_"+key: value for key, value in fields.items()})
        for ref in ("a", "w"):
            drift = p["vs_"+ref]
            assert set(drift) == set(TAPS)
            for key, d in drift.items():
                _check_drift(d, hashes[key] == modes[ref]["hashes"][key], 576 if key == "z" else 2304)
                stats.update({f"{key}_vs_{ref}_"+field: value for field, value in d.items()})
    for key in costs["f"]:
        costs["a"].setdefault(key, 0)
    assert all(row.keys() == costs["a"].keys() for row in costs.values())
    return costs
