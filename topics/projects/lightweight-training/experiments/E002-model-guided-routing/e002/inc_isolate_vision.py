"""N10/S9. Keep all ViT rows, partition only the query at each global block.

T and P refer to window IDs in row-major order on the 6x6 lattice. The
permutation is stable within both groups. The original order is restored
before any local attention, comparison or merger. No comparison rows leave
this module. All public feature tensors are in 24x24 raster cell order.
"""
import math
import re

import torch

from . import vision
from .runlog import tensor_digest

ARMS = ("a", "t", "p", "rt", "rp")
GLOBAL = (8, 16, 24, 32)
TAPS = ("h16", "h24", "z")
N, HIDDEN, WIDTH = 2304, 1280, 3584


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _exact(x, y, msg):
    _require(x.shape == y.shape and x.dtype == y.dtype and
             torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)), msg)


def _regions(truth, placebo):
    t, p = sorted(truth), sorted(placebo)
    _require(0 < len(t) == len(p) < 18 and len(set(t + p)) == 2 * len(t)
             and all(type(i) is int and 0 <= i < 36 for i in t + p), "invalid forbidden windows")
    outside = [i for i in range(576) if 6*(i//96) + (i%24)//4 not in t + p]
    return {"a": [], "t": t, "p": p}, outside


def _geometry(ad, forbidden):
    # Index from the packed rows back into the original window-ordered tensor.
    offset = N if ad else 0
    windows = forbidden + [i for i in range(36) if i not in forbidden]
    order = list(range(offset//64)) + [offset//64 + i for i in windows]
    rows = (64*torch.tensor(order)[:, None] + torch.arange(64)).flatten()
    cu = [0, N, 2*N] if ad else [0, N]
    split = cu[:-1] + [offset + 64*len(forbidden), cu[-1]] if forbidden else cu
    return rows, cu, split


def _layout(position, rows):
    rows = rows.to(position[0].device)
    inverse = rows.argsort()
    moved = tuple(x.index_select(0, rows) for x in position)
    for x, y in zip(position, moved):
        _exact(x, y.index_select(0, inverse), "phase round trip")
    return (rows, inverse, moved), dict(rows=tensor_digest(rows), cos=tensor_digest(moved[0]),
                                       sin=tensor_digest(moved[1]))


def _tail(host, h7, local, position, order, layout, cu, ref):
    """A complete 25-block suffix, with live segmented attention and full-length MLPs."""
    rows, inverse, moved = layout
    x = h7
    out, lengths, boundaries = {}, [], []
    for number in range(8, 33):
        block = host.vi.blocks[number-1]
        lengths.append(len(x))
        if number in GLOBAL:
            packed = x.index_select(0, rows)
            _exact(packed.index_select(0, inverse), x, "global input row round trip")
            y = block(packed, cu_seqlens=cu, position_embeddings=moved)
            boundaries.append(cu.tolist())
            x = y.index_select(0, inverse)
        else:
            x = block(x, cu_seqlens=local, position_embeddings=position)
        _require(x.shape == h7.shape and x.dtype == torch.bfloat16, "changed physical row count or dtype")
        if number in (16, 24):
            key = f"h{number}"
            cells = x.reshape(-1, 4, HIDDEN)
            out[key] = cells[-576:].index_select(0, host.inverse)
            if ref is not None:
                _exact(cells[:576].index_select(0, host.inverse), ref[key], "changed AD support tap")
    if ref is not None:
        _exact(x[:N], ref["pre"], "changed pre-merger support")
        compare = host.vi.compare_visual_encoder(torch.split(x, N))
        _require(compare.shape == (2, 100, WIDTH) and torch.isfinite(compare).all(), "invalid AD comparison")
    z = vision.merge(host.vi, x, order)
    if ref is not None:
        _exact(z[:576], ref["z"], "changed AD support merger")
    out["z"] = z[-576:]
    _require(z.shape == (len(h7)//4, WIDTH) and z.dtype == torch.bfloat16
             and all(torch.isfinite(v).all() for v in out.values()), "invalid visual endpoint")
    return out, dict(lengths=lengths, boundaries=boundaries)


def _audit_zero(original, zero, ids):
    """Check every cell outside the forbidden group, including the other excluded group."""
    result = {}
    for key in TAPS:
        x, y = original[key], zero[key]
        _exact(x[~ids], y[~ids], "leak from isolated window at " + key)
        result[key] = int((x[ids] != y[ids]).flatten(1).any(1).sum())
    return result


def _delta(current, baseline, readable):
    result = {}
    for key in TAPS:
        x, y = current[key], baseline[key]
        err = (x.index_select(0, readable).float() - y.index_select(0, readable).float()).abs()
        changed = err.flatten(1).amax(1) > 0
        # Least significant bit denotes raster cell zero. Excluded cells have zero bits.
        mask = sum(1 << c for c in readable[changed].tolist())
        result[key] = dict(changed_cells=mask.bit_count(), max_abs=float(err.max()),
                           mean_abs=float(err.mean()), bitmap=f"{mask:0144x}")
    return result


@torch.no_grad()
def encode(host, ref_px, qry_px, ad, truth, placebo, ledger=None):
    """Return (stock AD support z or None, five dicts of full query rasters, JSON trace).

    Native support has its own one-image call in the caller. Each AD suffix
    retains the entire first image. rt/rp use the t/p permutation with stock
    boundaries. zt/zp are audit-only repeats after zeroing all forbidden H7 rows.
    """
    groups, outside = _regions(truth, placebo)
    vi = host.vi
    _require(type(ad) is bool and len(vi.blocks) == 32 and vi.spatial_merge_unit == 4
             and [i+1 for i in vi.fullatt_block_indexes] == list(GLOBAL), "unexpected vision tower")
    for item in ([ref_px, qry_px] if ad else [qry_px]):
        _require(item is not None and item[0].shape == (N, 1176) and item[0].dtype == torch.bfloat16
                 and item[1].tolist() == vision.GRID, "expected one native 672 square image")
    if ad:
        pair = host.pair(ref_px[0], qry_px[0], taps=(7, 16, 24))
        ref, stock = pair["ref"], pair["qry"]
        pixels, grid = torch.cat([ref_px[0], qry_px[0]]), host.grid(2)
    else:
        ref, stock = None, host.features(*qry_px, taps=(7, 16, 24))
        pixels, grid = qry_px
    x, position, full, local, order = vision.prefix(vi, pixels, grid)
    base = torch.arange(576).reshape(6, 4, 6, 4).transpose(1, 2).reshape(-1)
    expected = torch.cat([base, base+576]) if ad else base
    _require(torch.equal(order.cpu(), expected) and torch.equal(host.inverse.cpu(), base.argsort())
             and local.tolist() == list(range(0, len(x)+1, 64)) and full.tolist() == _geometry(ad, [])[1]
             and local.dtype == full.dtype == torch.int32 and len(position) == 2
             and all(len(v) == len(x) for v in position), "unexpected native geometry")
    h7 = vision.blocks(vi, x, 0, 7, full, local, position)
    _require(h7.shape == (len(pixels), HIDDEN) and h7.dtype == torch.bfloat16, "invalid H7")
    for h, f in zip(h7.split(N), [ref, stock] if ad else [stock]):
        _exact(h.reshape(576, 4, HIDDEN).index_select(0, host.inverse), f["h7"], "stock H7 drift")

    ref_z = ref["z"] if ad else None
    trace = dict(local=local.tolist(), order=tensor_digest(order), h7=tensor_digest(h7),
                 ref_z=tensor_digest(ref_z) if ad else None, layouts={}, runs={}, zero={}, hashes={})
    readable = torch.tensor(outside, device=x.device)
    arms = {}
    for arm, forbidden in groups.items():
        rows, cu, split = _geometry(ad, forbidden)
        layout, trace["layouts"][arm] = _layout(position, rows)
        parts = torch.tensor(split, device=x.device, dtype=torch.int32)
        args = local, position, order, layout

        arms[arm], trace["runs"][arm] = _tail(host, h7, *args, parts, ref)
        if arm == "a":
            for key in TAPS:
                _exact(arms[arm][key], stock[key], "stock replay drift at " + key)
            continue

        _require(cu == full.tolist(), "wrong reorder-only segmentation")
        arms["r"+arm], trace["runs"]["r"+arm] = _tail(host, h7, *args, full, ref)

        # The first query segment in packed order contains just the forbidden rows.
        erased = h7.clone()
        ids = layout[0][len(x)-N:split[-2]]
        erased.index_fill_(0, ids, 0)
        changed = (h7 != erased).any(1)
        test = torch.zeros_like(changed)
        test[ids] = True
        _require(torch.equal(changed, test), "wrong or inert H7 zero dose")
        cells = test[-N:].reshape(576, 4).index_select(0, host.inverse)
        _require(torch.equal(cells.all(1), cells.any(1)), "partial merger cell")
        zero, trace["runs"]["z"+arm] = _tail(host, erased, *args, parts, ref)
        trace["zero"][arm] = dict(changed_rows=int(changed.sum()), erased_h7=tensor_digest(erased),
                                  inside=_audit_zero(arms[arm], zero, cells[:, 0]),
                                  exact_outside=int((~cells[:, 0]).sum()))

    trace["hashes"] = {k: {tap: tensor_digest(arms[k][tap]) for tap in TAPS} for k in ARMS}
    trace["delta"] = {k: _delta(arms[k], arms["a"], readable) for k in ARMS[1:]}
    trace["cut_vs_reorder"] = {k: _delta(arms[k], arms["r"+k], readable) for k in ("t", "p")}
    check_trace(trace, ad, truth, placebo)
    if ledger is not None:
        ledger.add(**{"paired_tower" if ad else "query_vision": 1}, geometry_prefix=1,
                   replay_blocks=182, replay_merger=7, replay_compare=7 if ad else 0)
    return ref_z, {k: arms[k] for k in ARMS}, trace


def check_trace(trace, ad, truth, placebo):
    """Reconstruct the physical layout and audit dose, exposed set and replay counts offline."""
    groups, outside = _regions(truth, placebo)
    n = N * (1 + int(ad))
    raster = sorted(range(576), key=lambda c: (c//96, c%24//4))
    order = torch.tensor(raster + ([i+576 for i in raster] if ad else []))
    _require(trace["order"] == tensor_digest(order) and trace["local"] == list(range(0, n+1, 64)),
             "wrong native layout")
    _require(set(trace["runs"]) == set(ARMS) | {"zt", "zp"} and set(trace["hashes"]) == set(ARMS)
             and set(trace["zero"]) == {"t", "p"} and set(trace["layouts"]) == set(groups), "arm coverage")
    hashes = [trace["h7"]]
    if ad:
        hashes.append(trace["ref_z"])
    else:
        _require(trace["ref_z"] is None, "native support inside query call")
    for arm, forbidden in groups.items():
        layout = trace["layouts"][arm]
        rows, cu, split = _geometry(ad, forbidden)
        _require(layout["rows"] == tensor_digest(rows), "wrong physical window order")
        hashes.extend((layout["cos"], layout["sin"]))
        for key in ([arm] if arm == "a" else [arm, "r"+arm, "z"+arm]):
            expected = cu if key.startswith("r") else split
            _require(trace["runs"][key] == dict(lengths=[n]*25, boundaries=[expected]*4),
                     "wrong block lengths or boundaries")
        if forbidden:
            z = trace["zero"][arm]
            count = 16 * len(forbidden)
            _require(z["changed_rows"] == 4*count and z["exact_outside"] == 576-count
                     and z["erased_h7"] != trace["h7"] and set(z["inside"]) == set(TAPS)
                     and all(0 < v <= count for v in z["inside"].values()), "bad H7 zero witness")
            hashes.append(z["erased_h7"])
    for features in trace["hashes"].values():
        _require(set(features) == set(TAPS), "missing feature tap")
        hashes.extend(features.values())
    _require(all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes), "bad hash")
    allowed = sum(1 << c for c in outside)
    for name, arms in (("delta", ARMS[1:]), ("cut_vs_reorder", ("t", "p"))):
        _require(set(trace[name]) == set(arms), "missing deltas")
        for arm, features in trace[name].items():
            _require(set(features) == set(TAPS), "missing delta tap")
            for key, d in features.items():
                _require(re.fullmatch("[0-9a-f]{144}", d["bitmap"]), "bad cell bitmap")
                bits = int(d["bitmap"], 16)
                _require(not bits & ~allowed and bits.bit_count() == d["changed_cells"]
                         and 0 <= d["mean_abs"] <= d["max_abs"] and math.isfinite(d["max_abs"])
                         and bool(bits) == bool(d["max_abs"]), "invalid readable delta")
                base = "a" if name == "delta" else "r"+arm
                if bits:
                    _require(trace["hashes"][arm][key] != trace["hashes"][base][key], "unchanged endpoint")
