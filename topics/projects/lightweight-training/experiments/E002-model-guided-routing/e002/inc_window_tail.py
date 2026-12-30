"""S5. Physically compact Qwen's final seven local blocks after routing at H24.

The prefix and every user-facing tap are in raster order. Only attention and the
merger use native window order. A trace records the input row count at each
block call, then at the merger for the three kinds of final global attention.
Only audit() accepts the dense, independently computed query trajectory.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import vision
from .runlog import tensor_digest


@dataclass(frozen=True)
class State:
    h16: torch.Tensor
    h24: torch.Tensor
    order: torch.Tensor
    position: tuple[torch.Tensor, torch.Tensor]
    info: dict


@dataclass(frozen=True)
class _Local:
    cells: torch.Tensor             # requested raster IDs in caller order
    windows: torch.Tensor           # sorted native window IDs
    rows: torch.Tensor              # compact row -> original window-ordered patch
    selected: torch.Tensor          # requested cell -> compact merger index
    position: tuple[torch.Tensor, torch.Tensor]
    h31: torch.Tensor               # compact window order


@dataclass(frozen=True)
class Tail:
    sparse: torch.Tensor
    support: torch.Tensor
    local: _Local
    mixed_h31: torch.Tensor
    info: dict


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _hashes(**items):
    return {name: tensor_digest(value) for name, value in items.items()}


def _blocks(vi, hidden, first, last, cu, cu_window, position, trace):
    for number in range(first, last+1):
        segment = cu if number-1 in vi.fullatt_block_indexes else cu_window
        trace.append(len(hidden))
        hidden = vi.blocks[number-1](hidden, cu_seqlens=segment, position_embeddings=position)
    return hidden


@torch.no_grad()
def begin(host, pixels, record=True):
    """Stop at H24. Use record=False for the sparse-only path without audit hashes."""
    px, grid = pixels
    vi = host.vi
    _require(px.shape == (2304, 1176) and px.dtype == torch.bfloat16 and grid.tolist() == vision.GRID,
             "expected one native 672 square image")
    _require(vi.spatial_merge_unit == 4 and len(vi.blocks) == 32
             and list(vi.fullatt_block_indexes) == [7, 15, 23, 31], "unexpected tower")
    x, pos, cu, local, order = vision.prefix(vi, px, grid)
    expected = torch.arange(576).reshape(6, 4, 6, 4).transpose(1, 2).reshape(-1)
    _require(torch.equal(order.cpu(), expected) and local.tolist() == list(range(0, 2305, 64))
             and cu.tolist() == [0, 2304], "unexpected window geometry")
    order = order.to(x.device)
    _require(torch.equal(order.argsort(), host.inverse), "host and native order disagree")
    trace = []
    x = _blocks(vi, x, 1, 16, cu, local, pos, trace)
    h16 = x.reshape(576, 4, 1280).index_select(0, host.inverse)
    x = _blocks(vi, x, 17, 24, cu, local, pos, trace)
    h24 = x.reshape(576, 4, 1280).index_select(0, host.inverse)
    info = dict(traces=dict(prefix=trace))
    if record:
        _require(all(t.dtype == torch.bfloat16 and torch.isfinite(t).all() for t in (h16, h24)),
                 "invalid prefix features")
        info["hashes"] = _hashes(h16=h16, h24=h24, window_index=order, cos=pos[0], sin=pos[1],
                                 cu=cu, cu_window=local)
    return State(h16, h24, order, pos, info)


def _compact(host, state, cells, trace):
    device = state.order.device
    ids = torch.as_tensor(cells, device=device)
    _require(ids.ndim == 1 and ids.dtype in (torch.int32, torch.int64) and 0 < len(ids) <= 576,
             "expected a vector of raster cell IDs")
    ids = ids.long().clone()
    _require(bool(((0 <= ids) & (ids < 576)).all()) and len(torch.unique(ids)) == len(ids),
             "invalid or repeated cell")
    slots = host.inverse.index_select(0, ids)
    windows = torch.unique(slots // 16, sorted=True)
    offsets = (16*windows[:, None] + torch.arange(16, device=device)).flatten()
    rows = (4*offsets[:, None] + torch.arange(4, device=device)).flatten()
    order = state.order.index_select(0, offsets)
    selected = 16*torch.searchsorted(windows, slots // 16) + slots % 16
    _require(torch.equal(order.index_select(0, selected), ids), "wrong compact merger coordinates")
    x = state.h24.index_select(0, order).reshape(len(rows), -1)
    pos = tuple(t.index_select(0, rows) for t in state.position)
    local = torch.arange(0, len(rows)+1, 64, device=device, dtype=torch.int32)
    h31 = _blocks(host.vi, x, 25, 31, None, local, pos, trace)
    return _Local(ids, windows, rows, selected, pos, h31)


def _finish(vi, h31, position, selected, trace):
    """One global attention sequence over the rows actually supplied to H32."""
    cu = torch.tensor([0, len(h31)], device=h31.device, dtype=torch.int32)
    h32 = _blocks(vi, h31, 32, 32, cu, None, position, trace)
    trace.append(len(h32))
    z = vi.merger(h32)
    _require(z.shape == (len(h31)//4, 3584) and z.dtype == torch.bfloat16, "unexpected merger")
    return z.index_select(0, selected)


@torch.no_grad()
def sparse(host, state, cells):
    """Only the compact path, with no support fill, comparison, or digests."""
    local = _compact(host, state, cells, [])
    return _finish(host.vi, local.h31, local.position, local.selected, [])


def _fill(host, state, local, outside, trace):
    """Take untouched windows in raster order and scatter compact H31 into a private copy."""
    _require(outside.shape == (576, 4, 1280) and outside.dtype == torch.bfloat16
             and outside.device == state.order.device, "expected raster H31")
    mixed = outside.index_select(0, state.order).reshape(2304, -1)
    mixed.index_copy_(0, local.rows, local.h31)
    _require(torch.equal(mixed.index_select(0, local.rows), local.h31), "H31 scatter mismatch")
    selected = host.inverse.index_select(0, local.cells)
    z = _finish(host.vi, mixed, state.position, selected, trace)
    return z, mixed


@torch.no_grad()
def candidates(host, state, cells, support_h31):
    """Share only the compact H25–31 between two heads. Support comes from a separate normal image."""
    traces = dict(local=[], sparse=[], support=[])
    local = _compact(host, state, cells, traces["local"])
    small = _finish(host.vi, local.h31, local.position, local.selected, traces["sparse"])
    filled, mixed = _fill(host, state, local, support_h31, traces["support"])
    _require(all(torch.isfinite(t).all() for t in (mixed, small, filled)), "invalid tail values")
    hashes = _hashes(cells=local.cells, rows=local.rows, selected=local.selected,
                     cos=local.position[0], sin=local.position[1], h31=local.h31,
                     support_h31=support_h31, mixed_h31=mixed, sparse=small, support=filled)
    info = dict(cells=local.cells.tolist(), windows=local.windows.tolist(), n_windows=len(local.windows),
                traces=traces, hashes=hashes)
    return Tail(small, filled, local, mixed, info)


def _delta(actual, expected):
    _require(actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16,
             "mismatched comparison")
    diff = (actual.float() - expected.float()).abs()
    peak = float(diff.max()) if diff.numel() else 0.
    _require(peak < float("inf"), "nonfinite difference")
    changed = diff != 0
    return dict(max_abs=peak, changed=int(changed.sum()), total=changed.numel(),
                changed_rows=int(changed.any(-1).sum()))


def _exact(actual, expected, name):
    delta = _delta(actual, expected)
    _require(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)),
             f"full replay drift at {name}: {delta}")
    return delta


@torch.no_grad()
def audit(host, state, tail, full):
    """Compare with independent host.features(*pixels, taps=(16,24,31)). Never used by candidates."""
    traces = dict(control=[], all_local=[], all=[])
    local = tail.local
    info = dict(traces=traces)
    for name in ("h16", "h24"):
        info[name] = _exact(getattr(state, name).flatten(0, 1), full[name].flatten(0, 1), name)
    dense = full["h31"].index_select(0, state.order).reshape(2304, -1)
    baseline = full["z"].index_select(0, local.cells)
    control, mixed = _fill(host, state, local, full["h31"], traces["control"])
    info["h31"] = _delta(local.h31, dense.index_select(0, local.rows))
    # Both global inputs must agree on every kept row. Measure the support replacement
    # only on the complement, before H32 can mix all positions.
    outside = torch.ones(2304, device=state.order.device, dtype=torch.bool)
    outside[local.rows] = False
    _require(torch.equal(tail.mixed_h31[~outside], mixed[~outside])
             and torch.equal(mixed[outside], dense[outside]), "wrong H31 replacement region")
    info["support_outer_h31"] = _delta(tail.mixed_h31[outside], mixed[outside])
    info["control"] = _delta(control, baseline)
    for name in ("sparse", "support"):
        info[name] = _delta(getattr(tail, name), baseline)
        info[name+"_vs_control"] = _delta(getattr(tail, name), control)

    # Run the identical gather, local, global and restore path with every raster ID.
    ids = torch.arange(576, device=state.order.device)
    replay = _compact(host, state, ids, traces["all_local"])
    _require(all(torch.equal(a, b) for a, b in zip(replay.position, state.position)), "RoPE drift")
    info["all_h31"] = _exact(replay.h31, dense, "H31")
    z = _finish(host.vi, replay.h31, replay.position, replay.selected, traces["all"])
    info["all_z"] = _exact(z, full["z"], "z")
    # full/all hashes use the raster convention of host.features. Mixed inputs
    # use native attention order so the support and control traces are comparable.
    raster = replay.h31.reshape(576, 4, -1).index_select(0, host.inverse)
    info["hashes"] = _hashes(full_h31=full["h31"], full_z=full["z"], baseline=baseline,
                             control_h31=mixed, control=control, all_h31=raster, all_z=z)
    return control, info
