"""S10. Share the stock tower, H7, and A/T/RT replays across all P for one query.

Each trial is an S9 certificate, including deltas restricted to that trial's U.
Only complete query z rasters leave this module. Callers must treat tensors as
read-only since identical arms share storage.
"""
import math
import re

import torch

from . import inc_isolate_vision as iso, vision
from .inc_isolate_vision import ARMS, N, TAPS, _exact, _require
from .runlog import tensor_digest


def _windows(ids):
    _require(isinstance(ids, (list, tuple)) and 1 <= len(ids) <= 12
             and all(type(i) is int and 0 <= i < 36 for i in ids)
             and len(set(ids)) == len(ids), "invalid window group")
    return tuple(sorted(ids))


def _groups(ad, placebos):
    _require(type(ad) is bool and isinstance(placebos, list) and placebos, "expected placebo list")
    return [_windows(p) for p in placebos]


def _design(ad, truth, placebos):
    t = _windows(truth)
    ps = _groups(ad, placebos)
    _require(all(set(t).isdisjoint(p) for p in ps), "intersecting T and P")
    return t, ps


def _outside(t, p):
    blocked = set(t+p)
    return [i for i in range(576) if 6*(i//96) + (i%24)//4 not in blocked]


def counts(ad, placebos):
    """One stock call plus a prefix and 25-block suffixes, including H7 zero audits."""
    n = 4 + 3*len(set(_groups(ad, placebos)))
    return {"paired_tower" if ad else "query_vision": 1, "geometry_prefix": 1,
            "replay_blocks": 7 + 25*n, "replay_merger": n, "replay_compare": n if ad else 0}


def _erase(h7, inverse, rows, split, forbidden):
    ids = rows[len(h7)-N:split[-2]]
    erased = h7.clone().index_fill_(0, ids, 0)
    changed = (h7 != erased).any(1)
    expected = torch.zeros_like(changed)
    for w in forbidden:
        start = len(h7)-N + 64*w
        expected[start:start+64] = True
    _require(torch.equal(changed, expected), "wrong or inert H7 zero dose")
    cells = changed[-N:].reshape(576, 4).index_select(0, inverse)
    _require(torch.equal(cells.all(1), cells.any(1)), "partial merger cell")
    return erased, cells[:, 0], int(changed.sum())


@torch.no_grad()
def encode(host, ref_px, qry_px, ad, truth, placebos):
    """Return AD support z (else None), five full query z rasters per P, and JSON evidence."""
    t, ps = _design(ad, truth, placebos)
    vi = host.vi
    _require(len(vi.blocks) == 32 and vi.spatial_merge_unit == 4
             and [i+1 for i in vi.fullatt_block_indexes] == list(iso.GLOBAL), "unexpected vision tower")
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
             and local.tolist() == list(range(0, len(x)+1, 64)) and full.tolist() == iso._geometry(ad, [])[1]
             and local.dtype == full.dtype == torch.int32 and len(position) == 2
             and all(len(v) == len(x) for v in position), "unexpected native geometry")
    h7 = vision.blocks(vi, x, 0, 7, full, local, position)
    _require(h7.shape == (len(pixels), iso.HIDDEN) and h7.dtype == torch.bfloat16, "invalid H7")
    for h, f in zip(h7.split(N), [ref, stock] if ad else [stock]):
        _exact(h.reshape(576, 4, iso.HIDDEN).index_select(0, host.inverse), f["h7"], "stock H7 drift")

    actual = {"paired_tower" if ad else "query_vision": 1, "geometry_prefix": 1,
              "replay_blocks": 7, "replay_merger": 0, "replay_compare": 0}

    def replay(arm, forbidden, frame):
        rows, cu, split = iso._geometry(ad, list(forbidden))
        layout, frame["layouts"][arm] = iso._layout(position, rows)
        parts = torch.tensor(split, device=x.device, dtype=torch.int32)

        def tail(name, hidden, ends):
            features, run = iso._tail(host, hidden, local, position, order, layout, ends, ref)
            frame["runs"][name] = run
            actual["replay_blocks"] += len(run["lengths"])
            actual["replay_merger"] += 1
            actual["replay_compare"] += int(ad)
            return features

        cut = tail(arm, h7, parts)
        out = {arm: cut}
        if not forbidden:
            for key in TAPS:
                _exact(cut[key], stock[key], "stock replay drift at " + key)
        else:
            _require(cu == full.tolist(), "wrong reorder-only segmentation")
            out["r"+arm] = tail("r"+arm, h7, full)
            erased, cells, changed = _erase(h7, host.inverse, layout[0], split, forbidden)
            zero = tail("z"+arm, erased, parts)
            frame["zero"][arm] = dict(changed_rows=changed, erased_h7=tensor_digest(erased),
                                       inside=iso._audit_zero(cut, zero, cells),
                                       exact_outside=int((~cells).sum()))
        for k, features in out.items():
            frame["hashes"][k] = {tap: tensor_digest(features[tap]) for tap in TAPS}
        return out

    ref_z = ref["z"] if ad else None
    shared = dict(local=local.tolist(), order=tensor_digest(order), h7=tensor_digest(h7),
                  ref_z=tensor_digest(ref_z) if ad else None, layouts={}, runs={}, zero={}, hashes={})
    common = replay("a", (), shared)
    common.update(replay("t", t, shared))

    def trial(p):
        # H16/H24 for P and RP can be dropped immediately after measuring this U.
        frame = {k: v.copy() if isinstance(v, dict) else v for k, v in shared.items()}
        features = {**common, **replay("p", p, frame)}
        readable = torch.tensor(_outside(t, p), device=x.device)
        frame["delta"] = {k: iso._delta(features[k], features["a"], readable) for k in ARMS[1:]}
        frame["cut_vs_reorder"] = {k: iso._delta(features[k], features["r"+k], readable)
                                   for k in ("t", "p")}
        return {k: features[k]["z"] for k in ARMS}, frame

    unique = {p: trial(p) for p in dict.fromkeys(ps)}
    trace = dict(trials=[unique[p][1] for p in ps], counts=actual)
    check_trace(trace, ad, truth, placebos)
    return ref_z, [unique[p][0] for p in ps], trace


def _check_trial(frame, ad, t, p, phases):
    """Check the S9 schema with separate segment sizes for T and P."""
    n = N * (1 + int(ad))
    raster = sorted(range(576), key=lambda c: (c//96, c%24//4))
    order = torch.tensor(raster + ([i+576 for i in raster] if ad else []))
    _require(frame["order"] == tensor_digest(order) and frame["local"] == list(range(0, n+1, 64)),
             "wrong native layout")
    _require(set(frame["runs"]) == set(ARMS) | {"zt", "zp"} and set(frame["hashes"]) == set(ARMS)
             and set(frame["zero"]) == {"t", "p"} and set(frame["layouts"]) == {"a", "t", "p"},
             "arm coverage")
    hashes = [frame["h7"]]
    if ad:
        hashes.append(frame["ref_z"])
    else:
        _require(frame["ref_z"] is None, "native support inside query call")
    for arm, forbidden in (("a", ()), ("t", t), ("p", p)):
        layout = frame["layouts"][arm]
        rows, cu, split = iso._geometry(ad, list(forbidden))
        _require(layout["rows"] == tensor_digest(rows) and phases.setdefault(layout["rows"], layout) == layout,
                 "wrong physical window order or inconsistent phases")
        hashes.extend((layout["cos"], layout["sin"]))
        for k in ([arm] if not forbidden else [arm, "r"+arm, "z"+arm]):
            expected = cu if k.startswith("r") else split
            _require(frame["runs"][k] == dict(lengths=[n]*25, boundaries=[expected]*4),
                     "wrong block lengths or boundaries")
        if forbidden:
            z = frame["zero"][arm]
            count = 16 * len(forbidden)
            _require(z["changed_rows"] == 4*count and z["exact_outside"] == 576-count
                     and z["erased_h7"] != frame["h7"] and set(z["inside"]) == set(TAPS)
                     and all(type(v) is int and 0 < v <= count for v in z["inside"].values()),
                     "bad H7 zero witness")
            hashes.append(z["erased_h7"])
    for features in frame["hashes"].values():
        _require(set(features) == set(TAPS), "missing feature tap")
        hashes.extend(features.values())
    _require(all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes), "bad hash")
    allowed = sum(1 << c for c in _outside(t, p))
    for name, arms in (("delta", ARMS[1:]), ("cut_vs_reorder", ("t", "p"))):
        _require(set(frame[name]) == set(arms), "missing deltas")
        for arm, features in frame[name].items():
            _require(set(features) == set(TAPS), "missing delta tap")
            for key, d in features.items():
                _require(re.fullmatch("[0-9a-f]{144}", d["bitmap"]), "bad cell bitmap")
                bits = int(d["bitmap"], 16)
                _require(not bits & ~allowed and bits.bit_count() == d["changed_cells"]
                         and 0 <= d["mean_abs"] <= d["max_abs"] and math.isfinite(d["max_abs"])
                         and bool(bits) == bool(d["max_abs"]), "invalid readable delta")
                base = "a" if name == "delta" else "r"+arm
                if bits:
                    _require(frame["hashes"][arm][key] != frame["hashes"][base][key], "unchanged endpoint")
    # Among A, cut and reorder, a cell cannot differ in exactly one pair.
    for arm in ("t", "p"):
        for key in TAPS:
            a = int(frame["delta"][arm][key]["bitmap"], 16)
            b = int(frame["delta"]["r"+arm][key]["bitmap"], 16)
            c = int(frame["cut_vs_reorder"][arm][key]["bitmap"], 16)
            _require(not ((a ^ b) & ~c or c & ~(a | b)), "inconsistent comparison bitmaps")
    return allowed


def check_trace(trace, ad, truth, placebos):
    """Offline audit. The caller compares the original trial to the frozen S9 certificate."""
    t, ps = _design(ad, truth, placebos)
    _require(trace["counts"] == counts(ad, placebos) and len(trace["trials"]) == len(ps), "replay count")
    seen, phases, changes = {}, {}, {}
    covered = 0
    first = trace["trials"][0]
    for frame, p in zip(trace["trials"], ps):
        if p in seen:
            _require(frame == seen[p], "different trace for repeated P")
            continue
        seen[p] = frame
        allowed = _check_trial(frame, ad, t, p, phases)
        _require(all(frame[k] == first[k] for k in ("h7", "ref_z"))
                 and all(frame["hashes"][k] == first["hashes"][k] for k in ("a", "t", "rt"))
                 and frame["zero"]["t"] == first["zero"]["t"], "changed shared replay")
        # T and RT do not depend on P. Any cell readable in both trials must agree.
        for name, arm in (("delta", "t"), ("delta", "rt"), ("cut_vs_reorder", "t")):
            for tap, d in frame[name][arm].items():
                key = name, arm, tap
                old, bits = changes.get(key, 0), int(d["bitmap"], 16)
                _require(not (bits ^ old) & covered & allowed, "changed shared U bitmap")
                changes[key] = old | bits
        covered |= allowed
