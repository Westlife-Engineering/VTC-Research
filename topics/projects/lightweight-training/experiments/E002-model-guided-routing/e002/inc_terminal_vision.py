"""M9. Read block 32 once, then replay only the merger on edited query rows.

h31, h32, the norm2 input and all distance maps use raster cell order.
The native merger always sees complete images in its original window order.
"""
import base64
from contextlib import ExitStack
import hashlib
import math
import re

import numpy as np
import torch
import torch.nn.functional as F

from .runlog import tensor_digest

TAPS = (16, 24, 31, 32)
MODES = ("a",) + tuple(f"{component}{k}" for component in "AFJ" for k in range(4))
DISTANCE_ORDER = ("H31", "H32", *MODES[1:])
WINDOW = torch.arange(576).reshape(6, 4, 6, 4).transpose(1, 2).reshape(-1)
BF = torch.bfloat16


def _exact(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == BF
    assert torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def _layout(ad, cells):
    assert type(ad) is bool and isinstance(cells, list) and len(cells) == 12
    assert all(type(i) is int and 0 <= i < 576 for i in cells) and cells == sorted(set(cells))
    return dict(ad=ad, cells=cells.copy(), window_sha256=tensor_digest(WINDOW),
                window_cells=WINDOW.argsort()[cells].tolist(), distance_order=list(DISTANCE_ORDER),
                slots={m: [(s-int(m[1])) % 4 for s in range(4)] for m in MODES[1:]})


def _summary(features):
    return {key: tensor_digest(features[key]) for key in ("h16", "h24", "h31", "h32", "z")}


def _read(host, ad, pixels, query, ref, hooks):
    """Watch both native residual additions. Any subsequent block call is an error."""
    vi = host.vi
    assert len(vi.blocks) == 32 and vi.spatial_merge_unit == 4
    last = vi.blocks[-1]
    assert not last.training and not vi.merger.training
    found = {}

    def remember(name, tensor):
        assert name not in found and tensor.shape == (2304*(1+ad), 1280) and tensor.dtype == BF
        found[name] = tensor

    def capture_x(module, args, kwargs):
        remember("x", args[0] if args else kwargs["hidden_states"])

    hooks.enter_context(last.register_forward_pre_hook(capture_x, with_kwargs=True))
    hooks.enter_context(last.attn.register_forward_hook(lambda m, a, t: remember("attn", t)))
    hooks.enter_context(last.norm2.register_forward_pre_hook(lambda m, a: remember("y", a[0])))
    hooks.enter_context(last.mlp.register_forward_hook(lambda m, a, t: remember("mlp", t)))
    compare = {}
    with vi.merger.register_forward_pre_hook(lambda m, a: remember("pre", a[0])):
        if ad:
            assert ref is None
            pair = host.pair(pixels[0], query[0], taps=TAPS)
            ref, live = pair["ref"], pair["qry"]
            for key in ("cmp_ref", "cmp_qry"):
                t = pair[key]
                assert t.shape == (100, 3584) and t.dtype == BF and torch.isfinite(t).all()
                compare[key] = tensor_digest(t)
        else:
            live = host.features(*query, taps=TAPS)
    assert list(found) == ["x", "attn", "y", "mlp", "pre"]
    _exact(found["x"] + found["attn"], found["y"])
    _exact(found["y"] + found["mlp"], found["pre"])
    for i, features in enumerate((ref, live) if ad else (live,)):
        section = slice(2304*i, 2304*(i+1))
        for name, key in (("x", "h31"), ("pre", "h32")):
            raster = found[name][section].view(576, 4, 1280).index_select(0, host.inverse)
            _exact(raster, features[key])
        if ad:
            _exact(features["pre"], found["pre"][section])
    y = found["y"][-2304:].view(576, 4, 1280).index_select(0, host.inverse)
    # Keep the single-call guards installed during replays without retaining
    # the original attention/MLP tensors until the last replay finishes.
    found.update(dict.fromkeys(found))
    return ref, live, y, compare


def _norm(delta):
    return delta.flatten(1).norm(dim=1)


def _dose(before, target, actual, true):
    """Per-cell L2 over four slots and all channels, then relative RMS over cells.

    For a zero true dose the relative error is undefined. Count those cells
    separately, including how often a shift moved an originally unmoved cell.
    """
    ok = true > 0
    err = torch.where(ok, actual / true - 1, 0.)
    pre = torch.where(target > 0, before / target - 1, 0.)
    pre_zero_moved = ((target == 0) & (before != 0)).sum()
    return dict(l2=actual.norm(), changed=(actual > 0).sum(), zero_true=(~ok).sum(),
                zero_moved=((~ok) & (actual > 0)).sum(), pre_zero_moved=pre_zero_moved,
                pre_max_abs_rel=pre.abs().max(), max_abs_rel=err.abs().max(),
                rms_rel=(err.square().sum()/ok.sum().clamp_min(1)).sqrt())


def _edits(x, y, z, selected, doses, local=None):
    """Use realized BF16 residual endpoints. Never feed edits back into a block."""
    x, y, z = x.float(), y.float(), z.float()
    for name, end, start in (("A", y, x), ("F", z, y), ("J", z, x)):
        delta = end - start
        centered = delta - delta.mean(1, keepdim=True)
        target = _norm(centered)
        for shift in range(4):
            mode = f"{name}{shift}"
            move = centered.roll(shift, dims=1)
            new = (z - move).to(BF)
            before, actual = _norm(move), _norm(z - new.float())
            if local is not None:
                local.append(torch.stack((actual, (z-new.float()).mean(1).norm(dim=-1))))
            if shift == 0:
                true = actual
            values = before, target, actual, true
            doses[mode] = dict(all=_dose(*values),
                               selected=_dose(*(v.index_select(0, selected) for v in values)))
            yield mode, new


def _numbers(doses):
    # Transfer scalar diagnostics together rather than synchronizing every statistic.
    groups = [g for item in doses.values() for g in item.values()]
    values = iter(torch.stack([v.float() for g in groups for v in g.values()]).tolist())
    for group in groups:
        for key, tensor in group.items():
            value = next(values)
            group[key] = value if tensor.is_floating_point() else int(value)


@torch.no_grad()
def encode(host, ad, pixels, query, ref, cells):
    layout = _layout(ad, cells)
    order = WINDOW.to(host.inverse.device)
    assert torch.equal(order.argsort(), host.inverse)
    indices = torch.tensor(cells, device=order.device)
    writes, doses, calls = {}, {}, []

    with ExitStack() as hooks:
        ref, live, y, compare = _read(host, ad, pixels, query, ref, hooks)
        x, z = live["h31"], live["h32"]
        support = ref["h32"].float()
        distances = [1.-F.cosine_similarity(x.float(), ref["h31"].float(), dim=-1)]

        def replay(mode, rows):
            raw = rows.index_select(0, order).reshape(2304, 1280)
            if ad:
                raw = torch.cat((ref["pre"], raw))
            merged = host.vi.merger(raw)
            calls.append(len(raw))
            assert merged.shape == (576*(1+ad), 3584) and merged.dtype == BF
            assert torch.isfinite(merged).all()
            if ad:
                _exact(merged[:576].index_select(0, host.inverse), ref["z"])
            raster = merged[-576:].index_select(0, host.inverse)
            if mode == "a":
                _exact(raster, live["z"])
            writes[mode] = raster.index_select(0, indices)
            distances.append(1.-F.cosine_similarity(rows.float(), support, dim=-1))

        replay("a", z)
        local = []
        for mode, new in _edits(x, y, z, indices, doses, local):
            replay(mode, new)

    _numbers(doses)
    changed = (torch.stack(list(writes.values())) != writes["a"]).any(-1).sum(-1).tolist()
    distances = torch.stack(distances).cpu().numpy().astype("<f4", copy=False)
    assert distances.shape == (14, 576, 4) and np.isfinite(distances).all()
    assert distances.min() >= -2e-6 and distances.max() <= 2.000002
    measured = torch.stack(local).cpu().numpy().astype("<f4", copy=False)
    trace = dict(per_cell=base64.b64encode(measured.tobytes()).decode("ascii"),layout=layout, ref=_summary(ref), live=_summary(live), norm2_input=tensor_digest(y),
                 compare=compare, blocks32=1, residuals_exact=True, replay_exact=True, support_exact=True,
                 merger_rows=calls, doses=doses, changed_rows=dict(zip(writes, changed, strict=True)),
                 distance_sha256=hashlib.sha256(distances).hexdigest(),
                 writes={mode: tensor_digest(w) for mode, w in writes.items()})
    validate(trace, ad, cells)
    return ref, live, writes, distances, trace


def cell_doses(trace):
    data = base64.b64decode(trace["per_cell"], validate=True)
    a = np.frombuffer(data,dtype="<f4").reshape(12,2,576)
    assert np.isfinite(a).all() and (a >= 0).all()
    # Norm of a four-slot mean is bounded by half the joint L2 norm.
    assert (2*a[:,1] <= (1+2e-6)*a[:,0]).all()
    return a


def validate(trace, ad, cells):
    """Check one JSON round trip of the per-view trace. Return flat numeric diagnostics."""
    assert trace["layout"] == _layout(ad, cells)
    assert trace["blocks32"] == 1 and trace["merger_rows"] == [2304*(1+ad)]*len(MODES)
    assert all(trace[k] is True for k in ("residuals_exact", "replay_exact", "support_exact"))
    assert set(trace["compare"]) == ({"cmp_ref", "cmp_qry"} if ad else set())
    assert set(trace["ref"]) == set(trace["live"]) == {"h16", "h24", "h31", "h32", "z"}
    assert set(trace["writes"]) == set(MODES)
    assert set(trace["changed_rows"]) == set(MODES) and trace["changed_rows"]["a"] == 0
    for sha in (*trace["ref"].values(), *trace["live"].values(), *trace["compare"].values(),
                *trace["writes"].values(), trace["norm2_input"], trace["distance_sha256"]):
        assert re.fullmatch("[0-9a-f]{64}", sha)
    assert set(trace["doses"]) == set(MODES[1:])
    per_cell = cell_doses(trace)
    summary = dict(distinct_natural=len(set(trace["writes"].values())))
    counts = {trace["writes"]["a"]: 0}
    for mode, entry in trace["doses"].items():
        changed = trace["changed_rows"][mode]
        assert type(changed) is int and 0 <= changed <= entry["selected"]["changed"]
        assert counts.setdefault(trace["writes"][mode], changed) == changed
        summary[f"{mode}_changed_rows"] = changed
        assert set(entry) == {"all", "selected"}
        for scope, n in (("all", 576), ("selected", 12)):
            d = entry[scope]
            assert set(d) == {"l2", "changed", "zero_true", "zero_moved", "pre_zero_moved",
                              "pre_max_abs_rel", "max_abs_rel", "rms_rel"}
            assert all(type(d[k]) is int for k in ("changed", "zero_true", "zero_moved", "pre_zero_moved"))
            assert all(math.isfinite(v) and v >= 0 for v in d.values())
            assert d["pre_max_abs_rel"] <= 2e-6 and d["pre_zero_moved"] == 0
            assert (d["l2"] > 0) == (d["changed"] > 0) and d["changed"] <= n
            assert d["zero_moved"] <= min(d["changed"],d["zero_true"]) <= n and d["zero_true"] <= n
            assert d["rms_rel"] <= d["max_abs_rel"] * 1.000001
            assert n-d["zero_true"] == trace["doses"][mode[0]+"0"][scope]["changed"]
            if mode[1] == "0":
                assert d["zero_moved"] == d["max_abs_rel"] == 0
            local = per_cell[MODES.index(mode)-1].astype(np.float64)
            if scope=="selected":
                local = local[:,cells]
            t, drift = np.linalg.norm(local,axis=1)
            assert math.isclose(d["l2"],t,rel_tol=2e-6) and d["changed"]==int((local[0]>0).sum())
            summary[f"{mode}_{scope}_mean_fraction"] = 2*drift/t if t else 0.
            summary.update({f"{mode}_{scope}_{key}": value for key, value in d.items()})
    return summary
