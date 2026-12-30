"""V5. Replay four completed global attention writes to whole query windows U.

0 takes the write after projection from S9's split run, 1 from its same-order
unsplit run. This clamps a message already conditioned on that run's history.
The recipient's two residuals, MLP, local windows and merger are evaluated anew.
All non-U rows follow the split run. Only U in ascending raster order is returned.
"""
from contextlib import ExitStack
import math
import re

import torch

from . import inc_isolate_vision as iso, vision
from .inc_isolate_vision import GLOBAL, N, _exact, _require
from .runlog import tensor_digest

BITS = tuple(f"{i:04b}" for i in range(16))
GROUPS = ("t", "p")
STAGES = tuple(k for i in GLOBAL for k in (f"h{i-1}", f"write{i}", f"res{i}", f"h{i}")) + ("norm", "z")
BF = torch.bfloat16


def counts(ad):
    """The stock tower includes its own merger and (AD) comparison call."""
    return {"paired_tower" if ad else "query_vision": 1, "geometry_prefix": 1,
            "replay_blocks": 182 + 2*98, "replay_global_mlp": 2*30,
            "replay_merger": 7 + 2*16, "replay_compare": 39 if ad else 0}


def _indices(ad, truth, placebo):
    """U rows in raster order, addressed in the physical window-ordered tensor."""
    groups, cells = iso._regions(truth, placebo)
    n = N*(1+ad)
    order = torch.arange(576).reshape(6, 4, 6, 4).transpose(1, 2).reshape(-1)
    if ad:
        order = torch.cat((order, order + 576))
    z = torch.tensor(cells)
    u = (4*order.argsort()[z + 576*ad, None] + torch.arange(4)).flatten()
    mask = torch.zeros(n, dtype=torch.bool)
    mask[u] = True
    _require(mask.view(-1, 64).all(1).sum()*64 == len(u), "partial U window")
    blocked = torch.ones(576, dtype=torch.bool)
    blocked[z] = False
    return groups, dict(order=order, u=u, fixed=(~mask).nonzero().flatten(), z=z,
                        blocked=blocked.nonzero().flatten())


def _dose(x, y):
    """FP32 mean over all entries, median of row means (two central rows averaged)."""
    err = (y.float() - x.float()).abs()
    ordered = err.mean(1).sort().values
    mid = len(ordered)//2
    return dict(mean_abs=float(err.mean()), median_abs=float(ordered[mid-1:mid+1].mean()),
                changed_rows=int((err.amax(1) > 0).sum()))


class _Counter:
    def __init__(self):
        self.values = {}

    def add(self, **delta):
        for k, v in delta.items():
            self.values[k] = self.values.get(k, 0) + v


def _capture(host, ref_px, qry_px, ad, truth, placebo, groups, ids, counter):
    """Observe the unmodified S9 forward. Restore packed global rows exactly once."""
    vi = host.vi
    # S9 calls stock, the replay of stock, then cut / reorder / zero for each g.
    # Check actual boundaries, phases, H7, taps and merger against that assignment.
    agenda = ("stock", "a", "t", "rt", "zt", "p", "rp", "zp")
    frames = {name: {} for name in ("t", "rt", "p", "rp")}
    runs, geometry = [], {}
    n = 4*len(ids["order"])
    inverses = {g: iso._geometry(ad, groups[g])[0].argsort().to(ids["u"].device) for g in GROUPS}

    def start(module, args):
        _require(len(runs) < len(agenda), "extra S9 run")
        runs.append(agenda[len(runs)])

    def save(key, value, packed=True):
        arm = runs[-1]
        if arm in frames:
            frame = frames[arm]
            _require(key not in frame and value.shape == (n, iso.HIDDEN) and value.dtype == BF,
                     "unexpected S9 capture " + key)
            frame[key] = value.index_select(0, inverses[arm[-1]]) if packed else value

    def global_block(i):
        def capture(module, args, kwargs, out):
            arm = runs[-1]
            if arm in frames:
                save(f"h{i-1}", args[0])
                save(f"h{i}", out)
                cu, pos = kwargs["cu_seqlens"], kwargs["position_embeddings"]
                _require(geometry.setdefault(arm, (cu, pos))[0] is cu and geometry[arm][1] is pos,
                         "global layout drift")
        return capture

    def local(module, args, kwargs):
        if runs[-1] in frames:
            cu, pos = kwargs["cu_seqlens"], kwargs["position_embeddings"]
            _require(geometry.setdefault("local", (cu, pos))[0] is cu and geometry["local"][1] is pos,
                     "local layout drift")

    def compare(module, args, out):
        if runs[-1] in frames:
            frames[runs[-1]]["compare"] = out

    with ExitStack() as hooks:
        hooks.enter_context(vi.blocks[7].register_forward_pre_hook(start))
        hooks.enter_context(vi.blocks[8].register_forward_pre_hook(local, with_kwargs=True))
        for i in GLOBAL:
            block = vi.blocks[i-1]
            hooks.enter_context(block.attn.proj.register_forward_hook(
                lambda m, a, y, i=i: save(f"write{i}", y)))
            hooks.enter_context(block.norm2.register_forward_pre_hook(
                lambda m, a, i=i: save(f"res{i}", a[0])))
            hooks.enter_context(block.register_forward_hook(global_block(i), with_kwargs=True))
        hooks.enter_context(vi.merger.ln_q.register_forward_hook(lambda m, a, y: save("norm", y, False)))
        if ad:
            hooks.enter_context(vi.compare_visual_encoder.register_forward_hook(compare))
        ref_z, arms, cert = iso.encode(host, ref_px, qry_px, ad, truth, placebo, ledger=counter)

    _require(tuple(runs) == agenda and tensor_digest(ids["order"]) == cert["order"], "S9 call order")
    local_cu, position = geometry["local"]
    _require(local_cu.tolist() == cert["local"], "local boundaries")
    for arm, frame in frames.items():
        g = arm[-1]
        cu, moved = geometry[arm]
        _require([cu.tolist()]*4 == cert["runs"][arm]["boundaries"]
                 and tensor_digest(frame["h7"]) == cert["h7"], "S9 segmentation or H7")
        for k, phase, original in zip(("cos", "sin"), moved, position):
            _exact(phase.index_select(0, inverses[g]), original, "wrong S9 phase")
            _require(tensor_digest(phase) == cert["layouts"][g][k], "wrong S9 phase hash")
        for i in GLOBAL:
            _exact(frame[f"h{i-1}"] + frame[f"write{i}"], frame[f"res{i}"], "projection residual")
        for k in ("h16", "h24"):
            raster = frame[k][-N:].reshape(576, 4, iso.HIDDEN).index_select(0, host.inverse)
            _exact(raster, arms[arm][k], "wrong S9 tap " + k)
        if ad:
            _exact(frame["compare"][0], frames["t"]["compare"][0], "support comparison drift")
            for k in STAGES[:-1]:
                _exact(frame[k][:N], frames["t"][k][:N], "support drift at " + k)
        frame["z"] = arms[arm]["z"]
    return ref_z, frames, cert, local_cu, position


def _stages(x, y, ids):
    stages = {}
    for key in STAGES:
        index = ids["z" if key == "z" else "u"]
        a, b = (f[key].index_select(0, index) for f in (x, y))
        stages[key] = dict(x=tensor_digest(a), y=tensor_digest(b), **_dose(a, b))
    return stages


class _Tree:
    """Depth-first evaluation. Every node receives the entire preceding hidden state."""

    def __init__(self, host, ref_z, g, x, y, ids, local, position, counter, trace):
        self.vi, self.ref_z, self.g = host.vi, ref_z, g
        self.x, self.y, self.ids = x, y, ids
        self.local, self.position, self.counter = local, position, counter
        self.prefixes = trace["prefixes"][g] = {}
        self.variants = trace["variants"][g] = {}
        trace["stages"][g] = _stages(x, y, ids)
        self.messages, self.states = {}, {}
        self.base = x["z"].index_select(0, ids["z"])

    def verify(self, key, value, prefix):
        """Non-U must track x. Pure prefixes must also match x or y on U."""
        x = self.x[key]
        _require(value.shape == x.shape and value.dtype == BF, "unexpected replay " + key)
        fixed = self.ids["blocked" if key == "z" else "fixed"]
        _exact(value.index_select(0, fixed), x.index_select(0, fixed), "non-U leak at " + key)
        if len(set(prefix)) == 1:
            u = self.ids["z" if key == "z" else "u"]
            source = self.x if prefix[0] == "0" else self.y
            _exact(value.index_select(0, u), source[key].index_select(0, u), "endpoint drift at " + key)

    def leaf(self, bits, h):
        if self.ref_z is not None:
            compare = self.vi.compare_visual_encoder(h.split(N))
            self.counter.add(replay_compare=1)
            _require(compare.shape == (2, 100, iso.WIDTH) and torch.isfinite(compare).all(),
                     "invalid comparison")
            _exact(compare[0], self.x["compare"][0], "support comparison drift")
            if bits == "0000":
                _exact(compare, self.x["compare"], "split comparison drift")

        def norm(module, args, out):
            self.verify("norm", out, bits)

        with self.vi.merger.ln_q.register_forward_hook(norm):
            z = vision.merge(self.vi, h, self.ids["order"])
        self.counter.add(replay_merger=1)
        _require(z.shape == (len(h)//4, iso.WIDTH) and z.dtype == BF and torch.isfinite(z).all(),
                 "invalid merger")
        if self.ref_z is not None:
            _exact(z[:576], self.ref_z, "support merger drift")
        self.verify("z", z[-576:], bits)
        u = self.states[bits] = z[-576:].index_select(0, self.ids["z"])
        self.variants[bits] = dict(u=tensor_digest(u), **_dose(self.base, u))

    def message(self, i, bit):
        """One immutable full write per source and block, reused across prefixes."""
        if (i, bit) not in self.messages:
            key = f"write{i}"
            fixed, u = self.ids["fixed"], self.ids["u"]
            source = self.x if bit == "0" else self.y
            write = self.x[key].clone()
            write.index_copy_(0, u, source[key].index_select(0, u))
            self.verify(key, write, bit)
            applied = write.index_select(0, u)
            proof = dict(block=i, arm=self.g if bit == "0" else "r"+self.g,
                         rows=len(write), fixed_rows=len(fixed),
                         u=tensor_digest(applied), fixed=tensor_digest(write.index_select(0, fixed)),
                         **_dose(self.x[key].index_select(0, u), applied))
            self.messages[i, bit] = write, proof
        return self.messages[i, bit]

    def walk(self, prefix, hidden):
        i = GLOBAL[len(prefix)]
        block = self.vi.blocks[i-1]
        for bit in "01":
            path = prefix + bit
            write, proof = self.message(i, bit)
            # Global MLP and its normalization are row-wise. Use the original
            # full length in window order. Pure prefixes test order invariance.
            residual = hidden + write
            self.verify(f"res{i}", residual, path)
            h = residual + block.mlp(block.norm2(residual))
            self.counter.add(replay_global_mlp=1)
            self.verify(f"h{i}", h, path)
            stop = min(i+7, 32)
            self.prefixes[path] = dict(proof, local_blocks=stop-i)
            if i == 32:
                self.leaf(path, h)
            else:
                h = vision.blocks(self.vi, h, i, stop, None, self.local, self.position)
                self.counter.add(replay_blocks=stop-i)
                self.verify(f"h{stop}", h, path)
                self.walk(path, h)


@torch.no_grad()
def encode(host, ref_px, qry_px, ad, truth, placebo):
    """Return AD support z (else None), BF16 U states[g][bits], and JSON evidence.

    The caller must compare trace["s9"] to the accepted S9 record, and handle
    native Qwen support separately. No comparison rows enter the returned states.
    """
    _require(type(ad) is bool, "expected boolean ad")
    groups, ids = _indices(ad, truth, placebo)
    vi = host.vi
    _require(not vi.training and len(vi.blocks) == 32 and tuple(i+1 for i in vi.fullatt_block_indexes) == GLOBAL
             and all(not b.training and b.attn.config._attn_implementation == "sdpa" for b in vi.blocks),
             "unexpected vision tower")
    ids = {k: v.to(qry_px[0].device) for k, v in ids.items()}
    counter = _Counter()
    ref_z, frames, cert, local, pos = _capture(host, ref_px, qry_px, ad, truth, placebo, groups, ids, counter)
    trace = dict(s9=cert, counts=counter.values, pixels=tensor_digest(qry_px[0]),
                 ref_pixels=tensor_digest(ref_px[0]) if ad else None,
                 indices={k: tensor_digest(v) for k, v in ids.items()},
                 stages={}, prefixes={}, variants={})
    states = {}
    for g in GROUPS:
        tree = _Tree(host, ref_z, g, frames.pop(g), frames.pop("r"+g), ids, local, pos, counter, trace)
        tree.walk("", tree.x["h7"])
        states[g] = tree.states
        del tree
    check_trace(trace, ad, truth, placebo)
    return ref_z, states, trace


def _hash(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid tensor digest")


def _check_dose(row, n, identical):
    d, m, c = row["mean_abs"], row["median_abs"], row["changed_rows"]
    _require(type(c) is int and 0 <= c <= n
             and all(type(a) is float and math.isfinite(a) and a >= 0 for a in (d, m))
             and bool(c) == bool(d) and (not identical or c == 0)
             and (c >= n//2 or m == 0) and (c < n//2 or m > 0)
             and m <= 2.001*d, "inconsistent row dose")
    return d, m, c


def _check_group(trace, g, ids):
    stages, prefixes, variants = (trace[k][g] for k in ("stages", "prefixes", "variants"))
    n, u, z = 4*len(ids["order"]), len(ids["u"]), len(ids["z"])
    _require(set(stages) == set(STAGES) and set(variants) == set(BITS)
             and set(prefixes) == {b[:j] for b in BITS for j in range(1, 5)}, "incomplete write tree")
    doses = {}
    for key, stage in stages.items():
        _hash(stage["x"])
        _hash(stage["y"])
        doses[key] = _check_dose(stage, z if key == "z" else u, stage["x"] == stage["y"])
        if key in iso.TAPS:
            old = trace["s9"]["cut_vs_reorder"][g][key]
            cells = old["changed_cells"]
            _require(old["mean_abs"] == stage["mean_abs"]
                     and cells <= stage["changed_rows"] <= cells*(1 if key == "z" else 4),
                     "wrong S9 response " + key)
    _require(stages["h7"]["x"] == stages["h7"]["y"] == trace["stages"]["t"]["h7"]["x"],
             "H7 must be shared")
    # A write is independent of earlier choices. Residuals are not.
    fixed = {}
    for path, step in prefixes.items():
        i = GLOBAL[len(path)-1]
        key = f"write{i}"
        split = path[-1] == "0"
        _hash(step["fixed"])
        _require(step["block"] == i and step["rows"] == n and step["fixed_rows"] == n-u
                 and step["local_blocks"] == (0 if i == 32 else 7)
                 and step["arm"] == (g if split else "r"+g)
                 and step["u"] == stages[key]["x" if split else "y"]
                 and fixed.setdefault(i, step["fixed"]) == step["fixed"], "wrong write or layout")
        _require(_check_dose(step, u, split) == ((0., 0., 0) if split else doses[key]),
                 "wrong write dose")
    outputs, paths = {}, {}
    for bits, variant in variants.items():
        digest = variant["u"]
        _hash(digest)
        dose = _check_dose(variant, z, digest == stages["z"]["x"])
        path = tuple(prefixes[bits[:j]]["u"] for j in range(1, 5))
        _require(outputs.setdefault(digest, dose) == dose and paths.setdefault(path, digest) == digest,
                 "inconsistent replay output")
        if bits in ("0000", "1111"):
            _require(digest == stages["z"]["x" if bits == "0000" else "y"]
                     and (bits == "0000" or dose == doses["z"]), "endpoint drift")


def check_trace(trace, ad, truth, placebo):
    """Offline checks of S9 equivalence fields, assignments, counts, doses and endpoints."""
    _require(type(ad) is bool, "expected boolean ad")
    _, ids = _indices(ad, truth, placebo)
    iso.check_trace(trace["s9"], ad, truth, placebo)
    _hash(trace["pixels"])
    if ad:
        _hash(trace["ref_pixels"])
    else:
        _require(trace["ref_pixels"] is None, "unexpected native support")
    _require(trace["counts"] == counts(ad) and all(type(v) is int for v in trace["counts"].values())
             and trace["indices"] == {k: tensor_digest(v) for k, v in ids.items()}, "wrong counts or rows")
    _require(all(set(trace[k]) == set(GROUPS) for k in ("stages", "prefixes", "variants")), "missing group")
    for g in GROUPS:
        _check_group(trace, g, ids)
