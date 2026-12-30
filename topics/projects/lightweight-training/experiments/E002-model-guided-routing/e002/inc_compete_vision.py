"""V7. Replay the full last Qwen projection, residuals, MLP and merger.

Only 48 physical pre-projection context rows may change. The selected output
rows and all public cell IDs are in raster order, including the six-cell roll.
"""
import torch

from . import inc_compete_op as op, inc_influence_vision as stock, inc_sender_vision as sender, vision
from .inc_isolate_vision import N, _exact, _require
from .inc_regrid_vision import coordinates
from .runlog import tensor_digest

ARMS = ("a", *op.ARMS)


def _cells(cells):
    if isinstance(cells, torch.Tensor):
        _require(cells.dtype == torch.long and cells.ndim == 1, "V7 cell vector")
        cells = cells.tolist()
    _require(isinstance(cells, (tuple, list)) and len(cells) == 12
             and all(type(i) is int and 0 <= i < vision.CELLS for i in cells)
             and list(cells) == sorted(set(cells)), "V7 expected 12 distinct cells in raster order")
    return list(cells)


def _indices(cells):
    # Independent inverse from raster (y,x) to (window, slot in window, subrow).
    rows = []
    for cell in cells:
        y, x = divmod(cell, 24)
        window = 6*(y//4) + x//4
        offset = 4*(y%4) + x%4
        rows.extend(64*window + 4*offset + s for s in range(4))
    return rows


def check_trace(trace, cells):
    """Recheck the three captures, physical receivers, actual doses and identity."""
    cells = _cells(cells)
    fields = dict(trace)
    checksum = fields.pop("sha256", None)
    _require(set(fields) == {"query", "ref", "wrong", "op", "projected", "rows", "full"},
             "V7 trace fields")
    query = fields["query"]
    for image in ("query", "ref", "wrong"):
        stock.check_trace(fields[image])
        _require(all(fields[image][k] == query[k] for k in ("cos", "sin", "layout")), "V7 phases")
    dose = op.validate(fields["op"], _indices(cells), heads=sender.HEADS, width=sender.HIDDEN)
    for name in ("projected", "rows", "full"):
        _require(set(fields[name]) == set(ARMS), "V7 missing arm")
        for digest in fields[name].values():
            sender._digest(digest)
    _require(fields["full"]["a"] == query["z"], "V7 identity merger")
    same_inputs, same_outputs = {}, {}
    for a in ARMS:
        expected = fields["op"]["base_sha"] if a == "a" else dose[a]["sha"]
        merged = fields["full"][a]
        _require(fields["projected"][a] == expected, "V7 projection input " + a)
        _require(same_inputs.setdefault(expected, merged) == merged
                 and same_outputs.setdefault(merged, fields["rows"][a]) == fields["rows"][a],
                 "V7 inconsistent repeated endpoint")
    _require(checksum == stock._checksum(fields), "V7 checksum")


def _support(triple, device):
    features, banks, proof = triple
    stock.check_trace(proof)
    bank = banks[32]
    _require(set(bank) == set("qkv"), "V7 support bank")
    for k, t in bank.items():
        _require(t.device == device and t.dtype == sender.BF and t.shape == (N, sender.HIDDEN)
                 and tensor_digest(t) == proof["layers"]["32"][k], "V7 support " + k)
    z = features["z"]
    _require(z.device == device and z.dtype == sender.BF and z.shape == (vision.CELLS, sender.WIDTH)
             and tensor_digest(z) == proof["z"], "V7 support z")
    return bank


def _inputs(host, query, block, order):
    seen = {}

    def capture(name):
        def hook(module, args):
            _require(name not in seen, "V7 duplicate " + name)
            seen[name] = args[0]
        return hook

    with block.register_forward_pre_hook(capture("x")), block.attn.proj.register_forward_pre_hook(capture("o")):
        features, banks, proof = stock.stock(host, query)
    x, o = seen["x"], seen["o"]
    _exact(x, features["h31"].index_select(0, order).flatten(0, 1), "V7 input order")
    return features, banks[32], proof, x, o


@torch.no_grad()
def encode(host, query, ref, wrong, cells):
    """One native query forward and eight full-width tails. Reuse two V6 support triples."""
    cells = _cells(cells)
    device = query[0].device
    order, _ = coordinates(24, device)
    selected = torch.tensor(cells, device=device)
    inverse = order.argsort()
    indices = (4*inverse[selected, None] + torch.arange(4, device=device)).flatten()
    _require(indices.tolist() == _indices(cells), "V7 receiver layout")
    fixed = torch.tensor(sorted(set(range(vision.CELLS)) - set(cells)), device=device)
    untouched = (4*inverse[fixed, None] + torch.arange(4, device=device)).flatten()
    support = _support(ref, device)
    other = _support(wrong, device)
    block = host.vi.blocks[31]
    features, bank, proof, x, o = _inputs(host, query, block, order)
    edits, witness = op.build(bank, support, other, o, indices, heads=sender.HEADS)
    _require(set(edits) == set(op.ARMS), "V7 missing edit")
    trace = dict(query=proof, ref=ref[2], wrong=wrong[2], op=witness, projected={}, full={}, rows={})
    values = {}
    stock_h = features["h32"].index_select(0, order).flatten(0, 1)
    stock_z = features["z"]
    fixed_o = o.index_select(0, untouched)
    fixed_h = stock_h.index_select(0, untouched)
    fixed_z = stock_z.index_select(0, fixed)

    for a in ARMS:
        edit = o.index_select(0, indices) if a == "a" else edits[a]
        context = o.clone()
        context.index_copy_(0, indices, edit)
        observed = []
        with block.attn.proj.register_forward_hook(lambda m, args, y: observed.append(args[0])):
            y = x + block.attn.proj(context)
        _require(len(observed) == 1 and observed[0].shape == o.shape, "V7 projection path")
        actual = observed[0]
        _exact(actual.index_select(0, untouched), fixed_o, "V7 unselected projection " + a)
        _exact(actual.index_select(0, indices), edit, "V7 selected projection " + a)
        trace["projected"][a] = tensor_digest(actual.index_select(0, indices))
        h = y + block.mlp(block.norm2(y))
        _require(h.shape == x.shape and h.dtype == sender.BF and torch.isfinite(h).all(), "V7 h32")
        z = vision.merge(host.vi, h, order)
        _require(z.shape == stock_z.shape and z.dtype == sender.BF and torch.isfinite(z).all(), "V7 z")
        _exact(h.index_select(0, untouched), fixed_h, "V7 unselected h32 " + a)
        _exact(z.index_select(0, fixed), fixed_z, "V7 unselected merger " + a)
        if a == "a":
            _exact(h, stock_h, "V7 identity h32")
            _exact(z, stock_z, "V7 identity z")
        values[a] = z.index_select(0, selected)
        trace["rows"][a] = tensor_digest(values[a])
        trace["full"][a] = tensor_digest(z)
    trace["sha256"] = stock._checksum(trace)
    check_trace(trace, cells)
    return values, trace
