"""O5. Change the history of the normal image, then expose it only to query cells.

The bank stores the 28 post-RoPE K and live V blocks before attention, in
layer order. The second pass never writes to a model cache. Match arm,
prefix_sha, bank_sha and initial_sha across capture and delivery. For the
same physical prefix, live_sha must equal arm a's bank_sha in every arm.
All layer doses are means over heads and cells except changed counts
(physical cells) and numerical residuals/scales (absolute maxima).
"""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import re

import torch

from . import lm as engine
from .config import IMAGE_TOKEN, VISION_END, VISION_START, YES, NO
from .inc_fuse import require

ARMS = ("a", "b", "s", "r")
COLUMNS = (15, 591, 593, 1169)
LAYERS, HEADS, KV, WIDTH = 28, 28, 4, 128
_AUDIT = ("stock_error", "new_error", "stock_scale", "new_scale")
CAPTURE_MEASURES = ("earlier_before", "earlier_after", "later_after", "self_before", "self_after",
                    "prefix_before", "prefix_after", "delta_l2", "changed", "sum_error", *_AUDIT)
DELIVERY_MEASURES = ("k_changed", "v_changed", "changed", "delta_l2", "mass_before", "mass_after", *_AUDIT)


@dataclass(frozen=True)
class _Bank:
    lm: object
    arm: str
    prefix_sha: str
    bank_sha: str
    initial_sha: str
    kv: torch.Tensor


def _digest(*tensors):
    h = sha256()
    for t in tensors:
        h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def prefix_sha(pack):
    """Bind actual pre-image text and normal cells, independent of all later rows."""
    hi = COLUMNS[1]
    return _digest(pack.embeds[:, :hi], pack.pos[:, :, :hi])


def _layout(pack):
    lo, hi, u, stop = COLUMNS
    n = pack.embeds.size(1)
    skipped = pack.input_ids.size(1) - n
    require(skipped in (0, 200) and pack.pred_row == n-1 > stop and
            pack.embeds.shape == (1, n, HEADS*WIDTH) and pack.embeds.dtype == torch.bfloat16 and
            pack.pos.shape == (3, 1, n) and pack.pos.dtype == torch.long and pack.pos.device == pack.embeds.device
            and pack.input_ids.shape == (1, n+skipped), "packed geometry")
    # Original AD slots include 100 comparison rows each. Neither is delivered.
    offset = skipped//2
    slot = [VISION_START] + [IMAGE_TOKEN]*(hi-lo+offset) + [VISION_END]
    require(pack.input_ids[0, lo-1:stop+skipped+1].tolist() == slot*2 and
            pack.ref_rows.tolist() == list(range(lo, hi)) and pack.query_rows.tolist() == list(range(u, stop))
            and [x.tolist() for x in pack.index] == [list(range(lo, hi)), list(range(u+offset, stop+offset))],
            "wrong original or packed image cells")
    return n


def _same(x, y):
    # Include signed zeros in bitwise comparisons.
    return (x.view(torch.int16) == y.view(torch.int16)).all()


def _audit(old, target, y, z):
    return ((old.float()-y).abs().amax(), (target.float()-z).abs().amax(), y.abs().amax(), z.abs().amax())


def _write(stock, start, stop, target):
    out = stock.clone()
    out[:, start:stop].copy_(target.transpose(1, 2))
    ok = _same(stock[:, :start], out[:, :start]) & _same(stock[:, stop:], out[:, stop:])
    changed = (out[:, start:stop] != stock[:, start:stop]).flatten(2).any(-1).sum()
    return out, changed, ok


def _operands(q, k, v, start, stop):
    groups = q.size(1)//k.size(1)
    key = engine.repeat_kv(k[:, :, :stop], groups).float()
    values = engine.repeat_kv(v[:, :, :stop], groups).float()
    logits = (q[:, :, start:stop].float() @ key.transpose(-1, -2)) * (q.size(-1)**-.5)
    return logits, values


def masks(start, stop, device):
    j = torch.arange(stop, device=device)
    i = j[start:, None]
    return j <= i, (j < start) | (j == i), (j < start) | (j >= i)


def history_layer(stock, q, k, v, lo, hi, arm, allowed, direct):
    """Correct just normal outputs. Prefix and self retain their own logits."""
    causal, isolated, reverse = allowed
    logits, values = _operands(q, k, v, lo, hi)
    p = logits.masked_fill(~causal, -torch.inf).softmax(-1)
    earlier = p[..., lo:].tril(-1).sum(-1)
    diagonal = p[..., lo:].diagonal(dim1=-2, dim2=-1)
    if arm == "a":
        w = p
    elif arm == "s":
        # Each row's old diagonal is retained, with the entire mass of
        # strictly earlier normal cells additionally delivered to its own V.
        w = p.clone()
        w[..., lo:].zero_().diagonal(dim1=-2, dim2=-1).copy_(diagonal+earlier)
    else:
        require(arm in ("b", "r"), "history arm")
        mask = isolated if arm == "b" else reverse
        w = logits.masked_fill_(~mask, -torch.inf).softmax(-1)
    y = p @ values
    z = w @ values
    delta = z-y
    old = stock[:, lo:hi].transpose(1, 2)
    moved = torch.where(delta == 0, old, (old.float()+delta).to(old.dtype))
    out, changed, ok = _write(stock, lo, hi, moved)
    if arm == "a":
        ok &= _same(out, stock)
    if arm in ("b", "s"):
        ok &= _same(out[:, lo], stock[:, lo])
    if arm == "s":
        ok &= (w[..., :lo] == p[..., :lo]).all()
    audit = _audit(old, moved, y, z) if direct else (p.new_zeros(()),)*4
    dose = torch.stack((earlier.mean(), w[..., lo:].tril(-1).sum(-1).mean(),
                        w[..., lo:].triu(1).sum(-1).mean(), diagonal.mean(),
                        w[..., lo:].diagonal(dim1=-2, dim2=-1).mean(),
                        p[..., :lo].sum(-1).mean(), w[..., :lo].sum(-1).mean(),
                        delta.norm(dim=-1).mean(), changed,
                        torch.maximum((p.sum(-1)-1).abs().amax(), (w.sum(-1)-1).abs().amax()), *audit))
    return out, dose, ok


def delivery_layer(stock, q, k, v, donor, columns, replay, direct):
    """Replay the full SDPA shape on private operands. The cache stays live."""
    lo, hi, u, stop = columns
    alt = [k.clone(), v.clone()]
    checks, diff = [], []
    for src, dst, live in zip(donor, alt, (k, v), strict=True):
        dst[:, :, lo:hi].copy_(src)
        checks.append(_same(dst[:, :, lo:hi], src) & _same(dst[:, :, :lo], live[:, :, :lo])
                      & _same(dst[:, :, hi:], live[:, :, hi:]))
        diff.append((src != live[:, :, lo:hi]).any(-1).any(1).sum())
    other = replay(*alt)
    require(other.shape == stock.shape and other.dtype == stock.dtype, "replay shape or dtype")
    target = other[:, u:stop].transpose(1, 2)
    old = stock[:, u:stop].transpose(1, 2)
    out, changed, ok = _write(stock, u, stop, target)
    ok &= checks[0] & checks[1] & _same(out[:, u:stop], other[:, u:stop])
    detail = (q.new_zeros((), dtype=torch.float32),)*6
    if direct:
        causal = masks(u, stop, q.device)[0]

        def rebuild(a, b):
            logits, values = _operands(q, a, b, u, stop)
            p = logits.masked_fill_(~causal, -torch.inf).softmax(-1)
            return p @ values, p[..., lo:hi].sum(-1).mean()

        y, before = rebuild(k, v)
        z, after = rebuild(*alt)
        detail = (before, after, *_audit(old, target, y, z))
    dose = torch.stack((*diff, changed, (target.float()-old.float()).norm(dim=-1).mean(), *detail))
    return out, dose, ok


def _validate(record, arm, direct, measures):
    require(arm in ARMS and type(direct) is bool and record["arm"] == arm and record["direct"] is direct
            and record["columns"] == list(COLUMNS) and record["cache_checked"] is True
            and type(record["steps"]) is int and record["steps"] > 0, "history metadata")
    for field in ("prefix_sha", "initial_sha", "bank_sha"):
        require(re.fullmatch("[0-9a-f]{64}", record[field]), "history digest")
    d = torch.as_tensor(record["doses"], dtype=torch.float64)
    require(d.shape == (LAYERS, len(measures)) and d.isfinite().all() and (d >= 0).all(), "history doses")
    if direct:
        require((d[:, -2:] > 0).all() and (d[:, -4] <= .025*d[:, -2]+1e-5).all(), "stock reconstruction")
    else:
        require((d[:, -4:] == 0).all(), "unexpected direct audit")
    return d


def validate_capture(cert, arm, direct):
    d = _validate(cert, arm, direct, CAPTURE_MEASURES)
    before, earlier, later, own, send, pre, post, l2, changed, error, e, f, _, z = d.T
    eps = 5e-6
    require(cert["steps"] == 1 and (before > 0).all() and error.max() < eps and
            (before+own+pre-1).abs().max() < eps and (earlier+later+send+post-1).abs().max() < eps and
            (changed == changed.floor()).all() and (f <= 1.005*e+.005*z+1e-5).all(), "capture reconstruction")
    if arm == "a":
        require((earlier == before).all() and (pre == post).all() and (own == send).all() and
                (later == 0).all() and (l2 == 0).all() and (changed == 0).all() and
                (d[:, -4::2] == d[:, -3::2]).all(), "capture replay")
    else:
        count = COLUMNS[1]-COLUMNS[0]
        require((earlier == 0).all() and (changed > 0).all() and (l2 > 0).all() and
                ((later > 0).all() and changed.max() <= count if arm == "r" else
                 (later == 0).all() and changed.max() < count), "history support or dose")
        if arm == "s":
            require((pre == post).all() and (own+before-send).abs().max() < eps, "self mass")
        if arm == "b":
            require((post+eps >= pre).all() and (send+eps >= own).all(), "isolated mass")


def validate_delivery(receipt, arm, direct):
    d = _validate(receipt, arm, direct, DELIVERY_MEASURES)
    require(re.fullmatch("[0-9a-f]{64}", receipt["live_sha"]) and
            (receipt["live_sha"] == receipt["bank_sha"]) == (arm == "a"), "live trajectory")
    require((d[:, :3] == d[:, :3].floor()).all() and d[:, :3].max() <= COLUMNS[1]-COLUMNS[0]
            and (d[0, :4] == 0).all() and ((d[:, :4] == 0).all() if arm == "a" else (d[1:, :4] > 0).all()),
            "delivery dose or layer alignment")
    require(((d[:, 4:6] > 0).all() and d[:, 4:6].max() <= 1.000005 if direct else
             (d[:, 4:6] == 0).all()) and (d[:, -3] <= .025*d[:, -1]+1e-5).all(), "delivery reconstruction")
    identical = d if arm == "a" else d[:1]
    require((identical[:, 4::2] == identical[:, 5::2]).all(), "delivery replay")


@contextmanager
def _instrument(lm, pack, arm, direct, bank, state):
    n = _layout(pack)
    lo, hi, u, stop = COLUMNS
    table, name = engine.ALL_ATTENTION_FUNCTIONS, engine.ATTENTION_NAME
    original = table[name]
    device = pack.embeds.device
    require(arm in ARMS and type(direct) is bool and lm.n_layers == LAYERS and
            not torch.backends.cuda.matmul.allow_tf32 and not torch.is_autocast_enabled(device.type) and
            original is engine._attention and engine._REQUEST is None and
            lm.text.config._attn_implementation == "sdpa", "configuration or inherited instrumentation")
    prefix = prefix_sha(pack)
    local = torch.empty((LAYERS, 2, 1, KV, hi-lo, WIDTH), device=device, dtype=torch.bfloat16)
    if bank is not None:
        require(bank.lm is lm and bank.arm == arm and bank.prefix_sha == prefix and
                bank.kv.shape == local.shape and bank.kv.dtype == local.dtype and bank.kv.device == device
                and bank.bank_sha == _digest(bank.kv), "bank binding")
    allowed = masks(lo, hi, device)
    doses, checks, steps = [], [], []

    def attention(module, query, key, value, attention_mask=None, dropout=0., scaling=None, is_causal=None, **kw):
        i = len(doses)
        request = engine._REQUEST
        require(i < LAYERS and module is lm.text.layers[i].self_attn and module.layer_idx == i and
                request is not None and request.tap is None and request.block is None and not steps and
                query.shape == (1, HEADS, n, WIDTH) and key.shape == value.shape == (1, KV, n, WIDTH)
                and query.dtype == key.dtype == value.dtype == local.dtype and
                query.device == key.device == value.device == device and module.is_causal and
                module.num_key_value_groups == HEADS//KV and attention_mask is None and not dropout
                and is_causal is not False and scaling == WIDTH**-.5 and kw.get("sliding_window") is None,
                "expected ordered causal BF16 prefill")
        for dest, source in zip(local[i], (key, value), strict=True):
            dest.copy_(source[:, :, lo:hi])

        def replay(k, v):
            return original(module, query, k, v, attention_mask, dropout, scaling, is_causal, **kw)[0]

        stock = replay(key, value)
        require(stock.shape == (1, n, HEADS, WIDTH) and stock.dtype == query.dtype, "SDPA output")
        if bank is None:
            out, dose, ok = history_layer(stock, query, key, value, lo, hi, arm, allowed, direct)
        else:
            out, dose, ok = delivery_layer(stock, query, key, value, bank.kv[i], COLUMNS, replay, direct)
            if i == 0 or arm == "a":
                ok &= _same(stock, out) & _same(local[i], bank.kv[i])
        doses.append(dose)
        checks.append(ok)
        return out, None

    def cache(module, args, kwargs, output):
        require(len(doses) == LAYERS and kwargs.get("use_cache") is True, "incomplete prefill")
        if not steps:
            require(kwargs["inputs_embeds"] is pack.embeds and kwargs["position_ids"] is pack.pos and
                    kwargs.get("past_key_values") is None, "different packed input")
        else:
            require(module.config._attn_implementation == "sdpa" and engine._REQUEST is None and
                    kwargs["inputs_embeds"].size(1) == 1, "instrumented decode")
        rows = []
        for k, v in output.past_key_values:
            require(k.shape == v.shape == (1, KV, n+len(steps), WIDTH) and k.dtype == v.dtype == local.dtype,
                    "decoder cache")
            rows.extend((k[:, :, lo:hi], v[:, :, lo:hi]))
        require(len(rows) == 2*LAYERS, "cache depth")
        steps.append(_same(torch.stack(rows).view_as(local), local))

    hook = lm.text.register_forward_hook(cache, with_kwargs=True)
    try:
        table[name] = attention
        yield
    finally:
        table[name] = original
        hook.remove()
    require(steps and len(doses) == LAYERS and engine._REQUEST is None and
            lm.text.config._attn_implementation == "sdpa" and
            torch.stack([*checks, *steps, local.isfinite().all()]).all().item(), "scope, cache or numerics")
    live = _digest(local)
    initial = _digest(local[0])
    state.update(arm=arm, direct=direct, columns=list(COLUMNS), prefix_sha=prefix, initial_sha=initial,
                 bank_sha=live if bank is None else bank.bank_sha, doses=torch.stack(doses).tolist(),
                 steps=len(steps), cache_checked=True)
    if bank is None:
        state["bank"] = _Bank(lm, arm, prefix, live, initial, local)
    else:
        require(initial == bank.initial_sha, "different initial K/V")
        state["live_sha"] = live


def capture(lm, pack, arm, direct):
    """One cached prefill. The generated token is discarded."""
    cert = {}
    with _instrument(lm, pack, arm, direct, None, cert):
        lm.answer(pack, 1, candidates=[YES, NO])
    bank = cert.pop("bank")
    validate_capture(cert, arm, direct)
    return bank, cert


@contextmanager
def deliver(lm, pack, arm, bank, direct):
    """Run exactly one answer_record inside this context. Read the receipt after exit."""
    require(isinstance(bank, _Bank), "missing history bank")
    receipt = {}
    with _instrument(lm, pack, arm, direct, bank, receipt):
        yield receipt
    validate_delivery(receipt, arm, direct)
