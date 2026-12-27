"""R139. Fixed visual prefixes or text-only continuation at a fixed LM depth."""
from __future__ import annotations

from contextlib import contextmanager
import math

import torch

import depth_plan as plan
import directed_model as dm
from frontend import score
from runio import sha_tensor


IMAGE = 151655
WIDTH = 3584
VOCAB = 152064
ROWS = dm.TEXT + dm.FULL


def _same(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype and x.device == y.device
    assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def _check(p, layout, order, *, evidence):
    assert layout in plan.LAYOUTS and type(order) is list
    assert len(order) == (0 if layout == "F" else 192)
    assert all(type(j) is int and 0 <= j < dm.FULL for j in order)
    assert len(set(order)) == len(order)
    assert p.ref_n == 0 and p.shape == (24, 24)
    assert p.inputs.shape == p.mask.shape == (1, ROWS)
    assert p.hidden.shape == (1, ROWS, WIDTH) and p.query.shape == (dm.FULL, WIDTH)
    assert p.hidden.dtype == p.query.dtype == torch.bfloat16
    assert p.pos.shape == (3, 1, ROWS) and p.qpos.shape == (dm.FULL,)
    assert p.inputs.dtype == p.pos.dtype == p.qpos.dtype == torch.long
    assert all(x.device == p.hidden.device for x in (p.inputs, p.mask, p.query, p.pos, p.qpos))
    # No implicit fixed prefix length. Verify the single unpadded 576-token span.
    i = torch.arange(ROWS, device=p.inputs.device)
    start = p.qpos[0]
    wanted = (i >= start) & (i < start + dm.FULL)
    assert bool((start > 0) & (start < dm.TEXT) & (p.mask == 1).all() &
                (p.qpos == start + i[:dm.FULL]).all() & ((p.inputs[0] == IMAGE) == wanted).all())
    if evidence:
        _same(p.query, p.hidden[0, p.qpos])
        assert torch.isfinite(p.hidden).all()
        # Native 24 x 24 M-RoPE. Removing rows must leave every coordinate unchanged.
        a = int(start)
        patch = i[:dm.FULL]
        text = i[:dm.TEXT]
        visual = torch.stack((torch.zeros_like(patch), patch//24, patch%24)) + a
        expected = torch.cat((text[:a].expand(3, -1), visual, (text[a:]+24).expand(3, -1)), 1)
        _same(p.pos[:, 0], expected)


def _ids(p, order, k):
    if k == dm.FULL:
        assert not order
        return None
    assert 0 < k <= len(order)
    # Choose the prefix in priority order first, then restore physical raster order.
    return torch.tensor(sorted(order[:k]), dtype=torch.long, device=p.hidden.device)


def _initial(p, ids, audit):
    if ids is None:
        ids = torch.arange(dm.FULL, device=p.hidden.device)
    return dm.inputs(p, p.hidden, ids, audit=audit)


def _text(p, state, pos, mask):
    """Select both text runs from an already compacted prefix, preserving M-RoPE."""
    n = state.size(1)
    k = n - dm.TEXT
    assert k in (192, dm.FULL) and state.shape == (1, n, WIDTH)
    assert pos.shape == (3, 1, n) and mask.shape == (1, n)
    t = torch.arange(dm.TEXT, device=state.device)
    keep = torch.where(t < p.qpos[0], t, t+k)
    return state.index_select(1, keep), pos.index_select(2, keep), mask.index_select(1, keep)


@contextmanager
def _two_projections(host, n):
    """Audit all rows and vocabulary entries on the device. Do not keep a model hook."""
    head = host.model.lm_head
    seen = []

    def observe(module, args, output):
        assert module is head and len(seen) < 2
        assert output.shape == (1, n, VOCAB) and output.dtype == torch.bfloat16
        if not seen:
            # A reference is sufficient. Neither read mutates its logits.
            seen.append(output.detach())
        else:
            _same(seen[0], output)
            seen.append(None)

    handle = head.register_forward_hook(observe)
    try:
        yield
        assert len(seen) == 2
    finally:
        handle.remove()
        seen.clear()


def _audit_input(p, ids, initial, compact):
    """Independent construction from the prompt token IDs, including delimiters."""
    x, pos, mask = initial
    xx, mm, pp = compact
    active = p.inputs[0] != IMAGE
    if ids is None:
        active.fill_(True)
    else:
        active[p.qpos[ids]] = True
    _same(x, xx)
    _same(pos, pp)
    _same(mask, mm)
    _same(x, p.hidden[:, active])
    _same(pos, p.pos[:, :, active])
    _same(mask, p.mask[:, active])
    return p.inputs[0, active] != IMAGE


def _individual(host, p, layout, order, mode, *, proof=None):
    """One requested path. No hash, shared state, or unrelated model evaluation."""
    stop = mode.startswith("stop")
    k = (dm.FULL if layout == "F" else 192) if mode == "parent" else plan.schedule(layout, mode)["visual"]
    ids = _ids(p, order, k)
    audit = proof is not None
    if stop or audit:
        x, mask, pos = host.compact(p, ids, check=audit)
        if audit:
            initial, prefix, exit_rows = proof
            text = _audit_input(p, ids, initial, (x, mask, pos))
    if not stop:
        return score(host, p, ids)
    cut = int(mode[4:])
    z = dm.segment(host, x, pos, mask, 0, cut, audit=audit)
    xx, pp, mm = _text(p, z, pos, mask)
    if audit:
        _same(z, prefix)
        assert int(text.sum()) == dm.TEXT and text[-1] and text[0]
        # Do not trust the same arithmetic twice for the text coordinates.
        _same(xx, z[:, text])
        _same(pp, pos[:, :, text])
        _same(mm, mask[:, text])
        for got, expected in zip((xx, pp, mm), exit_rows, strict=True):
            _same(got, expected)
        _, original_pos, original_mask = dm.inputs(p, p.hidden, p.qpos.new_empty(0), audit=True)
        _same(pp, original_pos)
        _same(mm, original_mask)
    z = dm.segment(host, xx, pp, mm, cut, dm.LAYERS, audit=audit)
    s, y, n, _ = dm.read(host, z, audit=audit)
    return s, y, n, pp


@torch.inference_mode()
def single(host, p, layout, order, mode):
    """A fresh single-arm LM call. RGB, vision and routing are the caller's work."""
    _check(p, layout, order, evidence=False)
    assert mode == "parent" or mode in plan.modes(layout)
    return _individual(host, p, layout, order, mode)


def _read(host, p, layout, order, mode, state, initial, hashes, audit,
          prefix=None, exit_rows=None, exit_sha=None):
    final_pos = initial[1] if exit_rows is None else exit_rows[1]
    assert state.shape == (1, final_pos.size(2), WIDTH)
    assert (exit_rows is not None) == (prefix is not None) == (exit_sha is not None) == mode.startswith("stop")
    if audit:
        proof = initial, prefix, exit_rows
        with _two_projections(host, state.size(1)):
            s, y, n, _ = dm.read(host, state, audit=True)
            a, b, c, where = _individual(host, p, layout, order, mode, proof=proof)
            assert (s, y, n) == (a, b, c)
            _same(final_pos, where)
        if exit_rows is not None:
            assert sha_tensor(exit_rows[0]) == exit_sha
    else:
        s, y, n, _ = dm.read(host, state)
    assert all(math.isfinite(v) for v in (s, y, n)) and max(y, n) <= 0 and s == y-n
    return dict(score=s, yes=y, no=n, position_hash=sha_tensor(final_pos),
                initial_hash=hashes[0], input_sha=hashes[1], exit_text_sha=exit_sha)


def _hashes(initial):
    x, pos, _ = initial
    return sha_tensor(pos), sha_tensor(x)


@torch.inference_mode()
def run(host, p, layout, order, *, audit=False):
    """One quality group. Reuse the unchanged 28-layer path only within this call."""
    assert type(audit) is bool
    _check(p, layout, order, evidence=True)
    initial = _initial(p, _ids(p, order, dm.FULL if layout == "F" else 192), audit)
    hashes = _hashes(initial)
    result = {}
    state, pos, mask = initial
    begin = 0
    for end in (*plan.DEPTHS, dm.LAYERS):
        state = dm.segment(host, state, pos, mask, begin, end, audit=audit)
        begin = end
        if end == dm.LAYERS:
            result["parent"] = _read(host, p, layout, order, "parent", state, initial, hashes, audit)
            break
        exit_rows = _text(p, state, pos, mask)
        xx, pp, mm = exit_rows
        exit_sha = sha_tensor(xx)
        suffix = dm.segment(host, xx, pp, mm, end, dm.LAYERS, audit=audit)
        mode = f"stop{end}"
        result[mode] = _read(host, p, layout, order, mode, suffix, initial, hashes, audit,
                             prefix=state, exit_rows=exit_rows, exit_sha=exit_sha)
    if audit:
        assert _hashes(initial) == hashes
    for mode in plan.modes(layout):
        if mode.startswith("thin"):
            k = plan.schedule(layout, mode)["visual"]
            start = _initial(p, _ids(p, order, k), audit)
            thin_hashes = _hashes(start)
            state = dm.segment(host, *start, 0, dm.LAYERS, audit=audit)
            result[mode] = _read(host, p, layout, order, mode, state, start, thin_hashes, audit)
            if audit:
                assert _hashes(start) == thin_hashes
    return {k:result[k] for k in ("parent", *plan.modes(layout))}
