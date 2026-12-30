"""M8. Single-query Qwen visual MLP interventions on normalized window rows.

Only the MLP increment is replaced. The enclosing block owns both residuals,
attention and normalization. The c audit also evaluates M7 b on c's current
input. Its result never enters the residual stream. Disable audits for timing.
"""
from contextlib import ExitStack, contextmanager
from functools import lru_cache, partial
import hashlib
import math
import re

import torch

from .inc_mlp_hook import CELLS, LAYERS, ROWS, UNIT, _fingerprints, _shared


MODES = ("a", "b", "c", "i")
PROJS = ("gate", "up", "down")


def _require(ok, reason):
    if not ok:
        raise ValueError("M8: " + reason)


def _digest(x):
    # Same raw BF16 byte order as runlog.tensor_digest, without a bytes copy.
    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


@lru_cache(maxsize=8)
def _zeros(width):
    return hashlib.sha256(bytes(ROWS * width * 2)).hexdigest()


def _expected(rows):
    return {name: [rows] if rows else [] for name in PROJS}


def _observe(calls, name, module, args, result):
    x, = args
    _require(x.ndim == 2 and x.size(1) == module.in_features
             and result.shape == (len(x), module.out_features)
             and x.dtype == result.dtype == torch.bfloat16, "projection shape or dtype")
    calls[name].append(len(x))


@contextmanager
def _capture(mlp, calls):
    with ExitStack() as stack:
        for name in PROJS:
            proj = getattr(mlp, name + "_proj")
            stack.enter_context(proj.register_forward_hook(partial(_observe, calls, name)))
        yield


def _difference(y, ref):
    # Count BF16 bit changes, including any signed zero differences.
    changed = y.view(torch.int16) != ref.view(torch.int16)
    d = y.float() - ref.float()
    scale = torch.linalg.vector_norm(ref, dtype=torch.float32).clamp_min(1e-30)
    return dict(max_abs=float(d.abs().max()), relative_l2=float(d.norm()/scale),
                changed_rows=int(changed.any(1).sum()), changed_elements=int(changed.sum()))


def _step(mlp, original, layer, mode, seen, trace, x):
    _require(layer == 25 + len(seen) and not mlp.training, "layer order or training")
    _require(x.ndim == 2 and len(x) == ROWS and x.dtype == torch.bfloat16, "query shape or dtype")
    seen.append(layer)
    if mode in ("b", "c"):
        mean = x.reshape(CELLS, UNIT, -1).float().mean(1, keepdim=True).to(x.dtype).squeeze(1)
        arg = mean.repeat_interleave(UNIT, 0) if mode == "b" else mean
    else:
        arg = x

    def run():
        if mode == "i":
            return torch.zeros_like(x)
        raw = original(arg)
        return raw.repeat_interleave(UNIT, 0) if mode == "c" else raw

    if trace is None:
        return run()

    calls, check = _expected(0), _expected(0)
    with _capture(mlp, calls):
        y = run()
    _require(y.shape == x.shape and y.dtype == x.dtype, "increment shape or dtype")
    _require(torch.isfinite(x).all() and torch.isfinite(y).all(), "nonfinite input or output")
    h = dict(input=_digest(x), output=_digest(y))
    if mode in ("b", "c"):
        h["mean"] = _digest(mean)
    error = None
    if mode == "c":
        # Independent M7 broadcast, recomputed from this layer's live x.
        full = _shared(x)
        _require(torch.equal(full.view(torch.int16), mean.repeat_interleave(UNIT, 0).view(torch.int16)),
                 "short mean disagrees with M7")
        with _capture(mlp, check):
            ref = original(full)
        _require(ref.shape == y.shape and ref.dtype == y.dtype and torch.isfinite(ref).all(),
                 "invalid full reference")
        error = _difference(y, ref)
        h["reference"] = _digest(ref)
    trace.append(dict(layer=layer, mode=mode, width=x.size(1), hidden=mlp.gate_proj.out_features,
                      rows=sum(calls["gate"]), calls=calls, check_calls=check, sha256=h,
                      m7=_fingerprints(dict(input=x, output_new=y)), error=error))
    return y


@contextmanager
def patch(vi, mode, audit=True):
    """Wrap the seven MLP instances for one features() call, restoring on error."""
    _require(mode in MODES and isinstance(audit, bool), "mode or audit flag")
    _require(len(vi.blocks) == 32 and vi.spatial_merge_unit == UNIT, "tower geometry")
    trace, seen = [], []
    with ExitStack() as stack:
        for layer in LAYERS:
            mlp = vi.blocks[layer - 1].mlp
            func = partial(_step, mlp, mlp.forward, layer, mode, seen, trace if audit else None)
            if "forward" in vars(mlp):
                stack.callback(setattr, mlp, "forward", vars(mlp)["forward"])
            else:
                stack.callback(delattr, mlp, "forward")
            mlp.forward = func
        yield trace
        _require(seen == list(LAYERS), "missing MLP calls")
        if audit:
            validate(trace, mode)


def validate(trace, mode):
    """CPU only. Sum rows per projection, and take maxima of layer errors."""
    _require(mode in MODES and [z["layer"] for z in trace] == list(LAYERS), "mode or layers")
    n = {"a": ROWS, "b": ROWS, "c": CELLS, "i": 0}[mode]
    extra = ROWS if mode == "c" else 0
    keys = {"input", "output"}
    if mode in ("b", "c"):
        keys.add("mean")
    if mode == "c":
        keys.add("reference")
    stats = dict(rows=0, check_rows=0, max_abs=0., relative_l2=0.,
                 changed_rows=0, changed_elements=0, different_layers=0)
    for z in trace:
        w, h = z["width"], z["hidden"]
        _require(z["mode"] == mode and 0 < w < h and
                 (w, h) == (trace[0]["width"], trace[0]["hidden"]), "tower dimensions")
        _require(z["rows"] == n and z["calls"] == _expected(n) and z["check_calls"] == _expected(extra),
                 "actual projection calls")
        stats["rows"] += z["rows"]
        stats["check_rows"] += sum(z["check_calls"]["gate"])
        hashes, sample = z["sha256"], z["m7"]
        _require(hashes.keys() == keys and sample.keys() == {"input", "output_new"}
                 and all(re.fullmatch("[0-9a-f]{64}", s) for s in (*hashes.values(), *sample.values())),
                 "hash schema")
        if mode == "i":
            _require(hashes["output"] == _zeros(w), "skip returned nonzero increment")
        e = z["error"]
        if mode != "c":
            _require(e is None, "unexpected reference error")
            continue
        r, k = e["changed_rows"], e["changed_elements"]
        _require(type(r) is int and type(k) is int and 0 <= r <= ROWS and r <= k <= r*w
                 and (k == 0) == (hashes["output"] == hashes["reference"]), "bit differences")
        for key in ("max_abs", "relative_l2"):
            v = e[key]
            _require(math.isfinite(v) and v >= 0 and (k or v == 0), "numeric error")
            stats[key] = max(stats[key], v)
        stats["changed_rows"] += r
        stats["changed_elements"] += k
        stats["different_layers"] += int(k > 0)
    return stats
