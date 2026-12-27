"""R138. One 672px vision call, window-major 3D SDPA on the 28 local layers."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import lru_cache
import hashlib
import json
import math

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

import mask_reuse as mr


EDGE = 672
WINDOW = 64
LOCAL = tuple(i for i in range(32) if i not in mr.GLOBAL_BLOCKS)
PROBES = (LOCAL[0], LOCAL[-1])
METRICS = ("max_abs", "max_abs_ref", "l2_relative", "finite", "n_changed")


def preflight(host):
    """Same source, instance and linear weights check and return value as R126."""
    return mr.preflight(host)


def _pack(x):
    # x[h, window*64+patch, d] -> out[window*heads+h, patch, d]
    heads, n, d = x.shape
    assert n % WINDOW == 0
    return x.reshape(heads, n//WINDOW, WINDOW, d).transpose(0, 1).reshape(-1, WINDOW, d)


def _restore(y):
    # Arrange the projection input in patch-major order before exposing [H,N,D].
    batches, span, d = y.shape
    assert span == WINDOW and batches % mr.HEADS == 0
    z = y.reshape(-1, mr.HEADS, span, d).transpose(1, 2)
    return z.reshape(-1, mr.HEADS, d).transpose(0, 1)


def _same(x, y):
    assert x.shape == y.shape and x.device == y.device and x.dtype == y.dtype
    assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def _slices(x, cu):
    return [x[:, start:stop, :] for start, stop in zip(cu, cu[1:])]


def _reference64(qkv, cu):
    """Direct per-window softmax, independent of packing, restoration and SDPA."""
    q, k, v = (torch.stack(_slices(x, cu)).double() for x in qkv)
    weights = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1)), dim=-1)
    return torch.cat((weights @ v).unbind(0), dim=1)


def _drift(x, ref):
    assert x.shape == ref.shape and x.device == ref.device
    r = ref.double()
    delta = x.double() - r
    assert torch.isfinite(r).all() and torch.isfinite(delta).all()
    return dict(max_abs=delta.abs().amax().item(), max_abs_ref=r.abs().amax().item(),
                l2_relative=(torch.linalg.vector_norm(delta) /
                             torch.linalg.vector_norm(r).clamp_min(1e-30)).item(),
                finite=True, n_changed=torch.count_nonzero(delta).item())


def _sha(cpu_mask):
    return hashlib.sha256(memoryview(cpu_mask.numpy()).cast("B")).hexdigest()


class _Observe(TorchFunctionMode):
    """Only during the audit. Verify the actual calls, including extra dense witnesses."""
    def __init__(self, request):
        super().__init__()
        self.request = request

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        req = self.request
        if req.running and func is F.scaled_dot_product_attention:
            req.observe(args, kwargs)
            result = func(*args, **kwargs)
            assert result.shape == args[0].shape and result.dtype == mr.DTYPE
            assert result.device == req.device and torch.isfinite(result).all()
            return result
        return func(*args, **kwargs)


class _Request(mr._Request):
    def __init__(self, host, audit):
        # Keep the R126 reuse contract for its unmodified global forward and cleanup.
        super().__init__(host, "reuse", audit)
        self.pending = None
        self.drift = []
        self.dense_checks = 0
        self.local_calls = self.global_calls = 0
        self.bound_copies = {}
        self.reference_mask = None

    def begin(self, vi, args, kwargs):
        super().begin(vi, args, kwargs)
        assert self.edge == EDGE and self.n % WINDOW == 0
        assert self.geometry["local"] == list(range(0, self.n+1, WINDOW))
        assert self.geometry["global"] == [0, self.n]

    def visit(self, i, x, cu):
        kind = super().visit(i, x, cu)
        if self.audit:
            assert self.pending is None and torch.isfinite(x).all()
            if kind not in self.bound_copies:
                self.bound_copies[kind] = cu.clone()
            assert torch.equal(self.bound_copies[kind], cu)
        return kind

    def _local_oracle(self):
        if "local" not in self.expected:
            dense = mr._oracle(self.edge, "local")
            tile = torch.ones((1, WINDOW, WINDOW), dtype=torch.bool, device="cpu")
            self.expected["local"] = dense.to(self.device)
            self.reference_mask = mr._build(self.bounds["local"], self.device)
            self.sha["local"] = _sha(tile)
            self.visible["local"] = int(dense.sum(dtype=torch.int64))
            self.dense_sha = _sha(dense)

    def observe(self, args, kwargs):
        assert self.audit and self.pending is not None
        phase, original = self.pending
        self.pending = None
        assert len(args) == 4 and kwargs == {"dropout_p": 0.0}
        *qkv, mask = args
        for x in qkv:
            assert x.dtype == mr.DTYPE and x.device == self.device and torch.isfinite(x).all()
        i = self.layers - 1
        if phase == "global":
            assert i in mr.GLOBAL_BLOCKS and original is None
            return super().observe(args, kwargs)
        assert i in LOCAL and self.verified == i and self.dense_checks == len(self.drift)
        assert mask.device == self.device and mask.dtype == torch.bool
        assert mask.is_contiguous() and mask.storage_offset() == 0
        if phase == "packed":
            assert mask is self.masks["local"] and mask.shape == (1, WINDOW, WINDOW)
            assert mask.all()
            for x, source in zip(qkv, original, strict=True):
                _same(x, torch.cat(_slices(source, self.bounds["local"]), dim=0))
        else:
            assert phase == "dense" and mask is self.reference_mask
            assert mask.shape == (1, self.n, self.n)
            assert torch.equal(mask, self.expected["local"])
            assert all(x is source for x, source in zip(qkv, original, strict=True))
            self.dense_checks += 1

    def _audit_local(self, qkv, y, restored, flat):
        assert self.pending is None
        # Independent head chunks instead of reversing the reshape/transpose sequence.
        ref = torch.cat(y.split(mr.HEADS, dim=0), dim=1)
        _same(restored, ref)
        _same(flat, ref.transpose(0, 1).contiguous().view(self.n, mr.WIDTH))
        self._local_oracle()
        self.pending = ("dense", qkv)
        dense = F.scaled_dot_product_attention(*qkv, self.reference_mask, dropout_p=0.0)
        assert self.pending is None
        i = self.layers - 1
        entry = dict(layer=i, packed_shape=list(y.shape), restored_shape=list(restored.shape),
                     **_drift(restored, dense), packed_fp64=None, dense_fp64=None)
        if i in PROBES:
            ref64 = _reference64(qkv, self.bounds["local"])
            entry["packed_fp64"] = _drift(restored, ref64)
            entry["dense_fp64"] = _drift(dense, ref64)
        self.drift.append(entry)
        self.verified += 1

    def reuse(self, module, kind, x, position):
        if kind == "global":
            self.global_calls += 1
            if self.audit:
                self.pending = ("global", None)
            result = super().reuse(module, kind, x, position)
        else:
            self.local_calls += 1
            assert kind == "local"
            # Exactly the R126 projection, external RoPE, and head transposes.
            n = self.n
            q, k, v = module.qkv(x).reshape(n, 3, module.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            cos, sin = position
            hf, _ = mr._source()
            q, k = hf.apply_rotary_pos_emb_vision(q, k, cos, sin)
            qkv = (q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
            shape = (mr.HEADS, n, mr.WIDTH//mr.HEADS)
            assert all(t.shape == shape and t.dtype == mr.DTYPE and t.device == self.device for t in qkv)
            if kind not in self.masks:
                self.masks[kind] = torch.ones((1, WINDOW, WINDOW), device=self.device, dtype=torch.bool)
            packed = tuple(_pack(t) for t in qkv)
            if self.audit:
                self.pending = ("packed", qkv)
            y = F.scaled_dot_product_attention(*packed, self.masks[kind], dropout_p=0.0)
            assert y.shape == (n//WINDOW*mr.HEADS, WINDOW, shape[-1]) and y.dtype == mr.DTYPE
            restored = _restore(y)
            flat = restored.transpose(0, 1).reshape(n, -1)
            if self.audit:
                self._audit_local(qkv, y, restored, flat)
            result = module.proj(flat)
        assert result.shape == x.shape and result.dtype == x.dtype and result.device == self.device
        if self.audit:
            assert self.pending is None and self.verified == self.layers and torch.isfinite(result).all()
        return result

    def release(self):
        self.pending = None
        self.reference_mask = None
        self.bound_copies.clear()
        super().release()

    def end(self, vi, args, result):
        assert result.shape == (self.n//4, 3584) and result.device == self.device
        assert self.local_calls == len(LOCAL) and self.global_calls == len(mr.GLOBAL_BLOCKS)
        if self.audit:
            assert self.verified == self.layers and torch.isfinite(result).all()
            assert self.dense_checks == len(self.drift) == len(LOCAL)
        super().end(vi, args, result)

    def receipt(self):
        assert self.complete and self.calls == 1 and not self.running
        assert not self.masks and not self.expected and not self.bound_copies and not self.cu
        rec = _metadata(self.n, self.bounds, self.layers, self.local_calls, self.global_calls)
        if self.audit:
            rec.update(verified_calls=self.verified, dense_checks=self.dense_checks,
                       fp64_checks=sum(x["packed_fp64"] is not None for x in self.drift),
                       drift=self.drift, mask_sha=self.sha, dense_local_sha=self.dense_sha,
                       visible=self.visible)
        return rec


@contextmanager
def packed_mode(host, audit=False):
    """Scope exactly one visual call. The receipt is populated at successful exit."""
    if type(audit) is not bool:
        raise ValueError("audit must be a bool")
    vi, hf = mr._model(host)
    if hasattr(vi, mr._SCOPE):
        raise RuntimeError("nested mask context on this vision tower")
    info = {}
    req = _Request(host, audit)
    with ExitStack() as cleanup:
        setattr(vi, mr._SCOPE, True)
        cleanup.callback(delattr, vi, mr._SCOPE)
        cleanup.callback(req.release)
        cleanup.callback(vi.register_forward_pre_hook(req.begin, with_kwargs=True).remove)
        cleanup.callback(vi.register_forward_hook(req.end).remove)
        for i, block in enumerate(vi.blocks):
            a = block.attn
            assert type(a) is hf.Qwen2_5_VLVisionSdpaAttention and not a.training
            assert "forward" not in vars(a) and a.num_heads == mr.HEADS
            a.forward = mr._replacement(req, i, a)
            cleanup.callback(delattr, a, "forward")
        if audit:
            cleanup.enter_context(_Observe(req))
        yield info
        info.update(req.receipt())


def _metadata(n, bounds, layers, local_calls, global_calls):
    sizes = {"local":WINDOW**2, "global":n*n}
    total = sum(sizes.values())
    return dict(mode="packed", edge=EDGE, patch_rows=n, layers=layers,
                global_blocks=list(mr.GLOBAL_BLOCKS), local_cu=bounds["local"],
                global_cu=bounds["global"], local_calls=local_calls, global_calls=global_calls,
                mask_shape={"local":[1, WINDOW, WINDOW], "global":[1, n, n]}, mask_builds=2,
                mask_bytes_each=sizes, mask_bytes_built=total, mask_bytes_retained=total,
                source_sha=mr.SOURCE_SHA)


@lru_cache(maxsize=4)
def _digests(n, w):
    # Byte oracles for the actual two masks and the audit-only block diagonal.
    sha = lambda b: hashlib.sha256(b).hexdigest()
    h = hashlib.sha256()
    for start in range(0, n, w):
        h.update((bytes(start) + b"\1"*w + bytes(n-start-w))*w)
    return sha(b"\1"*(w*w)), sha(b"\1"*(n*n)), h.hexdigest()


def _check_drift(values, count):
    assert isinstance(values, dict) and set(values) == set(METRICS) and values["finite"] is True
    assert type(values["n_changed"]) is int and 0 <= values["n_changed"] <= count
    for k in ("max_abs", "max_abs_ref", "l2_relative"):
        assert type(values[k]) is float and math.isfinite(values[k]) and values[k] >= 0
    assert (values["n_changed"] == 0) == (values["max_abs"] == 0) == (values["l2_relative"] == 0)


def check_receipt(receipt, audit=False):
    """CPU-only structural verification. Numerical acceptance is an external decision."""
    assert isinstance(receipt, dict) and type(audit) is bool
    n = (EDGE//14)**2
    bounds = {"local":list(range(0, n+1, WINDOW)), "global":[0, n]}
    expected = _metadata(n, bounds, 32, 28, 4)
    actual = dict(receipt)
    if audit:
        local, full, dense = _digests(n, WINDOW)
        expected.update(verified_calls=32, dense_checks=28, fp64_checks=2,
                        mask_sha={"local":local, "global":full}, dense_local_sha=dense,
                        visible={"local":n*WINDOW, "global":n*n})
        entries = actual.pop("drift", None)
        assert isinstance(entries, list) and len(entries) == len(LOCAL)
        nodes = {"layer", "packed_shape", "restored_shape", "packed_fp64", "dense_fp64"}
        for i, entry in zip(LOCAL, entries, strict=True):
            assert isinstance(entry, dict) and set(entry) == nodes.union(METRICS)
            assert type(entry["layer"]) is int and entry["layer"] == i
            for key in ("packed_shape", "restored_shape"):
                assert type(entry[key]) is list and all(type(k) is int for k in entry[key])
            assert entry["packed_shape"] == [n//WINDOW*mr.HEADS, WINDOW, mr.WIDTH//mr.HEADS]
            assert entry["restored_shape"] == [mr.HEADS, n, mr.WIDTH//mr.HEADS]
            _check_drift({k:entry[k] for k in METRICS}, n*mr.WIDTH)
            for key in ("packed_fp64", "dense_fp64"):
                if i in PROBES:
                    _check_drift(entry[key], n*mr.WIDTH)
                else:
                    assert entry[key] is None
    assert json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True)
    return True
