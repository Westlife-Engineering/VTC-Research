"""R79. CPU BF16 direction coding and blockwise CPU/CUDA FP32 reconstruction."""
from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np
import torch


MODES = ("raw4", "mixed4", "raw8", "mixed8")
WIDTH = 3584
BLOCK = 512
CHUNK = 576
SEED = 42
# Nearest FP32 to 1/sqrt(512). Exact Python float literal on both paths.
_SCALE = float.fromhex("0x1.6a09e6p-5")


def bits(mode):
    if mode not in MODES:
        raise ValueError(f"invalid merger code mode {mode!r}")
    return int(mode[-1])


def mixed(mode):
    bits(mode)
    return mode.startswith("mixed")


def _bytes(x):
    return memoryview(x.detach().contiguous().view(torch.uint8).cpu().numpy()).cast("B")


def fingerprint(x):
    """Hash row-major bytes, as in runio.sha_tensor. No dtype or shape header."""
    h = hashlib.sha256()
    for part in x.split(CHUNK):
        h.update(_bytes(part))
    return h.hexdigest()


@lru_cache(maxsize=1)
def _table():
    rng = np.random.Generator(np.random.PCG64(SEED))
    perm = rng.permutation(WIDTH).astype(np.int64)
    signs = rng.integers(0, 2, WIDTH, dtype=np.int8) * 2 - 1
    return (torch.from_numpy(perm), torch.from_numpy(np.argsort(perm).astype(np.int64)),
            torch.from_numpy(signs.astype(np.float32)))


@lru_cache(maxsize=None)
def _inverse_table(device):
    _, inverse, signs = _table()
    return inverse.to(device), signs.to(device)


def metadata(mode):
    b = bits(mode)
    out = dict(version=1, mode=mode, bits=b, mixed=mixed(mode), width=WIDTH,
               row_bytes=WIDTH*b//8, packed_dtype="uint8" if b == 4 else "int8",
               code_max=(1 << (b-1))-1, scale_bytes_per_row=0)
    if mixed(mode):
        perm, inv, signs = _table()
        out.update(seed=SEED, generator="PCG64", block=BLOCK,
                   scale_hex=_SCALE.hex(), perm_sha=fingerprint(perm),
                   signs_sha=fingerprint(signs), inverse_sha=fingerprint(inv),
                   cpu_table_bytes=(perm.nbytes+inv.nbytes+signs.nbytes),
                   cuda_table_bytes=(inv.nbytes+signs.nbytes))
    else:
        out.update(cpu_table_bytes=0, cuda_table_bytes=0)
    return out


def _check(x, mode, chunk, *, raw):
    b = bits(mode)
    if type(chunk) is not int or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    cols = WIDTH if raw else WIDTH*b//8
    dtype = torch.bfloat16 if raw else (torch.uint8 if b == 4 else torch.int8)
    devices = ("cpu",) if raw else ("cpu", "cuda")
    if not (isinstance(x, torch.Tensor) and x.layout == torch.strided and
            x.device.type in devices and x.dtype == dtype and x.ndim == 2 and
            x.shape[1] == cols and len(x) > 0):
        raise ValueError(f"expected nonempty {devices} {dtype} matrix with {cols} columns")


def _butterfly(x):
    """Consume a private contiguous FP32 buffer. No matrix multiplication."""
    y = torch.empty_like(x)
    stride = 1
    while stride < BLOCK:
        a, b = x.view(len(x), -1, 2, stride).unbind(2)
        s, d = y.view(len(y), -1, 2, stride).unbind(2)
        torch.add(a, b, out=s)
        torch.sub(a, b, out=d)
        x, y = y, x
        stride *= 2
    return x.mul_(_SCALE)


def _quantize(raw, mode):
    x = raw.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    peak = x.abs().amax(dim=1, keepdim=True)
    if not bool(torch.isfinite(peak).all()):
        raise ValueError("nonfinite merger row")
    if mixed(mode):
        perm, _, signs = _table()
        # A common power of two per row prevents overflow in the unscaled
        # butterfly. The factor cancels at absmax and is never stored.
        _, exp = torch.frexp(peak)
        factor = torch.ldexp(torch.ones_like(peak), -exp.clamp(-120, 120))
        x.mul_(factor)
        x = _butterfly(x.index_select(1, perm).mul_(signs))
        peak = x.abs().amax(dim=1, keepdim=True)
    # True zero rows have a unique code. Detect accidental flushing of a
    # whole nonzero BF16 row rather than silently replacing it with zero.
    zero = peak.eq(0)
    if bool(zero.any()):
        values = raw.contiguous().view(torch.int16)[zero.flatten()]
        if bool((values & 0x7fff).any()):
            raise ValueError("nonzero row collapsed to zero")
    limit = (1 << (bits(mode)-1))-1
    return x.div_(peak.masked_fill(zero, 1.0)).mul_(limit).round_().to(torch.int8)


def _encode(raw, mode):
    q = _quantize(raw, mode)
    if bits(mode) == 8:
        return q
    low = q[:, 0::2].to(torch.uint8).bitwise_and_(15)
    high = q[:, 1::2].to(torch.uint8).bitwise_and_(15)
    return low.bitwise_or_(high.bitwise_left_shift_(4))


@torch.no_grad()
def encode(raw, mode, *, chunk=CHUNK):
    """CPU BF16 [rows,3584] -> contiguous CPU uint8/int8 packed rows."""
    _check(raw, mode, chunk, raw=True)
    b = bits(mode)
    output = torch.empty((len(raw), WIDTH*b//8), dtype=torch.uint8 if b == 4 else torch.int8,
                         device="cpu")
    with torch.autocast("cpu", enabled=False):
        for i in range(0, len(raw), chunk):
            output[i:i+chunk].copy_(_encode(raw[i:i+chunk], mode))
    return output


def _unpack(data, mode):
    if bits(mode) == 8:
        return data
    nibbles = torch.empty((len(data), WIDTH), device=data.device, dtype=torch.uint8)
    nibbles[:, 0::2] = data & 15
    nibbles[:, 1::2] = data >> 4
    return nibbles.bitwise_xor_(8).view(torch.int8).sub_(8)


def _invalid(q, mode):
    # Check signed minima explicitly. abs(int8(-128)) would overflow.
    limit = (1 << (bits(mode)-1))-1
    lo, hi = torch.aminmax(q, dim=1)
    canonical = (lo == -limit) | (hi == limit) | ((lo == 0) & (hi == 0))
    return ((lo < -limit) | (hi > limit) | ~canonical).any()


def _restore(q, mode):
    x = q.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    if mixed(mode):
        inverse, signs = _inverse_table(x.device)
        x = _butterfly(x).mul_(signs).index_select(1, inverse)
        x.masked_fill_(x == 0, 0.0)  # Canonical +0 bytes for the cross-device SHA.
    return x


@torch.no_grad()
def decode(packed, mode, *, chunk=CHUNK):
    """Restore FP32 rows on the input device. Call the existing unit_rows next."""
    _check(packed, mode, chunk, raw=False)
    output = torch.empty((len(packed), WIDTH), dtype=torch.float32, device=packed.device)
    flags = []
    with torch.autocast(packed.device.type, enabled=False):
        for i in range(0, len(packed), chunk):
            q = _unpack(packed[i:i+chunk], mode)
            flags.append(_invalid(q, mode))
            output[i:i+chunk].copy_(_restore(q, mode))
        if bool(torch.stack(flags).any()):
            raise ValueError("reserved code or noncanonical row maximum")
    return output


@torch.no_grad()
def audit(raw, packed, mode, *, chunk=CHUNK):
    """CPU replay and FP64 direction diagnostics. Returns compact JSON fields."""
    _check(raw, mode, chunk, raw=True)
    _check(packed, mode, chunk, raw=False)
    if packed.device.type != "cpu" or len(packed) != len(raw):
        raise ValueError("audit requires row-aligned CPU tensors")
    limit = (1 << (bits(mode)-1))-1
    decoded = hashlib.sha256()
    cosine = []
    zeros = endpoints = zero_codes = 0
    with torch.autocast("cpu", enabled=False):
        for i in range(0, len(raw), chunk):
            src, data = raw[i:i+chunk], packed[i:i+chunk]
            if not torch.equal(_encode(src, mode), data):
                raise ValueError("packed bytes differ from source replay")
            restored = decode(data, mode, chunk=chunk)
            decoded.update(_bytes(restored))
            q = _unpack(data, mode)
            endpoints += int((q.abs() == limit).sum())
            zero_codes += int((q == 0).sum())
            x, y = src.double(), restored.double()
            nx = torch.linalg.vector_norm(x, dim=1)
            ny = torch.linalg.vector_norm(y, dim=1)
            if not torch.equal(nx == 0, ny == 0):
                raise ValueError("zero-row mismatch")
            valid = nx > 0
            zeros += int((~valid).sum())
            dot = (x*y).sum(dim=1)
            cosine.append(dot[valid]/(nx[valid]*ny[valid]))
            del x, y, restored
    c = torch.cat(cosine)
    if not bool(torch.isfinite(c).all()) or bool((c.abs() > 1+1e-12).any()):
        raise ValueError("invalid directional cosine")
    c.clamp_(-1, 1)
    return dict(mode=mode, rows=len(raw), raw_sha=fingerprint(raw),
                packed_sha=fingerprint(packed), decoded_sha=decoded.hexdigest(),
                bytes=packed.nbytes, raw_bytes=raw.nbytes, decoded_bytes=raw.numel()*4,
                zero_rows=zeros, cosine_rows=len(c), zero_codes=zero_codes,
                endpoint_codes=endpoints, cosine_min=float(c.min()) if len(c) else None,
                cosine_mean=float(c.mean()) if len(c) else None)
