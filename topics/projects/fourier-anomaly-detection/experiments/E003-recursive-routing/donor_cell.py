"""R42 cell-level reference identity diagnostics. NumPy only, no study state."""
from functools import lru_cache
from math import comb, prod

import numpy as np


_BLOCK = 8192


@lru_cache(maxsize=1)
def _pop16():
    # NumPy 1.24 has packbits but no vectorized bit_count.
    return np.fromiter((i.bit_count() for i in range(65536)), dtype=np.uint8, count=65536)


@lru_cache(maxsize=32)
def _miss_table(n, k):
    # Number of k-subsets disjoint from a union of size j. comb(m,k)=0 for m<k.
    return np.asarray([comb(n-j, k) for j in range(n+1)], dtype=np.int64)


def _shuffled(d):
    """Pseudo-donor j uses donor (j+p) mod n at corner p. No four-way copy."""
    n = d.shape[-1]
    worst = d[:, 0, :].copy()
    for p in range(1, 4):
        offset = p % n
        end = n - offset
        np.maximum(worst[:, :end], d[:, p, offset:], out=worst[:, :end])
        if offset:
            np.maximum(worst[:, end:], d[:, p, :offset], out=worst[:, end:])
    return worst.min(axis=1)


def _supplies(d, threshold):
    # At most 32 donor bits per corner. Padding bits always stay zero.
    packed = np.packbits(d <= threshold[:, None, None], axis=-1, bitorder="little")
    if packed.shape[-1] < 4:
        padded = np.zeros((len(d), 4, 4), dtype=np.uint8)
        padded[:, :, :packed.shape[-1]] = packed
        packed = padded
    words = np.empty((16, len(d)), dtype=np.uint32)
    words[:4] = packed.view("<u4")[:, :, 0].T
    a, b, c, e = words[:4]
    # 4 singleton, 6 pair, 4 triple and 1 quadruple unions, then the intersection.
    words[4], words[5], words[6] = a | b, a | c, a | e
    words[7], words[8], words[9] = b | c, b | e, c | e
    words[10], words[11] = words[4] | c, words[4] | e
    words[12], words[13] = words[5] | e, words[7] | e
    words[14], words[15] = words[4] | words[9], a & b & c & e
    halves = _pop16()[words.view(np.uint16)]
    return halves[:, ::2] + halves[:, 1::2]


def _probabilities(d, threshold, k):
    sizes = _supplies(d, threshold)
    lookup = _miss_table(d.shape[-1], k)
    total = lookup[0]
    miss = lookup[sizes]
    # Inclusion-exclusion over missed corners. Keep all cancellation in signed int64.
    retained = (total - miss[:4].sum(axis=0) + miss[4:10].sum(axis=0)
                - miss[10:14].sum(axis=0) + miss[14])
    common = total - miss[15]
    if np.any((common < 0) | (common > retained) | (retained > total)):
        raise ArithmeticError("inconsistent subset counts")
    return dict(probability=retained / total, common=common / total,
                intersection=sizes[15], min_supply=sizes[:4].min(axis=0))


def summarize(distance, k=8):
    """Summarize finite float32 distances of shape (..., 4, n), 1 <= n <= 32.

    The caller must remove the support query itself before assigning donor indices.
    Arrays in the result have the leading shape, including () for a single cell.
    k=None returns only the three full-input distances. Otherwise k is the size
    of a uniform subset of the supplied n distinct donor images, without replacement.
    """
    if (not isinstance(distance, np.ndarray) or distance.dtype != np.float32
            or distance.ndim < 2 or distance.shape[-2] != 4 or not 1 <= distance.shape[-1] <= 32):
        raise ValueError("expected float32 ndarray (..., 4, n) with 1 <= n <= 32")
    n = distance.shape[-1]
    if k is not None:
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 1 <= k <= n:
            raise ValueError("k must be None or an integer from 1 to n")
        k = int(k)
    leading = distance.shape[:-2]
    count = prod(leading)
    types = dict(independent=np.float32, joint=np.float32, shuffled=np.float32)
    if k is not None:
        types.update(probability=np.float64, common=np.float64, intersection=np.uint8, min_supply=np.uint8)
    out = {name: np.empty(count, dtype=t) for name, t in types.items()}
    # Avoid an unbounded reshape copy for a transposed or strided batch.
    flat = distance.reshape(count, 4, n) if distance.flags.c_contiguous or count <= _BLOCK else None
    for start in range(0, count, _BLOCK):
        stop = min(count, start + _BLOCK)
        sl = slice(start, stop)
        if flat is None:
            d = distance[np.unravel_index(np.arange(start, stop), leading)]
        else:
            d = flat[sl]
        d = np.ascontiguousarray(d)
        if not np.isfinite(d).all():
            raise ValueError("non-finite distance, remove excluded donors before summarizing")
        threshold = d.min(axis=2).max(axis=1)
        out["independent"][sl] = threshold
        out["joint"][sl] = d.max(axis=1).min(axis=1)
        out["shuffled"][sl] = _shuffled(d)
        if k is not None:
            for name, values in _probabilities(d, threshold, k).items():
                out[name][sl] = values
    return {name: values.reshape(leading) for name, values in out.items()}

