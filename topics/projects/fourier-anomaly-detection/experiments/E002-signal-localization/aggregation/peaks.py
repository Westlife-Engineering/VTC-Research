"""Read four fixed, fully contained small-window masses per native main window."""
from functools import lru_cache

import numpy as np

from signalops.windows import grid


def _bounds(origins, inner, slack):
    # Both endpoints of [origin, origin + slack] are legal. The last origin
    # may have been appended by grid(), so arithmetic stride division is unsafe.
    first = np.searchsorted(inner, origins, side='left')
    last = np.searchsorted(inner, origins + slack, side='right') - 1
    if np.any(first >= last):
        raise ValueError('each main window requires two distinct contained origins per axis')
    return first, last


@lru_cache(maxsize=32)
def indices(w, h):
    """Return immutable [n_main,4] indices into grid(w,h,5), ordered TL, TR, BL, BR.

    Rows follow grid(w,h,10), including extreme aspect ratios and flush edges.
    A geometry with fewer than four distinct contained corners anywhere fails.
    """
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0 for n in (w, h)):
        raise ValueError('expected positive integer native dimensions')
    w, h = int(w), int(h)
    x, y, side, _ = grid(w, h, 10)
    u, v, small_side, _ = grid(w, h, 5)
    xs, ys = np.unique(u), np.unique(v)
    left, right = _bounds(x, xs, side-small_side)
    top, bottom = _bounds(y, ys, side-small_side)
    first, last = top*len(xs), bottom*len(xs)
    corners = np.column_stack((first+left, first+right, last+left, last+right))
    corners.flags.writeable = False
    return corners


def scores(w, h, small):
    """Compute blind integer scores for the original 10% candidates.

    small is a native FP32-hotspot mass numerator vector (nonnegative int64)
    in grid(w,h,5) order. Mean is the sum of four values. Multiplication by
    four preserves both single-window and two-window comparisons within Mean.
    """
    corners = indices(w, h)
    w, h = int(w), int(h)
    if (not isinstance(small, np.ndarray) or small.dtype != np.int64
            or small.shape != grid(w, h, 5)[0].shape):
        raise ValueError('expected one int64 numerator per 5% grid window')
    largest = int(small.max())
    if small.min() < 0 or largest > 1000*(w*h)**2:
        raise ValueError('hotspot mass out of range')
    if largest > np.iinfo(np.int64).max // 4:
        raise OverflowError('four-window sum might exceed signed int64')
    values = small[corners]
    return {'Peak': values.max(axis=1), 'Mean': values.sum(axis=1, dtype=np.int64)}
