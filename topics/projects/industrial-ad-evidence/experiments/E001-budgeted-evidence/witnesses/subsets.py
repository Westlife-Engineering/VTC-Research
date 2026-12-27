"""Exact subset fields. Bit i is the i-th reference in the verified bank order."""

import numpy as np

FULL = 255
SIDES = (280, 392, 588, 784)
LEAVE = [FULL ^ (1 << j) for j in range(8)]
SPECIAL = ("second", "worst_image")
ORDER = tuple(range(1, FULL + 1))


def fields(d):
    if d.ndim != 3 or d.shape[-1] != 8 or not np.isfinite(d).all():
        raise ValueError("expected finite per-reference maps")
    bank = np.ascontiguousarray(np.moveaxis(d, -1, 0))

    def walk(start, parent, mask):
        for j in range(start, 8):
            v = bank[j] if parent is None else np.minimum(parent, bank[j])
            sub = mask | (1 << j)
            yield sub, v
            yield from walk(j + 1, v, sub)

    yield from walk(0, None, 0)


def worst(values):
    """Return the most extreme raw score and its omitted index, breaking ties in bank order."""
    scores = values[np.array(LEAVE) - 1]
    drop = scores.argmax(0)
    return scores[drop, np.arange(len(drop))], drop
