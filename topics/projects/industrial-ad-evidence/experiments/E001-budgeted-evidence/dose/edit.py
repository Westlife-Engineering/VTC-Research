"""A family of equal-increment, fixed-support edits at six integer amplitudes."""

import numpy as np
from PIL import Image
from common import sha

DOSES = (4, 8, 16, 32, 64, 128)
SHAPES = ("line", "arc", "compact")
SITES = ((416, 416), (608, 608))
PHASES = ((0, 0), (7, -7))


def translate(im, phase):
    dx, dy = phase
    if dx == dy == 0:
        return im
    size = im.width
    assert im.height == size and max(abs(dx), abs(dy)) < size
    pos = np.arange(size)

    def index(d):
        a = pos - d
        return np.where(a < 0, -a, np.where(a >= size, 2 * size - 2 - a, a))

    return Image.fromarray(np.asarray(im)[np.ix_(index(dy), index(dx))])


def build(im, i, site, center=None):
    y0, x0 = SITES[site] if center is None else center
    y, x = np.mgrid[-24:25, -24:25].reshape(2, -1)
    angle = float(np.random.default_rng([9501, i, site]).uniform(-np.pi, np.pi))
    a, b = np.cos(angle), np.sin(angle)
    u = x * a + y * b
    v = -x * b + y * a
    area = (u / 16) ** 8
    costs = (area + v * v, area + (v - u * u / 28 + 3) ** 2, x * x + y * y)
    where = [np.argsort(z, kind="stable")[:64] for z in costs]
    arr = np.asarray(im)
    original = np.stack([arr[y0 + y[j], x0 + x[j]] for j in where]).astype(np.int16)
    above = (255 - original.max(0)).clip(0, 128)
    below = original.min(0).clip(0, 128)
    if np.sum(above**2) >= np.sum(below**2):
        room, sign = above, 1
    else:
        room, sign = below, -1
    keep = room.max(1) > 0
    coords = np.stack([np.column_stack((y0 + y[j[keep]], x0 + x[j[keep]])) for j in where])
    assert len(coords[0]) == keep.sum()
    first = sha(arr.tobytes())
    for dose in DOSES:
        delta = sign * np.minimum(room, dose)
        assert np.array_equal((delta != 0).any(1), keep)
        meta = dict(
            i=i,
            site=site,
            dose=dose,
            angle=angle,
            sign=sign,
            pixels=int(keep.sum()),
            base=first,
            peak=int(np.max(abs(delta))),
            l1=int(np.abs(delta).sum()),
            l2=float(np.linalg.norm(delta)),
            capped=int((room < dose).sum()),
            delta=sha(delta.tobytes()),
            hashes=[],
            coords=coords.tolist(),
        )
        variants = []
        for j in where:
            iy = y0 + y[j]
            ix = x0 + x[j]
            value = arr[iy, ix].astype(np.int16) + delta
            assert value.min() >= 0 and value.max() <= 255
            dest = arr.copy()
            dest[iy, ix] = value
            np.testing.assert_array_equal(dest[iy, ix].astype(np.int16) - arr[iy, ix], delta)
            meta["hashes"].append(sha(dest.tobytes()))
            variants.append(Image.fromarray(dest))
        yield meta, variants
