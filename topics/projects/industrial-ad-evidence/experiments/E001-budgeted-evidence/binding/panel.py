"""MB01. One background, crossed sides of colored stamps, independent word and option order."""
from itertools import product

import numpy as np
from PIL import Image

from common import PRODUCTS, EXPAND, product_rows, sha
from roles.data import load_rgb

P = PRODUCTS + EXPAND
SIDE = 392
CS = tuple(product((1, -1), repeat=2))
QA = (
    ("color", 1, "Which side of the image has the red mark?", ("Left", "Right")),
    ("color", -1, "Which side of the image has the blue mark?", ("Left", "Right")),
    ("shape", 1, "Which side of the image has the round dot?", ("Left", "Right")),
    ("shape", -1, "Which side of the image has the horizontal line?", ("Left", "Right")),
    ("bound", 1, "What color is the round dot?", ("Red", "Blue")),
    ("bound", -1, "What color is the horizontal line?", ("Red", "Blue")),
)


def questions():
    return [dict(task=task, sign=s, order=o, answers=list(a),
                 prompt=stem + " Answer " + " or ".join(a[::o]) + " only.")
            for task, s, stem, a in QA for o in (1, -1)]


def target(q, c, s):
    return q["sign"] * dict(color=c, shape=s, bound=c*s)[q["task"]]


def rows(names, start, stop):
    assert names and len(set(names)) == len(names) and 0 <= start < stop <= 16
    for name in names:
        p = P[name]
        rr = product_rows(p, "trainfit", ("trainfit",))["trainfit"]
        assert len(rr) == 16 and all(not x["label"] for x in rr)
        yield from rr[start:stop]


def base(r):
    return np.asarray(load_rgb(r).resize((SIDE, SIDE), Image.Resampling.BICUBIC))


def centers(r):
    y = [5, 7, 9][int(sha(("MB01/" + r["id"]).encode())[:7], 16) % 3]
    return ((3, y), (11, y))


def stencil(size, shape):
    w, h = {"large": (40, 10), "small": (20, 4)}[size]
    coords = np.arange(56) - 27.5
    y, x = np.meshgrid(coords, coords, indexing="ij")
    if shape == 1:
        # Mirror a quarter disk to make the two ink areas exactly identical.
        quadrant = (x*x + y*y)[:28, :28]
        index = np.argsort(quadrant.ravel(), kind="stable")[:w*h//4]
        m = np.zeros((56, 56), dtype=bool)
        m[:28, :28].flat[index] = True
        m |= np.flipud(m).copy()
        m |= np.fliplr(m).copy()
    else:
        assert shape == -1
        m = (abs(x) < w/2) & (abs(y) < h/2)
    assert m.sum() == w*h
    return m


def edit(rgb, xy, size, c, s):
    assert (c, s) in CS and rgb.shape == (392, 392, 3)
    result = rgb.copy()
    for (x, y), side in zip(xy, (1, -1), strict=True):
        sl = result[(y-1)*28:(y+1)*28, (x-1)*28:(x+1)*28]
        sl[stencil(size, s*side)] = (247, 28, 28) if c*side == 1 else (28, 68, 247)
    return Image.fromarray(result)


def cells(x, y):
    return np.array([14*j+i for j in (y-1, y) for i in (x-1, x)])


def layouts(xy):
    (xl, y), (xr, yr) = xy
    assert y == yr
    d = 4 if y <= 7 else -4
    left, right = cells(xl, y), cells(xr, y)
    dl, dr = cells(xl, y+d), cells(xr, y+d)
    blocked = np.concatenate([left, right, dl, dr])
    grid = np.arange(196).reshape(14, 14)[::2, ::2].ravel()
    remaining = np.setdiff1d(grid, blocked)
    assert len(set(blocked)) == 16 and len(remaining) == 45
    bg = remaining[np.linspace(0, len(remaining)-1, 41).round().astype(int)]
    lookup = np.arange(196)
    lookup[left] = right
    lookup[right] = left
    layouts = {}
    for name, a, b in (("both", left, right), ("left", left, dr),
                       ("right", dl, right), ("neither", dl, dr)):
        ids = np.sort(np.concatenate([a, b, bg]))
        assert len(set(ids)) == 49
        layouts[name] = ids
    return dict(full=np.arange(196), grid=grid, swap=lookup[layouts["both"]],
                marks=np.isin(layouts["both"], np.concatenate([left, right])), **layouts)
