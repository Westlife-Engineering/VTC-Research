"""Geometry and normal patch retrieval. No inference or label dependencies."""
from dataclasses import dataclass
import numpy as np

SIDE = 24
HEIGHT, WIDTH = 4, 6
Y, X = np.mgrid[:SIDE-HEIGHT+1, :SIDE-WIDTH+1].reshape(2, -1)
GLOBAL = np.arange(SIDE**2).reshape(SIDE, SIDE)[1::2, 1::2].flatten()


def rows(window):
    y, x = window
    if not (0 <= y <= SIDE - HEIGHT and 0 <= x <= SIDE - WIDTH):
        raise ValueError("window outside grid")
    return ((y + np.arange(HEIGHT))[:, None] * SIDE + x + np.arange(WIDTH)).flatten()


def windows(heat, second=None):
    """Highest cell, then highest remaining cell admitting a disjoint window."""
    if heat.size != SIDE**2 or not np.isfinite(heat).all():
        raise ValueError("invalid proposal")
    valid = np.ones(Y.shape, bool)
    out = []
    for current in [heat, heat if second is None else second]:
        if current.size != SIDE**2 or not np.isfinite(current).all():
            raise ValueError("invalid proposal")
        for peak in np.argsort(-current.flatten(), kind="stable"):
            r, c = divmod(peak, SIDE)
            ok = valid & (Y <= r) & (Y + HEIGHT > r) & (X <= c) & (X + WIDTH > c)
            if ok.any():
                d2 = (2*(Y-r)+HEIGHT-1)**2 + (2*(X-c)+WIDTH-1)**2
                k = np.where(ok, d2, np.inf).argmin()
                y, x = int(Y[k]), int(X[k])
                out.append((y, x))
                valid &= (abs(Y-y) >= HEIGHT) | (abs(X-x) >= WIDTH)
                break
    return tuple(out)


def descriptors(rgb):
    """One 8×8 RGB sample grid per cell, with no shared pixels or interpolation."""
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) < SIDE*8:
        raise ValueError("require RGB of sufficient resolution")
    def coords(n):
        return (np.arange(SIDE*8)*2+1)*n//(SIDE*16)
    pixels = rgb[coords(len(rgb))[:, None], coords(rgb.shape[1])]
    return pixels.reshape(SIDE, 4, 2, SIDE, 4, 2, 3).mean(
        (2, 5), dtype=np.float32).transpose(0, 2, 1, 3, 4).reshape(SIDE, SIDE, 48)


def replace_center(rgb, window):
    """Perturb every original pixel whose center lies in the window."""
    y, x = window
    def inside(n, start, size):
        index = (np.arange(n)*2+1)*SIDE//(2*n)
        return (index >= start) & (index < start + size)
    result = rgb.copy()
    result[np.ix_(inside(len(rgb), y, HEIGHT), inside(rgb.shape[1], x, WIDTH))] ^= 255
    return result


@dataclass(frozen=True)
class Match:
    rid: int
    y: int
    x: int
    mse: float

    @property
    def indices(self):
        return rows((self.y, self.x))


def retrieve(query, bank, window, *, use_center=False, radius=1):
    """Rank one best valid patch per reference. Use identical support across candidates."""
    y, x = window
    rows(window)
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1].reshape(2, -1)
    ok = (0 <= y+dy) & (y+dy <= SIDE-HEIGHT) & (0 <= x+dx) & (x+dx <= SIDE-WIDTH)
    dy, dx = dy[ok], dx[ok]
    # Common support avoids different overlaps winning by dropping hard borders.
    a, b = np.mgrid[y-2:y+HEIGHT+2, x-2:x+WIDTH+2].reshape(2, -1)
    valid = ((a+dy.min() >= 0) & (a+dy.max() < SIDE)
             & (b+dx.min() >= 0) & (b+dx.max() < SIDE))
    center = (a >= y) & (a < y+HEIGHT) & (b >= x) & (b < x+WIDTH)
    keep = valid & (center if use_center else ~center)
    a, b = a[keep], b[keep]
    if len(a) == 0:
        raise ValueError("no valid support")
    delta = bank[:, a+dy[:, None], b+dx[:, None]] - query[a, b]
    loss = np.square(delta).mean((-1, -2))
    best = []
    for rid, scores in enumerate(loss):
        k = scores.argmin()
        best.append(Match(rid, int(y+dy[k]), int(x+dx[k]), float(scores[k])))
    return sorted(best, key=lambda m: m.mse)
