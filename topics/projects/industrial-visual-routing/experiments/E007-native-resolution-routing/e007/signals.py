"""Image-level visual signals, ported from E006 severity/risk.py, map_shape/shape.py,
tail_mixture/tm_data.py, peak_balance/pkb_grid.py and concentration/cp_maps.py.

Inputs are raw FP32 cosine-distance maps with four rows per image: the merger distance and
the block 8, 16, 24 patch maxima. All arithmetic is FP64, as in the E006 replays.

Two mappings of the 576-cell quantities are computed side by side:
  default  v1, v2, v3 keep 1, 2, 3 top cells;  CP31 uses the top N/12 over the top N/3.
  plain    v1, v2, v3 keep 1, 2, 3 top cells;  CP31 keeps the top 48 over the top 192.
  wide     v1, v2, v3 grow with the grid (k * N / 576 cells); CP31 as the default.
Gates and thresholds are never rescaled: every scalar is standardised by the product's own
normal references.
"""
from __future__ import annotations

import numpy as np

FLOOR = 1e-8
MAD_TO_SD = 1.4826
PKB0131 = (-0.375, -0.0625)  # Z((1-a)(v1+v2)/2 + a v1 - g G) = Z(0.3125 v1 + 0.6875 v2 + 0.0625 G)
TM0190 = (0, 12, -0.125)  # Z((i v1 + (20-i-j) v2 + j v3)/20 - g G) = Z(0.4 v2 + 0.6 v3 + 0.125 G)
MS0297 = (2, -0.5)  # Z(top-k mean of the four-layer field - g G) = Z((v1+v2)/2 + 0.5 G)
STANDARDISED = ("pkb", "tm", "ms", "pkb_w", "tm_w", "ms_w")


def layer_constants(normal):
    """Per-layer median and MAD over every normal reference image and cell."""
    u = np.asarray(normal, dtype=np.float64)
    loc = np.median(u, axis=(0, 2))
    disp = np.median(np.abs(u - loc[None, :, None]), axis=(0, 2))
    return loc, np.maximum(disp, FLOOR)


def round_ratio(value, reference, target):
    return max(1, int((value * target + reference // 2) // reference))


def peak_scales(cells, wide):
    return tuple(round_ratio(k, 576, cells) for k in (1, 2, 3)) if wide else (1, 2, 3)


def concentration_pair(cells, plain):
    return (48, 192) if plain else (round_ratio(1, 12, cells), round_ratio(1, 3, cells))


def fields(maps, loc, disp):
    """(4, N) raw maps -> four-layer field and the block 8/16/24 three-layer field."""
    z = (np.asarray(maps, dtype=np.float64) - loc[:, None]) / disp[:, None]
    return z.mean(0), z[1:].mean(0)


def tails(field, scales):
    # Ascending sort, last k entries: the operation order of the E006 replays (FP64 bit pattern).
    ordered = np.sort(field)
    return {k: ordered[-k:].mean() for k in set(scales)}, field.mean()


def pkb(peak, background):
    a, g = PKB0131
    return (1.0 - a) * peak[2] + a * peak[1] - g * background


def tm(peak, background):
    i, j, g = TM0190
    return (i * peak[1] + (20 - i - j) * peak[2] + j * peak[3]) / 20 - g * background


def ms(peak, background):
    k, g = MS0297
    return peak[k] - g * background


def concentration(three, pair):
    """Positive part of the three-layer field, descending: top-k mass over top-m mass."""
    k, m = pair
    assert 1 <= k < m <= len(three), "bad concentration pair"
    mass = np.cumsum(np.sort(np.maximum(three, 0.0))[::-1], dtype=np.float64)
    return mass[k - 1] / mass[m - 1] if mass[m - 1] > 0.0 else 0.0


def raw_signals(maps, loc, disp, cells):
    four, three = fields(maps, loc, disp)
    out = {}
    for wide in (False, True):
        s = peak_scales(cells, wide)
        peak, background = tails(four, s)
        v = {k: peak[s[k - 1]] for k in (1, 2, 3)}
        suffix = "_w" if wide else ""
        out["pkb" + suffix] = pkb(v, background)
        out["tm" + suffix] = tm(v, background)
        out["ms" + suffix] = ms(v, background)
    out["cp31"] = concentration(three, concentration_pair(cells, False))
    out["cp31_plain"] = concentration(three, concentration_pair(cells, True))
    return out


class SignalModel:
    """Product constants fitted on the leave-image-out maps of the normal references."""

    def __init__(self, normal, cells):
        normal = np.asarray(normal)  # (references, 4, N) FP32
        assert normal.ndim == 3 and normal.shape[1] == 4 and normal.shape[2] == cells >= 192, "normal maps"
        self.cells = int(cells)
        self.loc, self.disp = layer_constants(normal)
        raw = [raw_signals(normal[i], self.loc, self.disp, self.cells) for i in range(len(normal))]
        self.center, self.spread = {}, {}
        for key in STANDARDISED:
            values = np.array([r[key] for r in raw])
            loc = np.median(values)
            self.center[key] = loc
            self.spread[key] = np.maximum(np.median(np.abs(values - loc)), FLOOR)

    def __call__(self, maps):
        raw = raw_signals(maps, self.loc, self.disp, self.cells)
        out = {k: (raw[k] - self.center[k]) / self.spread[k] / MAD_TO_SD for k in STANDARDISED}
        out["cp31"], out["cp31_plain"] = raw["cp31"], raw["cp31_plain"]
        return out

    def state(self):
        return dict(cells=self.cells, loc=self.loc.tolist(), disp=self.disp.tolist(),
                    center={k: float(v) for k, v in self.center.items()},
                    spread={k: float(v) for k, v in self.spread.items()},
                    concentration_pair=list(concentration_pair(self.cells, False)),
                    wide_peaks=list(peak_scales(self.cells, True)))
