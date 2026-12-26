"""Fixed-grid rank fusion for a separate, label-free E002 development diagnostic."""

from __future__ import annotations

import numpy as np

from postmap.operators import _changes, _local, _order


PATCH = 14
EPS = 1e-6
SEED = 42
_INDEX = np.arange(PATCH)
_HIGH = _INDEX[:, None] + _INDEX[None, :] >= PATCH // 2
_SHUFFLE = np.zeros_like(_HIGH)
_SHUFFLE.ravel()[1:] = np.random.Generator(np.random.PCG64(SEED)).permutation(_HIGH.ravel()[1:])
# Round the analytic constants once. All data-dependent arithmetic is FP32 or integer.
_DCT = np.cos(np.pi / PATCH * _INDEX[:, None] * (_INDEX[None, :] + 0.5)) * np.sqrt(2.0 / PATCH)
_DCT[0] = 1.0 / np.sqrt(PATCH)
_DCT = _DCT.astype(np.float32)
for _constant in (_DCT, _HIGH, _SHUFFLE):
    _constant.setflags(write=False)


def _spec(cue, *, controls=("Raw",), join=True, **kwargs):
    return dict(controls=list(controls), setup=dict(
        patch=PATCH, cue=cue, join=join, rank="twice_midrank_full_cells",
        tie="raw_then_row_major", partial="raw", invalid=0, **kwargs))


_DCT_FRACTION = dict(transform="orthonormal DCT-II", high="u+v>=7", epsilon=EPS)
SPECS = {
    "Raw": dict(controls=[], setup=dict(identity_on_valid=True, invalid=0)),
    "DctJoin": _spec("high/AC", controls=("Raw", "DctOnly", "TotalJoin", "GradJoin", "Smooth",
                                       "Sharpen", "RotateJoin", "ShuffleJoin"), **_DCT_FRACTION),
    "DctOnly": _spec("high/AC", join=False, **_DCT_FRACTION),
    "TotalJoin": _spec("AC", transform="orthonormal DCT-II"),
    "GradJoin": _spec("internal squared differences/AC", epsilon=EPS),
    "Smooth": _spec("mean", side=3, support="all valid neighbors including center"),
    "Sharpen": _spec("2*raw-mean", side=3, support="all valid neighbors including center"),
    "RotateJoin": _spec("high/AC", rotation_degrees=180, support="full cells only", **_DCT_FRACTION),
    "ShuffleJoin": _spec("shuffled high/AC", seed=SEED, permutation="PCG64 labels on 195 row-major AC",
                         **_DCT_FRACTION),
}


def _validate(grid, valid, rgb):
    if not isinstance(grid, np.ndarray) or grid.ndim != 2 or grid.dtype != np.float32:
        raise ValueError("grid must be a 2D float32 array")
    if not isinstance(valid, np.ndarray) or valid.shape != grid.shape or valid.dtype != np.bool_:
        raise ValueError("valid must be a matching bool array")
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.float32 or rgb.ndim != 3
            or rgb.shape[0] != 3 or not rgb.size or not (0 <= rgb.min() and rgb.max() <= 1)):
        raise ValueError("expected finite FP32 effective RGB, 3 x h x w in [0,1]")
    h, w = rgb.shape[1:]
    vh, vw = (h + PATCH - 1) // PATCH, (w + PATCH - 1) // PATCH
    if valid.sum() != vh * vw or valid[:vh, :vw].shape != (vh, vw) or not valid[:vh, :vw].all():
        raise ValueError("validity does not match the effective RGB rectangle at step 14")
    values = grid[valid]
    if not (0 <= values.min() and values.max() <= 2):
        raise ValueError("valid model scores must be finite and in [0,2]")
    return h // PATCH, w // PATCH


def _energies(rgb):
    """Return AC, high AC, shuffled high AC and internal gradient energy on full cells."""
    h, w = rgb.shape[1:]
    rows, cols = h // PATCH, w // PATCH
    r, g, b = rgb[:, :rows * PATCH, :cols * PATCH]
    y = np.float32(.299) * r + np.float32(.587) * g + np.float32(.114) * b
    blocks = np.ascontiguousarray(y.reshape(rows, PATCH, cols, PATCH).transpose(0, 2, 1, 3))
    del y

    def grad(axis):
        d = np.diff(blocks, axis=axis)
        np.square(d, out=d)
        return d.sum(axis=(-2, -1), dtype=np.float32)

    gradient = grad(-1) + grad(-2)
    # Subtract an anchor first so an exactly flat block has exactly zero AC.
    blocks -= blocks[..., :1, :1].copy()
    blocks -= blocks.mean(axis=(-2, -1), keepdims=True, dtype=np.float32)
    energy = (_DCT @ blocks) @ _DCT.T
    del blocks
    energy[..., 0, 0] = 0
    np.square(energy, out=energy)

    def power(mask):
        # Use exactly the same reduction tree for all three sums. Skipping
        # excluded coefficients can otherwise round a subset above the total.
        return (energy * mask).sum(axis=(-2, -1), dtype=np.float32)

    return power(True), power(_HIGH), power(_SHUFFLE), gradient


def _assign(sorted_values, raw_ranks, cue, join):
    """Reassign a permutation of the original multiset using exact integer keys."""
    cue_ranks = _order(cue.ravel())[2]
    primary = raw_ranks + cue_ranks if join else cue_ranks
    # Stable lexsort makes the original C-order position the final tie breaker.
    order = np.lexsort((raw_ranks, primary))
    out = np.empty_like(sorted_values)
    out[order] = sorted_values
    levels = int(1 + np.count_nonzero(np.diff(primary[order])))
    return out.reshape(cue.shape), levels


def transform(grid: np.ndarray, valid: np.ndarray, rgb: np.ndarray) -> tuple[dict, dict]:
    """Return independent FP32 maps and JSON scalar diagnostics without file or label access."""
    rows, cols = _validate(grid, valid, rgb)
    full = np.s_[:rows, :cols]
    count = rows * cols
    n = int(valid.sum())
    raw = np.zeros(grid.shape, dtype=np.float32)
    raw[valid] = grid[valid]
    maps = {name: raw.copy() for name in SPECS}
    diag = dict(valid=n, invalid=grid.size-n, full=count, partial=n-count,
                low_ac=0, zero_ac=0, dct_levels=0, rotate_equal=0,
                shuffle_overlap=int(np.count_nonzero(_HIGH & _SHUFFLE)))
    key_levels = dict.fromkeys(SPECS, 0)
    if count:
        ac, high, shuffled, grad = _energies(rgb)
        denominator = ac + np.float32(EPS)
        ratio = high / denominator
        rotated = ratio[::-1, ::-1]
        smooth = _local(raw, valid)[0]["Smooth"][full]
        cues = dict(DctJoin=ratio, DctOnly=ratio, TotalJoin=ac, GradJoin=grad/denominator,
                    Smooth=smooth, Sharpen=np.float32(2)*raw[full]-smooth,
                    RotateJoin=rotated, ShuffleJoin=shuffled/denominator)
        diag.update(low_ac=int(np.count_nonzero(ac <= EPS)), zero_ac=int(np.count_nonzero(ac == 0)),
                    dct_levels=int(np.unique(ratio).size), rotate_equal=int(np.count_nonzero(ratio == rotated)))
        values = raw[full].ravel()
        order, groups, ranks = _order(values)
        sorted_values = values[order]
        key_levels["Raw"] = int(groups.size)
        for name, cue in cues.items():
            result, key_levels[name] = _assign(sorted_values, ranks, cue, SPECS[name]["setup"]["join"])
            maps[name][full] = result

    reference = _order(raw[valid])
    bits = np.sort(raw[valid].view(np.uint32))
    for name, result in maps.items():
        values = result[valid]
        if not np.array_equal(np.sort(values.view(np.uint32)), bits):
            raise ArithmeticError(f"valid FP32 multiset changed for {name}")
        changes = _changes(reference, values)
        diag[name+"_key_levels"] = key_levels[name]
        diag.update({name+"_"+k: v for k, v in changes.items()})
    return maps, diag
