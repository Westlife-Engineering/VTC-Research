"""DOSE3. Exact counterpart decomposition for after-resize integer patch moves."""

from itertools import product
import numpy as np
from common import expired, save, parent_file
from dose.geometry import REGIONS, PATHS, SIDES
from dose.probe import SITES, load, observe, point_at, flags, boot
from scorecard import parents, read, table

PATH_MOVES = ("patchP", "patchM", "cellP", "cellM")
TERMS = ("original", "raw_common", "raw_regroup", "actual_unshifted", "actual_common", "moved")


def correspondence(name, side):
    delta = PATHS[name][SIDES.index(side)]
    assert delta % 14 == 0
    delta //= 14
    n = side // 14
    y, x = np.unravel_index(np.arange(n * n), (n, n))
    common = (y - delta >= 0) & (y - delta < n) & (x + delta >= 0) & (x + delta < n)
    src = np.flatnonzero(common)
    dst = (y[src] - delta) * n + x[src] + delta
    assert len(np.unique(dst)) == len(src) == (n - abs(delta)) ** 2
    np.testing.assert_array_equal(point_at(src, side, "raw"), point_at(dst, side, name))
    if abs(delta) == 2:

        def labels(ids):
            return (ids // n // 2) * (n // 2) + (ids % n) // 2

        assert np.all(labels(dst) - labels(src) == (1 - n // 2) * (delta // 2))
    return src, dst


def transfer(x, src, dst):
    result = np.full_like(x, -np.inf)
    result[:, dst] = x[:, src]
    return result


def responses(a, b, side, name, coords):
    src, dst = correspondence(name, side)
    y = [
        observe(z, side, current, coords)
        for z, current in [
            (a, "raw"),
            (transfer(a, src, src), "raw"),
            (transfer(a, src, dst), name),
            (transfer(b, dst, src), "raw"),
            (transfer(b, dst, dst), name),
            (b, name),
        ]
    ]
    if name.startswith("cell"):
        for i, j in ((1, 2), (3, 4)):
            for key in ("fit", "base", "y", "c", "point"):
                np.testing.assert_array_equal(y[i][key], y[j][key])
    return y


def decompose(values):
    a, b, c, d, e, f = values
    regroup = (c - b + e - d) / 2.0
    before = (d - b + e - c) / 2.0
    parts = dict(border_out=b - a, regroup=regroup, map_change=before, border_in=f - e)
    assert np.isclose(sum(parts.values()), f - a)
    return dict(**dict(zip(TERMS, values)), net=f - a, **parts)


def contrast(a, b, side, name):
    n = side // 14
    delta = PATHS[name][SIDES.index(side)] // 14
    step = (1 - n) * delta
    old, new = correspondence(name, side)
    rest = []
    for j, (row, col) in enumerate(REGIONS):
        y, x = row * n // 1024, col * n // 1024
        ids = (np.arange(y - 1, y + 2)[:, None] * n + np.arange(x - 1, x + 2)).ravel()
        assert np.isin(ids, old).all()
        # All three-by-three bank neighborhoods of these patches lie inside the overlap.
        for group, offset in ((ids, 0), (ids + step, -step)):
            for query in group:
                dy, dx = (query // n) // 2, (query % n) // 2
                keep = (
                    np.arange(2 * dy - 2, 2 * dy + 4)[:, None] * n + np.arange(2 * dx - 2, 2 * dx + 4)
                ).ravel()
                assert np.isin(keep + offset, old).all()

        def get(h, k):
            z = h[16:, k].astype(float).reshape(16, 49, 9)
            clean = z[:, 0, :]
            target = z[:, 1:].reshape(16, 4, 6, 2, 9)[:, j, :, 0]
            return clean, target, target - clean[:, None, :]

        orig, arc, change = get(a, ids)
        moved, arc2, change2 = get(b, ids + step)
        window = lambda y, x: (y // 8, x // 8)
        for k, dose in enumerate((4, 8, 16, 32, 64, 128)):
            d = change[:, k]
            e = change2[:, k]
            rest.append(
                dict(
                    path=name,
                    side=side,
                    site=j,
                    dose=dose,
                    cross=int(window(y, x) != window(y - delta, x + delta)),
                    n=d.size,
                    base_mae=np.abs(orig - moved).mean(),
                    arc_mae=np.abs(arc[:, k] - arc2[:, k]).mean(),
                    original_change=np.abs(d).mean(),
                    moved_change=np.abs(e).mean(),
                    change_mae=np.abs(d - e).mean(),
                    same=int((d == e).sum()),
                    amplitude_orig=d.max(-1).mean(),
                    amplitude_moved=e.max(-1).mean(),
                    total_drift=np.abs(d - e).sum() / (np.abs(d).sum() + np.abs(e).sum() + 1.0e-15),
                )
            )
    return rest


def main():
    source = parents()[0]
    jobs = read(source)["jobs"]
    with np.load(parent_file(source, "responses.npz")) as saved:
        coords = saved["coords"]
    rows = []
    moves = []
    summary = []
    checks = []
    for side in SIDES:
        a = load(jobs["raw"], side)
        for name in PATH_MOVES:
            expired()
            b = load(jobs[name], side)
            checks.extend(contrast(a, b, side, name))
            seq = responses(a, b, side, name, coords)
            for group, cut in product(SITES, ("fixed", "local")):
                meta = dict(path=name, side=side, group=group, cut=cut)
                stats = []
                states = []
                for step, z in zip(TERMS, seq):
                    t = (seq[0] if cut == "fixed" else z)["fit"].max()
                    h, r = flags(z, t, slice(None), SITES[group])
                    states.append(h)
                    stats.append(r)
                    rows.append(dict(**meta, step=step, t=t, **r))
                for key in ("strict", "alarm", "localized", "tail", "persistent", "point", "order_hit"):
                    summary.append(dict(**meta, term=key, **decompose([float(r[key]) for r in stats])))
                if name.startswith("cell"):
                    for i, j in ((1, 2), (3, 4)):
                        np.testing.assert_array_equal(states[i], states[j])
                if cut == "fixed":
                    for i, j in ((0, 1), (1, 2), (3, 4), (1, 3), (2, 4), (4, 5), (0, 5)):
                        v = boot(states[i], states[j])
                        moves.append(dict(**meta, start=TERMS[i], end=TERMS[j], **v))
    table("transport.csv", summary)
    table("steps.csv", rows)
    table("center.csv", checks)
    table("edits.csv", moves)
    save("summary.json", dict(jobs=jobs, verified=True, terms=TERMS, paths=PATH_MOVES))


if __name__ == "__main__":
    main()
