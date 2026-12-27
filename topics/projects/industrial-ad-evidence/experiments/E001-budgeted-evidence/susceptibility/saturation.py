"""Y14. Exact conditional allocation null by product, checkerboard and earlier success."""

from collections import defaultdict
from math import comb

import numpy as np
from common import parent_file, save, sha
from evidence.verify import groups
from scorecard import parents, read, table
from susceptibility.design import ALL
from susceptibility.real_score import windows
from susceptibility.outcomes import MODELS, CHANGES


def conditional(rows, level):
    groups = defaultdict(list)
    for p, board, pre, action, post in rows:
        key = (p, board, pre)[:level]
        groups[key].append((action, post - pre))
    # Each stratum has changes of at most one in absolute value.
    # If baseline success isn't stratified, enumerate both signs jointly.
    dist = np.array([1.0])
    start = 0
    expected = 0.0
    for subset in groups.values():
        n = len(subset)
        k = sum(int(t) for t, d in subset)
        a = sum(int(d > 0) for t, d in subset)
        b = sum(int(d < 0) for t, d in subset)
        expected += k * (a - b) / n
        local = np.zeros(a + b + 1)
        for i in range(min(a, k) + 1):
            for j in range(min(b, k - i) + 1):
                if 0 <= k - i - j <= n - a - b:
                    local[i - j + b] += comb(a, i) * comb(b, j) * comb(n - a - b, k - i - j) / comb(n, k)
        dist = np.convolve(dist, local)
        start -= b
    s = np.arange(len(dist)) + start
    assert np.allclose(dist.sum(), 1) and np.isclose(s @ dist, expected)
    total = sum(t * (post - pre) for p, g, pre, t, post in rows)
    return dict(
        n=len(rows),
        taken=sum(t for p, g, pre, t, post in rows),
        observed=total,
        half=sum(post - pre for p, g, pre, t, post in rows) / 2,
        expected=expected,
        residual=total - expected,
        sd=float(np.sqrt(dist @ ((s - expected) ** 2))),
        p_upper=float(dist[s >= total].sum()),
        p_lower=float(dist[s <= total].sum()),
        percentiles=(np.searchsorted(np.cumsum(dist), [0.025, 0.975]) + start).tolist(),
    )


def main():
    source = parents()[0]
    cfg = read(source)
    cells = defaultdict(list)
    for p in ALL:
        rows, h, g, refs = groups(p)
        assert cfg["index"][p]["ids"] == [r["id"] for r in rows]
        ix = g["pos"][g["tiny"][g["pos"]]]
        selected = []
        for i in ix:
            _, mask = windows(rows[i])
            if mask.sum():
                assert mask.max() == 1
                y, x = np.unravel_index(mask.argmax(), mask.shape)
                selected.append((i, int(y), int(x)))
        with np.load(parent_file(source, p + ".npz")) as data:
            q = {k: data[k] for k in data.files}
        assert all(sha(v.tobytes()) == cfg["index"][p]["hashes"][k] for k, v in q.items())
        for m, observer in enumerate(MODELS):
            z = q["raw"][:, m]
            alert = (z > z[:16].max(0)).astype(int)
            for a, b, name in CHANGES:
                for picker in MODELS:
                    for arm in ("ref", "first", "first_z"):
                        actions = np.broadcast_to(q[picker + "." + name + "." + arm], z[:, 0].shape)
                        for i, y, x in selected:
                            assert actions[i, y, x] in (0, 1)
                            cells[observer, picker, name, arm].append(
                                (p, y, int(alert[i, a, y, x]), int(actions[i, y, x]), int(alert[i, b, y, x]))
                            )
    rows = []
    for (observer, picker, name, arm), objects in cells.items():
        assert len(objects) == 166
        for tag, state in (("all", None), ("miss", 0), ("hit", 1)):
            chosen = [r for r in objects if state is None or r[2] == state]
            for level in (0, 1, 2, 3):
                result = conditional(chosen, level)
                rows.append(
                    dict(
                        observer=observer,
                        picker=picker,
                        contrast=name,
                        arm=arm,
                        eligible=tag,
                        level=level,
                        **result
                    )
                )
    table("conditional.csv", rows)
    save("summary.json", dict(n=len(rows), covered=166, levels=["total", "product", "board", "state"]))


if __name__ == "__main__":
    main()
