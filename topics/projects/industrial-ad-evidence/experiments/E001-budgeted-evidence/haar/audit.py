"""HAAR2. Find new high-resolution locations beyond two low-resolution cells."""

import numpy as np
from common import OUT, expired, parent_file, save, sha
from evidence.verify import groups, mask_cells
from haar.pixels import N, P
from peakspace.peaks import select
from phasegrid.score import split
from scorecard import parents, read, table
from smalltower.pairs import summarize
from smalltower.score import load, TAPS

K = (32, 196)


def overlap(n):
    i = np.arange(N)[:, None]
    j = np.arange(n)[None]
    fraction = (np.minimum((i + 1) * n, (j + 1) * N) - np.maximum(i * n, j * N)).clip(0) / n
    np.testing.assert_allclose(fraction.sum(1), 1.0)
    return fraction


def inputs(p, first, curves, rank):
    rows, h, g, ref = groups(p)
    ids = [r["id"] for r in rows + h]
    cfg = read(first, p + ".json")
    assert cfg["ids"] == ids and cfg["refs"] == [r["id"] for r in ref]
    with np.load(parent_file(first, p + ".npz")) as f:
        maps = {k: f[k] for k in f.files}
    peaks = []
    for side, arm in ((280, "g2"), (784, "far32")):
        run = read(curves)["index"][p][str(side)]
        layout = read(run, "design.json")
        assert ids == layout["ids"] and cfg["refs"] == layout["refs"]
        assert layout["support"][2] == "global"
        raw = split(load(run, "half", side)[:, TAPS.index(12), 2], side)
        v = select(raw, side // 14, arm)
        peaks.append(v)
        if side == 280:
            R = overlap(20)
            maps["shallow"] = (R @ raw.reshape(-1, 20, 20) @ R.T).reshape(len(ids), -1)
    low, high = peaks
    with np.load(parent_file(rank, "dino." + p + ".npz")) as f:
        np.testing.assert_array_equal(np.stack([v.positions for v in peaks], 1), f["locations"])
    mask = np.zeros((len(ids), 100), dtype=int)
    np.put_along_axis(mask, low.cells, 1, axis=1)
    assert (mask.sum(1) == 2).all()
    m = overlap(10) > 0
    eligible = ~(m @ mask.astype(bool).reshape(-1, 10, 10) @ m.T).reshape(len(ids), -1)
    assert eligible.sum(1).min() >= N * N - 98
    idx = np.indices((N, N), dtype=float).reshape(2, -1)
    center = -np.square(idx - (N - 1) * 0.5).sum(axis=0)
    maps["center"] = np.broadcast_to(center, eligible.shape)
    quadrants = 2 * (idx[0] >= N / 2) + (idx[1] >= N / 2)
    heat = maps["shallow"]
    order = np.argsort(
        np.argsort(np.where(eligible, -heat, np.inf), axis=1, kind="stable"), axis=1, kind="stable"
    )
    bands = ((order * 10) // eligible.sum(1, keepdims=True)) + 10 * quadrants
    bands = np.where(eligible, bands, 40)
    return rows, h, g, maps, eligible, bands, low, high


def probabilities(segments, picks, marks):
    """Exact chance of at least one hit under permutation in each segment, independent per piece."""
    n = len(picks)
    width = int(segments.max() + 1)
    code = segments + width * np.arange(n)[:, None]

    def count(v):
        return np.bincount(v.ravel(), minlength=n * width).reshape(n, width)

    size = count(code)
    k = count(np.take_along_axis(code, picks, axis=1))
    hits = count(code[marks])
    miss = np.ones_like(size, float)
    for i in range(int(hits.max())):
        left = hits > i
        miss[left] *= np.maximum(size[left] - k[left] - i, 0) / (size[left] - i)
    return 1 - miss.prod(1)


def take(x, ix):
    return np.take_along_axis(x, ix, axis=1)


def score(p, first, curves, rank):
    rows, h, g, maps, eligible, bands, low, high = inputs(p, first, curves, rank)
    ix = g["pos"][g["tiny"][g["pos"]]]

    def labels(n):
        return mask_cells([rows[i] for i in ix], n) > 0

    missed = ~take(labels(20), low.positions[ix]).any(1)
    outside = ~take(labels(10), low.cells[ix]).any(1)
    assert (outside <= missed).all()
    mask = labels(56)
    peaks = np.zeros_like(eligible)
    np.put_along_axis(peaks, high.positions, True, axis=1)
    ok = eligible[ix]
    targets = {"truth": mask & ok, "peak": peaks[ix] & ok, "joint": mask & peaks[ix] & ok}
    assert all(x.shape == ok.shape for x in targets.values())
    support = dict(
        product=p,
        n=len(ix),
        miss=int(missed.sum()),
        outside=int(outside.sum()),
        high_hit=(peaks[ix] & mask).any(1).sum(),
        candidates=int(ok.sum()),
        joint_any=(peaks[ix] & mask & ok).any(1).sum(),
    )
    groupset = {"all": np.ones(len(ix), bool), "miss": missed, "out": outside}
    for j, marks in targets.items():
        for z, use in groupset.items():
            support[j + "_" + z] = marks[use].any(1).sum()
    tables = []
    vis = []
    bank = {"indices": ix, "allowed": ok, "outside": outside, "missed": missed, **targets}
    rng = np.random.default_rng(int(sha(("HAAR2/" + p).encode())[:12], 16))
    tie = rng.permutation(N * N)
    for name, data in maps.items():
        expired()
        masked = np.where(eligible, data, -np.inf)
        idx = tie[np.argsort(-masked[:, tie], axis=1, kind="stable")[:, : max(K)]]
        assert take(eligible, idx).all()
        bank[name + ".chosen"] = idx
        image = take(data, idx[:, :2]).astype(float).mean(1)
        bank[name + ".image"] = image
        info, alert, _, _ = summarize(image, g, rows)
        delta = image[g["ix"]] - image[len(rows) :]
        near = g["close"]
        vis.append(
            dict(
                product=p,
                arm=name,
                n_pair=len(h),
                n_near=near.sum(),
                near_win=(delta[near] > 0).sum(),
                near_tie=(delta[near] == 0).sum(),
                **info,
            )
        )
        # For each tiny target i, rank all other tiny donors j under i's current geometry.
        ranks = np.argsort(-data[ix][:, tie], axis=1, kind="stable")
        all_locations = tie[ranks]
        borrowed = []
        for i in range(len(ix)):
            order = all_locations[np.arange(len(ix)) != i]
            c = ok[i][order]
            # At most 98 forbidden positions. Keep first 196 allowed per donor.
            u = order[:, : max(K) + 98]
            c = c[:, : u.shape[1]]
            pair = np.nonzero(c & (np.cumsum(c, axis=1) <= max(K)))
            borrowed.append(u[pair].reshape(len(order), max(K)))
        borrowed = np.stack(borrowed)
        assert ok[np.arange(len(ix))[:, None, None], borrowed].all()
        bank[name + ".other"] = borrowed.astype(np.uint16)
        for k in K:
            chosen = idx[ix, :k]
            for key, marks in targets.items():
                hit = take(marks, chosen).any(1)
                donor = marks[np.arange(len(ix))[:, None, None], borrowed[:, :, :k]].any(2).mean(1)
                band = probabilities(bands[ix], chosen, marks)
                chance = probabilities((~ok).astype(int), chosen, marks)
                bank[f"{name}.{key}.{k}"] = np.stack([hit, donor, band, chance], 1)
                record = dict(product=p, arm=name, budget=k, target=key)
                for z, use in groupset.items():
                    for f, v in zip(("hits", "donor", "band", "random"), (hit, donor, band, chance)):
                        record[z + "_" + f] = v[use].sum()
                tables.append(record)
    np.savez_compressed(OUT / (p + ".npz"), **bank)
    return support, tables, vis


def main():
    first, curves, rank = parents()[:3]
    assert read(first)["count"] == 774 and read(rank)["dino"] == curves
    num = []
    loc = []
    vis = []
    for p in P:
        a, b, c = score(p, first, curves, rank)
        num.append(a)
        loc.extend(b)
        vis.extend(c)
        print(p, flush=True)
    table("opportunity.csv", num)
    table("product.csv", loc)
    table("pairs.csv", vis)
    groups = [(k["arm"], k["budget"], k["target"]) for k in loc if k["product"] == P[0]]
    sums = []
    for name, budget, target in groups:
        v = [r for r in loc if (r["arm"], r["budget"], r["target"]) == (name, budget, target)]
        assert len(v) == 6
        row = dict(arm=name, budget=budget, target=target)
        for k in v[0]:
            if k not in row and k != "product":
                row[k] = sum(r[k] for r in v)
        sums.append(row)
    table("total.csv", sums)
    visibility = []
    for name in dict.fromkeys(v["arm"] for v in vis):
        a = [r for r in vis if r["arm"] == name]
        row = dict(arm=name)
        for k in a[0]:
            if k not in ("product", "arm", "cut"):
                row[k] = (np.mean if k in ("m14", "roc05", "roc05_all", "auc_all") else np.sum)(
                    [r[k] for r in a]
                )
        visibility.append(row)
    table("visibility.csv", visibility)
    save(
        "summary.json",
        dict(
            first=first,
            curves=curves,
            rank=rank,
            budget=K,
            products=P,
            donor="All other tiny workpieces of same product; current admissible mask. Heat-decile and quadrant permutation under same count in each.",
            opportunity={k: int(sum(d[k] for d in num)) for k in num[0] if k != "product"},
        ),
    )


if __name__ == "__main__":
    main()
