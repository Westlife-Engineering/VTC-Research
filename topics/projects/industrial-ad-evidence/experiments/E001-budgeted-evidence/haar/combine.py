"""HAAR3. Equal-rank fusion in a shallow top-4k candidate set, with donor control."""

from itertools import combinations
import numpy as np
from common import OUT, expired, parent_file, save, sha
from haar.audit import inputs, K, P, N, take, probabilities
from scorecard import parents, read, table


def test():
    rng = np.random.default_rng(71)
    worst = 0.0
    for n in range(4, 11):
        for k in range(1, n):
            choices = np.array(list(combinations(range(n), k)))
            s = rng.integers(0, 4, n)
            marks = rng.random(n) < 0.3
            picks = choices[0]
            same = np.array(
                [
                    np.array_equal(np.bincount(s[js], minlength=4), np.bincount(s[picks], minlength=4))
                    for js in choices
                ]
            )
            truth = marks[choices[same]].any(1).mean()
            val = probabilities(s[None], picks[None], marks[None])[0]
            worst = max(worst, abs(float(val - truth)))
    assert worst < 1e-13
    return worst


def picks(values, k):
    # The last axis has descending head scores. Use earlier heat rank for ties.
    order = np.argsort(-values, axis=-1, kind="stable")
    rank = np.argsort(order, axis=-1)
    z = rank + np.arange(values.shape[-1])
    return np.argsort(z, axis=-1, kind="stable")[..., :k]


def process(p, audit):
    cfg = read(audit)
    rows, h, g, maps, ok, bands, low, high = inputs(p, cfg["first"], cfg["curves"], cfg["rank"])
    ix = g["pos"][g["tiny"][g["pos"]]]
    n = len(ix)
    tie = np.random.default_rng(int(sha(("HAAR2/" + p).encode())[:12], 16)).permutation(N * N)
    heat = np.where(ok, maps["shallow"], -np.inf)
    full = tie[np.argsort(-heat[:, tie], axis=1, kind="stable")[:, : 4 * max(K)]]
    assert take(ok, full).all()
    with np.load(parent_file(audit, p + ".npz")) as prev:
        np.testing.assert_array_equal(prev["indices"], ix)
        np.testing.assert_array_equal(prev["shallow.chosen"], full[:, : max(K)])
        masks = {key: prev[key] for key in ("joint", "truth", "peak")}
        outside = prev["outside"]
    signals = {k: maps[k] for k in ("high", "up_high", "span", "up_span")}
    signals["residual"] = maps["high"] - maps["up_high"]
    result = []
    records = {}
    for k in K:
        field = full[:, : 4 * k]
        for name in ["shallow", *signals]:
            advance = np.broadcast_to(np.arange(k), (n, n, k))
            idx = field[:, :k]
            if name in signals:
                data = signals[name]
                idx = take(field, picks(take(data, field), k))
                # Candidate sets are fixed for each target workpiece.
                # Pixel priorities vary across the full set of same-product tiny donors.
                advance = picks(data[ix][:, field[ix]].swapaxes(0, 1), k)
            records[name + str(k) + ".chosen"] = idx
            for key, mask in masks.items():
                eligible = take(mask, field[ix])
                paired = np.take_along_axis(eligible[:, None, :], advance, axis=-1).any(2)
                hit = paired.diagonal()
                np.testing.assert_array_equal(hit, take(mask, idx[ix]).any(1))
                donor = (paired.sum(1) - hit) / (n - 1)
                base = eligible[:, :k].any(1)
                gain = hit & ~base
                loss = ~hit & base
                records[f"{name}.{key}.{k}"] = np.stack([hit, donor, base], 1)
                result.append(
                    dict(
                        product=p,
                        budget=k,
                        arm=name,
                        target=key,
                        opportunity=eligible.any(1).sum(),
                        base=base.sum(),
                        hit=hit.sum(),
                        gain=gain.sum(),
                        loss=loss.sum(),
                        donor=donor.sum(),
                        outside=hit[outside].sum(),
                        outside_gain=gain[outside].sum(),
                        outside_loss=loss[outside].sum(),
                        outside_donor=donor[outside].sum(),
                    )
                )
    np.savez_compressed(OUT / (p + ".npz"), **records)
    return result


def main():
    audit = parents()[0]
    worst = test()
    records = []
    for p in P:
        expired()
        records.extend(process(p, audit))
        print(p, flush=True)
    table("product.csv", records)
    total = []
    for r in records:
        if r["product"] != P[0]:
            continue
        v = {k: r[k] for k in ("arm", "budget", "target")}
        same = [x for x in records if all(x[k] == v[k] for k in v)]
        assert [x["product"] for x in same] == list(P)
        for key in r:
            if key not in v and key != "product":
                v[key] = sum(x[key] for x in same)
        v["wins"] = sum(x["hit"] > x["base"] for x in same)
        v["losses"] = sum(x["hit"] < x["base"] for x in same)
        total.append(v)
    table("total.csv", total)
    save(
        "summary.json",
        dict(
            audit=audit,
            permutation_error=worst,
            method="Shallow 4k candidates, rank sum, tie to shallow. Recompute same rank fusion with each other tiny donor under current image eligibility and heat rank.",
        ),
    )


if __name__ == "__main__":
    main()
