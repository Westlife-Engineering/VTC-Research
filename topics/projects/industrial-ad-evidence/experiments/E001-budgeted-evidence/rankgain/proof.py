"""Exhaustive independent-action, fixed-count and fixed-stratum controls."""

from itertools import product, combinations
import numpy as np
from common import save
from scorecard import table
from thresholdless.random_rank import shuffled
from rankgain.exact import marginal, stratified


def case(s, y, p, m, bands, call):
    n = len(y)
    neg = np.flatnonzero(~y)
    pos = np.flatnonzero(y)
    controls = np.asarray(list(combinations(neg, m)))
    state = np.asarray(list(product((0, 1), repeat=n)))
    chosen = s[np.arange(n), state]
    wins = (chosen[:, pos, None] > chosen[:, controls].max(-1)[:, None, :]).mean(2)
    reward = wins.mean(1)
    mass = np.where(state, p, 1 - p)
    expect = mass.prod(1) @ reward
    switch = np.array([np.delete(mass, i, 1).prod(1) @ (reward * (2 * state[:, i] - 1)) for i in range(n)])
    val, d, by = marginal(s, y, p, m)
    np.testing.assert_allclose(val, expect, atol=1e-13, rtol=0)
    np.testing.assert_allclose(d, switch, atol=1e-13, rtol=0)
    errors = [abs(val - expect), np.max(abs(d - switch))]
    for grouping in (bands, np.zeros(n, dtype=int)):
        legal = np.ones(len(state), bool)
        for b in np.unique(grouping):
            g = grouping == b
            legal &= state[:, g].sum(1) == call[g].sum()
        exact = np.stack([(wins[legal] * (state[legal][:, pos] == a)).mean(0) for a in (0, 1)], 1)
        observed = stratified(s, neg, pos, call, grouping, m)
        np.testing.assert_allclose(observed, exact, atol=1e-13, rtol=0)
        if len(np.unique(grouping)) == 1:
            np.testing.assert_allclose(
                observed, shuffled(s, n, neg, pos, int(call.sum()), m), atol=1e-13, rtol=0
            )
        errors.append(np.max(abs(observed - exact)))
    return max(errors)


def main():
    rng = np.random.default_rng(713)
    out = []
    for n in range(4, 11):
        for t in range(12):
            y = np.arange(n) < rng.integers(1, n - 1)
            rng.shuffle(y)
            m = int(rng.integers(1, (~y).sum() + 1))
            s = rng.integers(0, 6, (n, 2))
            p = rng.random(n)
            p[:2] = (0.0, 1.0)
            bands = rng.integers(0, 3, n)
            call = rng.random(n) < t / 11
            err = case(s, y, p, m, bands, call)
            out.append(dict(n=n, m=m, t=t, error=err))
    table("cases.csv", out)
    save(
        "summary.json",
        dict(
            cases=len(out),
            states=sum(2 ** r["n"] for r in out),
            maxerr=max(r["error"] for r in out),
            seed=713,
        ),
    )


if __name__ == "__main__":
    main()
