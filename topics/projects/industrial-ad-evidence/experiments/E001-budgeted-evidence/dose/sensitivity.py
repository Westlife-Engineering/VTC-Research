"""Where the paired success disappears: location, score order or normal threshold."""

from itertools import combinations
import numpy as np
from common import save, parent_file, OUT
from dose.score import SHAPES, DOSES, state
from scorecard import parents, read, table


def tail(x, fn):
    return fn.accumulate(x[..., ::-1], axis=-1)[..., ::-1]


def assess(z, cut, m):
    point = z["hit"][:, :, :, m]
    y = z["score"][:, :, :, m]
    b = z["base"][:, None, None]
    ctrl = z["score"][:, :, :, 2]
    lower = np.maximum(b, ctrl)
    success = point & (lower <= cut) & (cut < y)
    absent = ~point
    wrong = point & (lower >= y)
    above = point & (lower < y) & (lower > cut)
    below = point & (lower < y) & (y <= cut)
    assert (np.stack([success, absent, wrong, above, below]).sum(0) == 1).all()
    # One hypothetical cutoff per case used for the entire tail, not a permissible policy.
    feasible = tail(point, np.logical_and) & (tail(lower, np.maximum) < tail(y, np.minimum))
    strict = tail(success, np.logical_and)
    assert np.all(strict <= feasible)
    note = dict(
        passing=success.sum(),
        tail=strict.sum(),
        oracle_tail=feasible.sum(),
        at_max=success[:, :, -1].sum(),
        no_hit=absent[:, :, -1].sum(),
        score_order=wrong[:, :, -1].sum(),
        extra_above=above[:, :, -1].sum(),
        too_low=below[:, :, -1].sum(),
        hit_order=((y > lower) & point).sum(),
        marked=(b > cut).sum(),
        ctrl_pass=(ctrl > cut).sum(),
    )
    return note, strict, success


def main():
    job = parents()[0]
    jobs = read(job)["jobs"]
    sample = np.array(list(combinations(range(16), 14)))
    assert sample.shape == (120, 14)
    summary = []
    pair = []
    draws = {}
    for src in jobs:
        cfg = read(src)
        name = cfg["kind"]
        with np.load(parent_file(job, name + ".npz")) as stored:

            def obs(size, phase):
                prefix = f"{size}.{phase}."
                return {k[len(prefix) :]: stored[k] for k in stored.files if k.startswith(prefix)}

            sides = cfg["sides"]
            for phase in range(2):
                for m in range(2):
                    base = dict(kind=name, phase=phase, shape=SHAPES[m])
                    captures = []
                    for side in sides:
                        z = obs(side, phase)
                        fit = obs(side, 0)
                        native, st, hit = assess(z, z["cut"], m)
                        frozen, _, _ = assess(z, fit["cut"], m)
                        values = np.array(
                            [
                                [d["passing"], d["tail"], d["at_max"]]
                                for ids in sample
                                for d in [assess(z, z["fit"][ids].max(), m)[0]]
                            ]
                        )
                        summary.append(
                            dict(
                                **base,
                                side=side,
                                **native,
                                cut=z["cut"],
                                original=fit["cut"],
                                fixed_passing=frozen["passing"],
                                fixed_tail=frozen["tail"],
                                fixed_max=frozen["at_max"],
                                subset_passing=values[:, 0].mean(),
                                subset_tail=values[:, 1].mean(),
                                subset_max=values[:, 2].mean(),
                            )
                        )
                        captures.append((native, st, hit, values, frozen))
                    lo, hi = captures
                    diff = hi[3] - lo[3]
                    draws[f"{name}.{phase}.{m}"] = diff
                    # To preserve dependence, resample the eight backgrounds, never 16 locations or 96 doses.
                    rng = np.random.default_rng(6241)
                    n = len(lo[1])
                    boot = rng.integers(0, n, size=(8192, n))
                    for f, k in enumerate(("passing", "tail", "at_max")):
                        source = [v[2] if f == 0 else v[1] if f == 1 else v[1][:, :, -1:] for v in (lo, hi)]
                        dx = (source[1].astype(int) - source[0]).sum((1, 2))
                        assert dx.sum() == hi[0][k] - lo[0][k]
                        draws_base = dx[boot].sum(1)
                        pair.append(
                            dict(
                                **base,
                                metric=k,
                                low=lo[0][k],
                                high=hi[0][k],
                                delta=dx.sum(),
                                fixed=hi[-1][k] - lo[-1][k],
                                boot_lower=np.quantile(draws_base, 0.025),
                                boot_upper=np.quantile(draws_base, 0.975),
                                subset_mean=diff[:, f].mean(),
                                subset_min=diff[:, f].min(),
                                subset_max=diff[:, f].max(),
                                up=(diff[:, f] > 0).sum(),
                                down=(diff[:, f] < 0).sum(),
                                total=len(sample),
                            )
                        )
    table("sensitivity.csv", summary)
    table("paired.csv", pair)
    np.savez_compressed(OUT / "subsets.npz", sample=sample, **draws)
    save("summary.json", dict(job=job, n=120, levels=DOSES, resamples=8192, seed=6241))


if __name__ == "__main__":
    main()
