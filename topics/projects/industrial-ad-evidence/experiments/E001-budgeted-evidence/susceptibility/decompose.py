"""Y07. Partition apparent recovery by variant, pooling, and locus."""

import numpy as np
from common import save
from scorecard import table, parents
from susceptibility.allocate import bootstrap
from susceptibility.learning import load, margin
from susceptibility.design import GROUPS
from susceptibility.outcomes import MODELS, CHANGES, NAMES, PATH_KEYS


def diagnostics(x, head, a, b, bs):
    i = NAMES.index(head)
    lo, hi = [x[:, :, t, :3, i] for t in (a, b)]
    j, k = margin(lo), margin(hi)
    da = lo[:, :, 1] - lo[:, :, 0]
    db = hi[:, :, 1] - hi[:, :, 0]
    na = np.maximum(lo[:, :, 2] - lo[:, :, 0], 0)
    nb = np.maximum(hi[:, :, 2] - hi[:, :, 0], 0)
    assert np.allclose(k - j, (db - da) - (nb - na))
    gained = (j <= 0) & (k > 0)
    lost = (k <= 0) & (j > 0)
    avg = (k - j).mean(1)
    lower, upper = np.quantile(avg[bs].mean(1), [0.025, 0.975])
    return dict(
        n=len(j),
        samples=j.size,
        first=float(j.mean()),
        second=float(k.mean()),
        diff=float(avg.mean()),
        lower=lower,
        upper=upper,
        defect=float((db - da).mean()),
        control=float((nb - na).mean()),
        first_win=int((j > 0).sum()),
        second_win=int((k > 0).sum()),
        rescued=int(gained.sum()),
        lost=int(lost.sum()),
        thin=float((k / x[:, :, b, 4, i] - j / x[:, :, a, 4, i]).mean()),
        clean_only_first=int((da > 0).sum()),
        clean_only_second=int((db > 0).sum()),
        worsened=int((k < j).sum()),
        improved=int((k > j).sum()),
        positive_works=int((avg > 0).sum()),
    )


def main():
    d = load(parents()[0])
    rows, individual = [], []
    for part in ("same", "transfer"):
        for group in GROUPS:
            mask = (d.split == part) & (d.group == group)
            if not mask.any():
                continue
            for p in ["pooled", *sorted(set(d.product[mask]))]:
                ix = np.flatnonzero(mask if p == "pooled" else mask & (d.product == p))
                bs = bootstrap(d.product[ix])
                for m, model in enumerate(MODELS):
                    x = d.arr[ix, :, m]
                    for a, b, name in CHANGES:
                        for head in NAMES:
                            row = dict(
                                product=p, split=part, group=group, model=model, contrast=name, head=head
                            )
                            row.update(diagnostics(x, head, a, b, bs))
                            rows.append(row)
    for f, meta in enumerate(d.rows):
        i, j = divmod(f, 8)
        for m, model in enumerate(MODELS):
            for t, path in enumerate(PATH_KEYS):
                row = dict(
                    id=meta["id"],
                    site=j,
                    product=meta["product"],
                    split=meta["split"],
                    group=meta["group"],
                    model=model,
                    path=path,
                    l2=meta["l2"],
                    pixels=meta["pixels"],
                )
                for k, head in enumerate(NAMES):
                    row[head] = float(margin(d.arr[i, j, m, t, :3, k]))
                individual.append(row)
    table("comparisons.csv", rows)
    table("margins.csv", individual)
    total = {}
    for g in GROUPS:
        subset = [r for r in d.rows if r["group"] == g]
        total[g] = dict(
            n=len(subset),
            l2=np.quantile([r["l2"] for r in subset], [0, 0.05, 0.5, 0.95, 1]).tolist(),
            changed=np.quantile([r["pixels"] for r in subset], [0, 0.5, 1]).tolist(),
        )
    save("summary.json", dict(objects=len(set(d.ids)), edits=len(d.rows), doses=total, comparisons=len(rows)))


if __name__ == "__main__":
    main()
