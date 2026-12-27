"""Y13. Estimate action-score coupling on same-location healthy negatives and missed lesions."""

import numpy as np

from common import save, parent_file, sha
from scorecard import parents, read, table
from evidence.verify import groups
from susceptibility.real_score import windows
from susceptibility.design import ALL, SEED
from susceptibility.outcomes import MODELS, CHANGES


def audit(w, targets, masks, ix, neg, rng):
    truth = masks
    pick = w[ix]

    out = {}

    def weighted(x):
        return (x * truth).sum((1, 2))

    out["reach"] = weighted(pick)
    before, after = targets["alarm_pair"]
    out["success"] = weighted(before[ix])
    out["already"] = weighted(pick * before[ix])
    out["opportunity"] = weighted(1 - before[ix])
    out["opportunity_taken"] = weighted(pick * (1 - before[ix]))
    for k, v in (("rescue", (1 - before) * after), ("loss", before * (1 - after))):
        out[k] = weighted(v[ix])
        out[k + "_taken"] = weighted(pick * v[ix])
    for k, d in targets.items():
        if k == "alarm_pair":
            continue
        out[k + "_raw"] = weighted((pick - 0.5) * d[ix])
        # Preserve all positions and the ranking rule but apply them to each unrelated healthy item.
        null = (w[neg] - 0.5) * d[neg]
        out[k + "_healthy"] = weighted(null.mean(0))
        # Substitute unrelated healthy actions only; preserve true lesion responses.
        out[k + "_donor"] = weighted((w[neg].mean(0) - 0.5) * d[ix])
        out[k + "_corrected"] = out[k + "_raw"] - out[k + "_healthy"]
        out[k + "_coupled"] = weighted(null.mean(0) - (w[neg].mean(0) - 0.5) * d[neg].mean(0))
    # Resample both sets by item; apply every negative to every observed matched site.
    n = len(ix)
    pos = rng.integers(n, size=(5000, n))
    index = rng.integers(len(neg), size=(5000, len(neg)))
    reps = {}
    for k in ("raw", "alarm"):
        null = (w[neg] - 0.5) * targets[k][neg]
        # Avoid gathering a full [replicate,positive,negative,cell] tensor.
        freq = np.array([np.bincount(row, minlength=len(neg)) for row in index])
        expectation = freq @ null.reshape(len(neg), 16) / len(neg)
        positive = out[k + "_raw"][pos].sum(1)
        mass = masks.reshape(n, 16)[pos].sum(1)
        reps[k] = positive - (mass * expectation).sum(1)
    return out, reps


def main():
    source = parents()[0]
    frozen = read(source)
    cache = []
    for p in ALL:
        rows, h, g, ref = groups(p)
        assert frozen["index"][p]["ids"] == [r["id"] for r in rows]
        ix = g["pos"][g["tiny"][g["pos"]]]
        masks = np.stack([windows(rows[i])[1] for i in ix])
        with np.load(parent_file(source, p + ".npz")) as data:
            values = {k: data[k] for k in data.files}
        assert all(sha(v.tobytes()) == frozen["index"][p]["hashes"][k] for k, v in values.items())
        cache.append((p, ix, g["neg"], masks, values))
    stats, details = [], []
    for m, observer in enumerate(MODELS):
        for a, b, name in CHANGES:
            for picker in MODELS:
                for key in ("first", "first_z", "ref"):
                    pool = []
                    draws = []
                    rng = np.random.default_rng(SEED)
                    protocol = dict(observer=observer, picker=picker, contrast=name, arm=key)
                    for p, ix, neg, masks, values in cache:
                        x = values["raw"][:, m]
                        fit = x[:16]
                        before, after = [(x[:, t] > fit[:, t].max(0)).astype(float) for t in (a, b)]
                        raw = x[:, b] - x[:, a]
                        raw -= raw[:16].mean(0)
                        target = dict(raw=raw, alarm=after - before, alarm_pair=(before, after))
                        w = np.broadcast_to(values[picker + "." + name + "." + key], x[:, 0].shape)
                        row, boot = audit(w, target, masks, ix, neg, rng)
                        pool.append(row)
                        draws.append(boot)
                        for j, rid in enumerate(ix):
                            details.append(
                                dict(
                                    **protocol,
                                    product=p,
                                    id=frozen["index"][p]["ids"][rid],
                                    **{k: float(v[j]) for k, v in row.items()}
                                )
                            )
                    n = sum(len(item["reach"]) for item in pool)
                    out = {k: sum(item[k].sum() for item in pool) for k in pool[0]}
                    for k in ("raw", "alarm"):
                        totals = sum(v[k] for v in draws)
                        out[k + "_lo"], out[k + "_hi"] = np.quantile(totals, [0.025, 0.975])
                    assert (
                        abs(
                            out["alarm_raw"]
                            - (
                                out["rescue_taken"]
                                - 0.5 * out["rescue"]
                                - out["loss_taken"]
                                + 0.5 * out["loss"]
                            )
                        )
                        < 1e-8
                    )
                    assert n == 213 and out["opportunity"] + out["success"] == 166
                    stats.append(dict(**protocol, n=n, **out))
    table("saturation.csv", stats)
    table("pairs.csv", details)
    save(
        "summary.json",
        dict(
            contrasts=len(stats),
            seed=SEED,
            bootstrap=5000,
            raw_units="sum over 213 micro",
            correction="matched healthy contribution subtracted, resampling positives and negatives",
        ),
    )


if __name__ == "__main__":
    main()
