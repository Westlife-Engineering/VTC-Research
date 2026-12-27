"""R20. Attribute alert differences to image scores and fit thresholds, holding calls fixed."""

import json
import numpy as np

from common import PRODUCTS, EXPAND, OUT, parent_file, save
from evidence.verify import groups
from scorecard import table


def transitions(before, after):
    """Number of unchanged negatives, gains, losses, unchanged positives."""
    return np.bincount(2 * before.astype(int) + after.astype(int), minlength=4)


def attribute(x, y, t, u):
    base = x > t
    score = y > t
    cut = x > u
    policy = y > u
    direct = score.astype(int) - base
    via = cut.astype(int) - base
    total = policy.astype(int) - base
    v = (direct + total - via) / 2
    w = (via + total - direct) / 2
    assert np.array_equal(v + w, total)
    return base, score, cut, policy, v, w


def main():
    src = json.loads((OUT / "config.json").read_text())["parent_run_ids"][0]
    actual = json.loads(parent_file(src, "summary.json").read_text())["total"]
    cells, thresholds, items = [], [], []
    methods = ("absolute", "mean_true", "oracle")
    for p in PRODUCTS + EXPAND:
        rows, h, g, refs = groups(p)
        data = json.loads(parent_file(src, p + "-predictions.json").read_text())
        assert data["ids"] == [r["id"] for r in rows + h]
        gate = np.array(data["gate"])
        v = {k: np.asarray(q) for k, q in data["scores"].items() if k in methods + ("stop", "wide")}
        for target in methods:
            for name in ("wide", "stop"):
                x, y = v[name], v[target]
                assert np.array_equal(x[~gate], y[~gate])
                t, u = x[:16].max(), y[:16].max()
                a, b, c, d, score, cut = attribute(x, y, t, u)
                thresholds.append(
                    dict(
                        product=p,
                        base=name,
                        method=target,
                        t=t,
                        u=u,
                        arg_t=rows[x[:16].argmax()]["id"],
                        arg_u=rows[y[:16].argmax()]["id"],
                    )
                )
                for i in range(16, len(rows)):
                    r = rows[i]
                    items.append(
                        dict(
                            id=r["id"],
                            product=p,
                            base=name,
                            method=target,
                            active=bool(gate[i]),
                            label=int(r["label"]),
                            tiny=bool(r["tiny"]),
                            x=x[i],
                            y=y[i],
                            t=t,
                            u=u,
                            a=int(a[i]),
                            b=int(b[i]),
                            c=int(c[i]),
                            d=int(d[i]),
                            score=score[i],
                            cut=cut[i],
                        )
                    )
                for label, ix in (("fp", g["neg"]), ("tiny", g["pos"][g["tiny"][g["pos"]]])):
                    for step, where in (("all", ix), ("active", ix[gate[ix]]), ("skip", ix[~gate[ix]])):
                        stay, gain, loss, both = transitions(a[where], d[where])
                        cells.append(
                            dict(
                                product=p,
                                base=name,
                                method=target,
                                group=label,
                                step=step,
                                n=len(where),
                                initial=int(a[where].sum()),
                                score_only=int(b[where].sum()),
                                threshold_only=int(c[where].sum()),
                                final=int(d[where].sum()),
                                score=float(score[where].sum()),
                                cut=float(cut[where].sum()),
                                gains=int(gain),
                                losses=int(loss),
                            )
                        )
    table("changes.csv", items)
    table("thresholds.csv", thresholds)
    table("effects.csv", cells)
    sums = {}
    for r in cells:
        k = ".".join(r[t] for t in ("base", "method", "group", "step"))
        row = sums.setdefault(k, {})
        for t in ("n", "initial", "score_only", "threshold_only", "final", "score", "cut", "gains", "losses"):
            row[t] = row.get(t, 0) + r[t]
        assert row["initial"] + row["score"] + row["cut"] == row["final"]
    for k, row in sums.items():
        a, b, c, d = k.split(".")
        if d == "all":
            key = "micro" if c == "tiny" else "fp"
            assert actual[a][key] == row["initial"] and actual[b][key] == row["final"]
            print(k, row)
        if d == "skip":
            assert row["score"] == 0
    save("summary.json", sums)


if __name__ == "__main__":
    main()
