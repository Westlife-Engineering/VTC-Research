"""D18. Fixed high-score gate: movement of object scores vs movement of the fit cut."""

import json
import numpy as np

from common import OUT, EXPAND, PRODUCTS, parent_file, save, sha
from bias.pair_score import summary
from evidence.verify import groups
from scorecard import roc_weights, table


def plans(x, ids, n):
    distance = abs(x - x[:16].max())
    high = x > 1
    closest = np.zeros(len(ids), bool)
    for a, b in ((0, 16), (16, n), (n, len(ids))):
        order = sorted(range(a, b), key=lambda i: (distance[i], sha(("D18/" + ids[i]).encode())))
        closest[order[: high[a:b].sum()]] = True
    return {
        "never": high & False,
        "always": high | True,
        "near": distance <= 1,
        "matched": closest,
        **{f"z{i}": x > i for i in range(4)},
    }


def decomposition(x, y, z, indices):
    # x=first, y=triggered policy, z=always; hold the triggered cut fixed for missed opportunities.
    take = np.asarray(indices)
    a, b = x[:16].max(), y[:16].max()
    ua, ub = x[take] > a, x[take] > b
    va, vb = y[take] > a, y[take] > b
    allb = z[take] > b
    shift = ((va.sum() - ua.sum()) + (vb.sum() - ub.sum())) / 2
    cut = ((ub.sum() - ua.sum()) + (vb.sum() - va.sum())) / 2
    assert shift + cut == vb.sum() - ua.sum()
    pairs = dict(
        original=ua,
        cut_only=ub,
        score_only=va,
        actual=vb,
        up=vb & ~ua,
        down=ua & ~vb,
        up_old_cut=va & ~ua,
        down_old_cut=ua & ~va,
        extra_all=allb & ~vb,
        loss_all=vb & ~allb,
    )
    return dict(
        n=len(take), signal=float(shift), threshold=float(cut), **{k: int(v.sum()) for k, v in pairs.items()}
    )


def diagnostics(p, source):
    rows, h, g, _ = groups(p)
    n = len(rows)
    raw = json.loads(parent_file(source, p + ".json").read_text())
    ids = [r["id"] for r in rows + h]
    assert raw["ids"] == ids
    scores = raw["scores"]
    first = np.array(scores["stop"])
    pos, normal = g["pos"], g["neg"]
    tiny = pos[g["tiny"][pos]]
    stats, parts = [], []
    schedules = plans(first, ids, n)
    classes = dict(tiny=tiny, normal=normal, positive=pos)
    for teacher in ("b20.2", "mix.2", "b20.6"):
        fused = np.array(scores[teacher + ".always"])
        for policy, take in schedules.items():
            v = np.where(take, fused, first)
            m = summary(v[:n], v[n:], **g)
            row = dict(
                product=p,
                teacher=teacher,
                policy=policy,
                auc=m["auc_all"],
                micro=m["micro"],
                fp=m["fp"],
                wins=m["win"],
                near=m["near_win"],
                calls=int(take[16:n].sum()),
                fit_calls=int(take[:16].sum()),
                tiny_calls=int(take[tiny].sum()),
                normal_calls=int(take[normal].sum()),
                hidden_calls=int(take[n:].sum()),
                tp=m["tp"],
                cut=m["cut"],
                roc05=float(roc_weights(v, normal)[tiny].mean()),
            )
            stats.append(row)
            if policy != "z1":
                continue
            assert np.array_equal(v, scores[teacher + ".high"])
            bins = {
                "all": np.ones(len(v), bool),
                "neg": first <= 0,
                "zero_one": (first > 0) & (first <= 1),
                "one_two": (first > 1) & (first <= 2),
                "two_three": (first > 2) & (first <= 3),
                "three": first > 3,
            }
            for group, index in classes.items():
                for label, sel in bins.items():
                    parts.append(
                        dict(
                            product=p,
                            teacher=teacher,
                            group=group,
                            bin=label,
                            **decomposition(first, v, fused, index[sel[index]]),
                        )
                    )
    return stats, parts


def pool(rows, labels, ignored=(), averaged=()):
    keys = sorted(set(tuple(row[key] for key in labels) for row in rows))
    out = []
    for key in keys:
        group = [r for r in rows if tuple(r[k] for k in labels) == key]
        assert len(group) == 6
        item = dict(zip(labels, key))
        for field in group[0]:
            if field not in labels + ignored:
                value = sum(r[field] for r in group)
                item[field] = value / 6 if field in averaged else value
        out.append(item)
    return out


def main():
    (prior,) = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    stats, parts = [], []
    for p in PRODUCTS + EXPAND:
        a, b = diagnostics(p, prior)
        stats.extend(a)
        parts.extend(b)
    table("products.csv", stats)
    table("decomposition.csv", parts)
    total = pool(stats, ("teacher", "policy"), ("product", "cut"), ("auc", "roc05"))
    delta = pool(parts, ("teacher", "group", "bin"), ("product",))
    for v in total:
        print(
            v["teacher"],
            v["policy"],
            *[
                round(v[k], 4)
                for k in (
                    "calls",
                    "normal_calls",
                    "tiny_calls",
                    "micro",
                    "fp",
                    "wins",
                    "near",
                    "auc",
                    "roc05",
                )
            ],
        )
    for x in delta:
        if x["bin"] == "all":
            print(x)
    table("policies.csv", total)
    table("deltas.csv", delta)
    save("summary.json", dict(policies=total, decomposition=delta))


if __name__ == "__main__":
    main()
