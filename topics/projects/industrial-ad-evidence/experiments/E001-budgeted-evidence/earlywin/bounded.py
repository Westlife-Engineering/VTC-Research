"""K26. Attribute a fixed-width change in multi-depth m14 to stage inputs."""

from math import comb
import numpy as np
from common import save, expired
from decision.sequence import reference, ARMS
from earlywin.factors import coefficients
from earlywin.width import load, FILL
from evidence.verify import mask_cells
from scale.score import alerts
from scorecard import parents, read, table
from vision.analyze import reduce

KEYS = ("tri12", "full12_20", "tri", "four_wide")
WIDTHS = ("mean256", "mean384", "mean512", "fixed256", "fixed384", "fixed512")
ROLES = ("tiny", "normal", "scale")
PAIRS = [("full", a) for a in WIDTHS] + [("fixed" + str(n), "mean" + str(n)) for n in (256, 384, 512)]


def anchor(scores, k):
    x = scores[k]
    return x[:16].mean(), x[:16].std()


def vertices(base, target, layers, config, pos, neg):
    n = 3 * len(layers)
    bits = np.arange(1 << n)[:, None]
    values = {}
    for idx, k in enumerate(layers):
        start = 3 * idx
        p = np.where(bits & (1 << start), target[k][pos], base[k][pos])
        z = np.where(bits & (1 << (start + 1)), target[k][neg], base[k][neg])
        old = anchor(base, k)
        new = anchor(target, k)
        mu, sd = (np.where(bits & (1 << (start + 2)), after, before) for before, after in zip(old, new))
        values[k] = (np.concatenate([p, z], 1) - mu) / sd
    out = reference(values, *config)
    positive = out[:, : len(pos)]
    normal = out[:, len(pos) :]
    n_beat = (positive[:, :, None] > normal[:, None, :]).sum(2)
    weights = np.array([comb(j, 14) / comb(len(neg), 14) for j in range(len(neg) + 1)])
    return weights[n_beat]


def main():
    source, u30 = parents()[:2]
    index = read(source)["index"]
    assert index == read(u30)["index"]
    parts = []
    totals = {}
    groups = []
    constants = {}
    for p, job in index.items():
        expired()
        _, rows, h, g, ref, maps = load(job)
        logs = read(u30, p + ".json")
        assert logs["ids"] == [r["id"] for r in rows + h]
        positive = g["pos"][g["tiny"][g["pos"]]]
        neg = g["neg"]
        masks = mask_cells([rows[i] for i in positive], 14) > 0
        for tag in KEYS:
            config = ARMS[tag]
            layers = sorted(set(config[0]) | {k for k, _ in config[1]})
            n = 3 * len(layers)
            if n not in constants:
                constants[n] = coefficients(n)
            matrix = constants[n]
            scores = {w: {k: reduce(maps[w, k], 2) for k in layers} for w in (*WIDTHS, "full")}
            for w, raw in scores.items():
                z = {k: (v - anchor(raw, k)[0]) / anchor(raw, k)[1] for k, v in raw.items()}
                np.testing.assert_array_equal(reference(z, *config), logs["plans"][w][tag]["scores"])
            for left, right in PAIRS:
                point = vertices(scores[left], scores[right], layers, config, positive, neg)
                for i, key in ((0, left), (-1, right)):
                    value = np.asarray(logs["plans"][key][tag]["scores"])
                    np.testing.assert_array_equal(point[i], alerts(value[positive, None] > value[neg], 14))
                effects = (matrix @ point).reshape(len(layers), 3, -1)
                np.testing.assert_allclose(effects.sum((0, 1)), point[-1] - point[0], atol=1.0e-11)
                rec = dict(
                    product=p,
                    plan=tag,
                    left=left,
                    right=right,
                    before=point[0].mean(),
                    after=point[-1].mean(),
                    delta=(point[-1] - point[0]).mean(),
                )
                for i, k in enumerate(layers):
                    rec[f"b{k}"] = effects[i].sum(0).mean()
                    for j, role in enumerate(ROLES):
                        rec[f"b{k}_{role}"] = effects[i, j].mean()
                for j, role in enumerate(ROLES):
                    rec[role] = effects[:, j].sum(0).mean()
                parts.append(rec)
                totals.setdefault((tag, left, right), []).append(rec)
                cover = np.any((maps[right, layers[0]][positive] != FILL) & masks, axis=1)
                for label, sel in (("covered", cover), ("missed", ~cover)):
                    q = dict(
                        product=p,
                        plan=tag,
                        left=left,
                        right=right,
                        group=label,
                        n=sel.sum(),
                        before=point[0, sel].sum(),
                        after=point[-1, sel].sum(),
                        delta=(point[-1, sel] - point[0, sel]).sum(),
                        macro_part=(point[-1, sel] - point[0, sel]).sum() / len(positive),
                    )
                    for j, role in enumerate(ROLES):
                        q[role] = effects[:, j, sel].sum()
                    groups.append(q)
    summary = []
    cover_rows = []
    for key, records in totals.items():
        assert len(records) == 6
        meta = dict(zip(("plan", "left", "right"), key))
        row = dict(meta)
        for col in records[0]:
            if col in meta or col == "product":
                continue
            row[col] = np.mean([r[col] for r in records])
        summary.append(row)
        for label in ("covered", "missed"):
            subset = [r for r in groups if r["group"] == label and all(r[k] == v for k, v in meta.items())]
            assert len(subset) == 6
            q = dict(**meta, group=label, macro_part=np.mean([r["macro_part"] for r in subset]))
            for col in ("n", "before", "after", "delta", *ROLES):
                q[col] = sum(r[col] for r in subset)
            cover_rows.append(q)
    table("summary.csv", summary)
    table("products.csv", parts)
    table("coverage.csv", cover_rows)
    table("groups.csv", groups)
    save(
        "summary.json",
        dict(policies=KEYS, orders=list(constants), pairs=PAIRS, endpoint="K21 maps vs U30 exact all 774"),
    )


if __name__ == "__main__":
    main()
