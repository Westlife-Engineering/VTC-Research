"""DINO35c retrospective controls. No policies trained or selected."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from common import OUT, parent_file, save
from scorecard import parents, read
from contrast.score import P
from intervention.credit import load
from intervention.audit import events, segments


def margins(v):
    w = v.copy()
    w["live"] = np.where(w.high, w.a_score, w.a_x) - w.cut
    w["first"] = w.a_x - w.cut
    w["post"] = w.ab_score - w.cut
    w["post_low"] = w.ab_x - w.cut
    w["contrast"] = w.ab_power / (3 * w.area)
    return w


def paired(x, method):
    fp = []
    tp = []
    for _, v in x.groupby(["product", "high"]):
        e, t = v[~v.positive], v[v.positive]
        if not len(e) or not len(t):
            continue
        m = np.abs(e.live.to_numpy()[:, None] - t.live.to_numpy())
        if method == "donor":
            a, b = np.nonzero(e.b.to_numpy()[:, None] == t.b.to_numpy())
        elif method == "nearest":
            a, b = np.arange(len(e)), m.argmin(1)
        else:
            a, b = linear_sum_assignment(m)
        fp.extend(e.index[a])
        tp.extend(t.index[b])
    return x.loc[fp].reset_index(drop=True), x.loc[tp].reset_index(drop=True)


def match_table(df):
    records = []
    for (scope, donor), block in df[df.scope.isin(["small", "circle", "large"])].groupby(["scope", "donor"]):
        x = margins(block.sort_values("id"))
        for kind in ("one_to_one", "nearest", "donor"):
            e, t = paired(x, kind)
            for p, flag in [("all", np.ones(len(e), bool))] + [(p, e["product"] == p) for p in P]:
                if not flag.sum() and p != "all":
                    continue
                a, b = e[flag], t[flag]
                row = dict(scope=scope, donor=donor, match=kind, product=p, pairs=len(a), fp=a.id.nunique(),
                           tp=b.id.nunique(), clear_fp=a.clear.sum(), clear_tp=b.clear.sum(),
                           gap=(a.live - b.live).abs().mean(), same=(a.b == b.b).sum())
                for feature in ("live", "first", "post", "post_low", "fall", "contrast", "transfer"):
                    v = b[feature] - a[feature]
                    row[feature] = (v > 0).sum()
                    row[feature + "_ties"] = (v == 0).sum()
                records.append(row)
    pd.DataFrame(records).to_csv(OUT / "balanced.csv", index=False)


def interact(df):
    records = []
    for donor, z in df.groupby("donor"):
        for whole, left, right in (("large", "circle", "outer"), ("circle", "inside", "context"),
                                   ("mask", "inside", "missed")):
            d = {k: z[z.scope == k].set_index("id").sort_index() for k in (whole, left, right)}
            a, b, c = (d[k] for k in (whole, left, right))
            a = a.loc[b.index]
            assert a.index.equals(c.index)
            assert (a.area == b.area + c.area).all() and (a.ab_power == b.ab_power + c.ab_power).all()
            for group, sub in segments(a):
                if not sub.any():
                    continue
                record = dict(donor=donor, complete=whole, x=left, y=right, segment=group, n=sub.sum())
                for k in ("clear", "add", "strict"):
                    for i in range(8):
                        m = sub & (a[k] == bool(i & 4)) & (b[k] == bool(i & 2)) & (c[k] == bool(i & 1))
                        record[f"{k}_{i:03b}"] = m.sum()
                records.append(record)
    pd.DataFrame(records).to_csv(OUT / "interaction.csv", index=False)


def restoration(jobs, df):
    initial, deleted, _, _, fixed = read(jobs[0])["sources"]
    cols = ["product", "id", "scope", "donor", "clear", "clear_y", "strict", "plus",
            "base_open", "sham", "inside", "size", "fall", "high"]
    ids = []
    for p in P:
        order = np.array(read(fixed, p + ".json")["ids"])
        with np.load(parent_file(initial, p + ".npz")) as q, np.load(parent_file(deleted, p + ".npz")) as z:
            ix = q["tiny"]
            s, call = q["mean.bound.s"], q["mean.bound.call"]
            t = s[:16].max()
            take = (s[ix] > t) & call[ix] & (q["shape50.hit"] > 0) & (q["high.hit"] == 0)
            assert np.all(z["mean.shape50.r32.own.score"][ix[take]] > t)
            ids.extend(order[ix[take]])
    assert len(ids) == len(set(ids)) == 6
    records = []
    for name, w in [("b", events(load(read(jobs[1])["jobs"])[0])), ("c", df)]:
        v = w[w.id.isin(ids) & w.scope.isin(["small", "circle", "large", "axis", "mask"])]
        assert v.id.nunique() == 6 and v.high.all()
        records.append(v[cols].assign(phase=name))
    r = pd.concat(records)
    r.to_csv(OUT / "gained.csv", index=False)
    cols = ["clear", "clear_y", "strict", "plus", "base_open", "sham"]
    r.assign(touched=r.inside > 0, n=1).groupby(["phase", "donor", "scope"])[
        ["n", "touched", *cols]].sum().to_csv(OUT / "gained_summary.csv")


def main():
    src, audit, mate = parents()[:3]
    cfg = read(src)
    assert cfg["valid"] == 221
    frame, _ = load(cfg["jobs"])
    df = events(frame)
    match_table(df)
    interact(df)
    restoration([audit, mate], df)
    save("summary.json", dict(source=src, verified=True, rows=len(df), q5_gains=6))


if __name__ == "__main__":
    main()
