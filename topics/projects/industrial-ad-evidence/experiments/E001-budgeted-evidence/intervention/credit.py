"""DINO35c. Conditional diagnostic comparisons among already alerted workers."""
import numpy as np
import pandas as pd
from common import OUT, parent_file, save
from scorecard import read, parents
from intervention.audit import score, segments
from contrast.score import P


def donors(frame):
    a, b = [frame[frame.donor == name].set_index(["id", "scope"], drop=False).sort_index()
            for name in ("first", "second")]
    assert a.index.equals(b.index) and np.all(a.b == b.c) and np.all(a.c == b.b)
    assert np.all(a.bc_score == b.cb_score) and np.all(a.sig == b.sig)
    out = []
    for seg, keep in segments(a):
        for name in a.scope.unique():
            z = keep & (a.scope == name)
            if not z.any():
                continue
            x, y = a[z], b[z]
            on = x.base_open & y.base_open
            clean = on & x.source_clean & y.source_clean
            row = dict(segment=seg, scope=name, n=len(x), open=on.sum(), clean=clean.sum(),
                       b_donors=x.b.nunique(), c_donors=y.b.nunique(), half=(x.hit * 2 >= x["size"]).sum()
                       if seg != "fp" else 0)
            for k in ("clear", "strict", "add", "sham", "plus", "clear_x", "clear_y"):
                e = on if k in ("add", "sham", "plus") else x.alarm
                row[k + "_both"] = (e & x[k] & y[k]).sum()
                row[k + "_first"] = (e & x[k] & ~y[k]).sum()
                row[k + "_second"] = (e & ~x[k] & y[k]).sum()
            for k in ("ab", "ba", "bc"):
                row[k + "_jump"] = (x[k + "_after"] - x[k + "_before"]).mean()
            row["clean_clear_both"] = (clean & x.clear & y.clear).sum()
            row["clean_add_both"] = (clean & x["add"] & y["add"]).sum()
            row["clean_resistant_both"] = (clean & ~x.clear & ~y.clear).sum()
            row["clear_diff"] = (x.clear != y.clear).sum()
            out.append(row)
    pd.DataFrame(out).to_csv(OUT / "donors.csv", index=False)


def reversibility(frame, profiles, phase):
    first = frame[frame.donor == "first"].set_index("id")
    second = frame[frame.donor == "second"].set_index("id").loc[first.index]
    assert len(first) == len(second) == 237 and first.index.is_unique
    data = first[["product", "positive", "tiny", "high", "far", "distance", "a_x", "cut", "a_score"]].copy()
    data["x_margin"] = data.a_x - data.cut
    data["actual_margin"] = np.where(data.high, data.a_score, data.a_x) - data.cut
    data["full_margin"] = data.a_score - data.cut
    data["ring"] = profiles.loc[data.index, "ring_b"]
    data["offset"] = np.hypot(profiles.loc[data.index, "by"], profiles.loc[data.index, "bx"])
    data["post"] = first.ab_score - data.cut
    data["post_low"] = first.ab_x - data.cut
    data["post_both"] = np.maximum(data.post, second.ab_score - data.cut)
    data["delta_low"] = data.a_x - first.ab_x
    data["delta"] = first.fall
    data["clear"] = first.clear
    data["robust"] = first.clear & second.clear
    data["strict"] = first.strict
    data["crossing"] = data.post_low <= 0
    data["certain"] = data.post_low <= -1.5
    data["donor_negative"] = first.base_open
    data["transfer"] = first.transfer
    data["added"] = first["add"]
    data["content"] = first.ab_power / (2048 * 3)
    data["excess"] = first.ab_power - first.bc_power
    data["smaller_ab"] = first.ab_power < first.bc_power
    data["stable"] = first.clear == second.clear
    assert (data.clear == (data.post <= 0)).all() and (data.robust == (data.post_both <= 0)).all()
    assert not (data.certain & ~data.clear).any()
    assert np.all(data["actual_margin"] > 0)
    data.to_csv(OUT / (phase + ".csv"))
    return data


def diagnostic(data, phase):
    counts = []
    contrasts = []
    for route, keep in [("all", data.high | ~data.high), ("original_low", ~data.high),
                        ("original_high", data.high), ("far", data.far), ("near", ~data.far)]:
        w = data[keep]
        for group in ["all", *P]:
            z = w if group == "all" else w[w["product"] == group]
            for pos in (False, True):
                u = z[z.positive == pos]
                if not len(u):
                    continue
                outcome = u[["clear", "robust", "strict", "certain", "crossing", "stable", "added",
                             "donor_negative", "smaller_ab"]].sum().to_dict()
                signals = u[["x_margin", "actual_margin", "post_low", "post", "delta_low", "delta",
                             "ring", "content", "excess", "offset", "transfer"]].median().to_dict()
                counts.append(dict(match=phase, route=route, product=group, positive=pos, n=len(u),
                                   **outcome, **signals))
        for criterion in ("any", "same_product", "same_product_route", "same_x", "same_actual"):
            metrics = ["x_margin", "actual_margin", "post_low", "post", "post_both", "ring", "content",
                       "offset", "excess", "delta_low", "delta", "transfer", "distance"]
            records = []
            for key, fp in w[~w.positive].iterrows():
                pool = w[w.positive]
                if criterion != "any":
                    pool = pool[pool["product"] == fp["product"]]
                if criterion not in ("any", "same_product"):
                    pool = pool[pool.high == fp.high]
                if not len(pool):
                    continue
                if criterion in ("same_x", "same_actual"):
                    col = "x_margin" if criterion == "same_x" else "actual_margin"
                    pool = pool.loc[[(pool[col] - fp[col]).abs().idxmin()]]
                r = dict(pairs=len(pool), fp_clear=int(fp.clear), fp_robust=int(fp.robust),
                         tp_clear=pool.clear.mean(), tp_robust=pool.robust.mean(),
                         tp_certain=pool.certain.mean(), fp_certain=int(fp.certain),
                         x_gap=(pool.x_margin - fp.x_margin).abs().mean(),
                         actual_gap=(pool.actual_margin - fp.actual_margin).abs().mean())
                for k in metrics:
                    r[k] = ((pool[k] > fp[k]).astype(float) + 0.5 * (pool[k] == fp[k])).mean()
                records.append(r)
            if not records:
                continue
            u = pd.DataFrame(records)
            contrasts.append(dict(match=phase, route=route, control=criterion, n=len(u), pairs=u.pairs.sum(),
                                   **u.drop(columns="pairs").mean().to_dict()))
    return counts, contrasts


def load(jobs):
    return tuple(pd.concat([pd.read_csv(parent_file(j, name + ".csv"), float_precision="round_trip")
                            for j in jobs], ignore_index=True) for name in ("exchange", "subjects"))


def main():
    jobs = parents()[:6]
    assert {read(j)["product"] for j in jobs} == set(P)
    frame, profiles = load(jobs)
    pairs = [(name, "circle") for name in ("axis", "normal", "small", "large", "outer", "inside",
                                           "context", "mask", "missed")]
    pairs.extend([("large_soft", "large"), ("mask", "inside"), ("inside", "missed")])
    df = score(frame, pairs)
    donors(df)
    prior = read(parents()[6])["jobs"]
    old, prof = load(prior)
    old = old[old.scope == "circle"].copy()
    old["donor"] = "first"
    from intervention.audit import events
    old = events(old)
    counts, controls = [], []
    for scope in ("small", "circle", "large"):
        x = df[df.scope == scope]
        tab = reversibility(x, profiles.set_index("id"), scope)
        c, d = diagnostic(tab, scope)
        counts.extend(c)
        controls.extend(d)
    # Original and enlarged matching regions change the chosen background. Keep their paired outcomes.
    y = df[(df.donor == "first") & (df.scope == "circle")].set_index("id")
    x = old.set_index("id").loc[y.index]
    match = []
    for seg, keep in segments(x):
        if keep.any():
            joint = keep & x.base_open & y.base_open
            match.append(dict(segment=seg, n=keep.sum(), same_donor=(keep & (x.b == y.b)).sum(),
                both_clear=(keep & x.clear & y.clear).sum(), earlier_only=(keep & x.clear & ~y.clear).sum(),
                later_only=(keep & ~x.clear & y.clear).sum(), joint_open=joint.sum(),
                added_both=(joint & x["add"] & y["add"]).sum(), strict_both=(keep & x.strict & y.strict).sum()))
    pd.DataFrame(match).to_csv(OUT / "match.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "strata.csv", index=False)
    pd.DataFrame(controls).to_csv(OUT / "controls.csv", index=False)
    save("summary.json", dict(jobs=jobs, rows=len(df), cases=df.id.nunique(), m=sum(read(j)["calls"] for j in jobs),
        originals=sum(read(j)["checked"] for j in jobs), valid=int((df.scope == "mask").sum() / 2)))


if __name__ == "__main__":
    main()
