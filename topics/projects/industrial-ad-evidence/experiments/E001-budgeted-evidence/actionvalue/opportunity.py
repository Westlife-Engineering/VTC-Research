"""Exact opportunity cost and conditional upper bounds. No learner or policy fitting."""
import numpy as np
import pandas as pd
from common import OUT, parent_file, expired, save
from scorecard import parents
from dose.rise_score import quota
from contrast.score import P

STYLES = ("geometry", "circle")
SIZES = (512, 2048, 8192)


def share(score, n):
    assert 0 <= n <= len(score) and np.isfinite(score).all()
    if n == 0:
        return np.zeros(len(score))
    cut = np.partition(score, -n)[-n]
    return (score > cut).astype(float) + (score == cut) * ((n - (score > cut).sum()) / (score == cut).sum())


def active(frame, mode):
    w = frame[frame.eligible]
    assert w.alarm.all()
    gap = w.gap.to_numpy()
    sep = w.sep.to_numpy()
    margin = w.margin.to_numpy() - (0 if mode == "cache" else 1.5)
    assert np.min(margin) > 0
    cells = (sep > 100).astype(int) + 2 * (gap <= 1) + 4 * (margin <= 1)
    return dict(weak=-margin, strong=margin, smallgap=-gap, largegap=gap, far=sep, near=-sep,
                display_far=w.distance.to_numpy()), cells


def product(frame, mode, p, style, area):
    rows = frame[frame["product"] == p]
    meta = dict(mode=mode, style=style, area=area, product=p)
    tiny = rows.tiny.to_numpy()
    pos = rows.label.to_numpy()
    ok = rows.eligible.to_numpy()
    n = ok.sum()
    x = rows[f"before_{style}_{area}"].to_numpy()
    y = rows[f"after_{style}_{area}"].to_numpy()
    before = (x >= .5).astype(int)
    after = (y >= .5).astype(int)
    assert np.all(x[~ok] == y[~ok])
    net = (after - before) * tiny
    d = net[ok]
    diff = (y - x) * tiny
    head = dict(**meta, tiny=tiny.sum(), alarm=rows.alarm.sum(), must=rows.mandatory.sum(), n=n,
                eligible_pos=(ok & pos).sum(), eligible_tiny=(ok & tiny).sum(), before=(before * tiny).sum(),
                after=(after * tiny).sum(), better=(net > 0).sum(), worse=(net < 0).sum(),
                gain=net.sum(), current=x[tiny].sum(), final=y[tiny].sum(),
                delta=diff.sum(), hit0=((x > 0) & tiny).sum(), hit1=((y > 0) & tiny).sum(),
                all0=before.sum(), all1=after.sum(), potential=np.maximum(0, diff).sum(),
                both_fail=((before == 0) & (after == 0) & ok & tiny).sum(),
                both_pass=((before == 1) & (after == 1) & ok & tiny).sum())
    base, cells = active(rows, mode)
    z = np.bincount(cells, weights=d)[cells] / np.bincount(cells)[cells]
    outputs = []
    far = base["far"] > 100
    for policy, k in (("quarter", (n + 2) // 4), ("half", (n + 1) // 2), ("far_k", int(far.sum()))):
        for rule, priority in dict(
            **base, random=np.zeros(n), failure=-before[ok], successful=after[ok],
            target_failure=(tiny & (before == 0))[ok].astype(int),
            target_possible=(tiny & (after > 0))[ok].astype(int), low_cover=-x[ok],
            high_cover=x[ok], oracle_net=d, oracle_cont=diff[ok], state=z
        ).items():
            chosen = share(priority, k)
            assert abs(chosen.sum() - k) < 1.e-10
            if policy == "far_k" and rule == "far":
                np.testing.assert_array_equal(chosen, far)
            calc = dict(**meta, budget=policy, k=k, rule=rule, gain=chosen @ d,
                        better=chosen @ (d > 0), worse=chosen @ (d < 0), delta=chosen @ diff[ok],
                        all_delta=chosen @ (after - before)[ok], fp_spend=chosen @ (~pos[ok]),
                        tiny_spend=chosen @ tiny[ok], hit=chosen @ (((y > 0).astype(int) - (x > 0)) * tiny)[ok])
            outputs.append(calc)
    return head, outputs, d, cells


def main():
    job = parents()[0]
    frame = pd.read_csv(parent_file(job, "events.csv"), float_precision="round_trip")
    summary, outcomes = [], []
    nulls = []
    for mode, v in frame.groupby("mode", sort=False):
        assert len(v) == 506 and v.id.nunique() == 506
        for style in STYLES:
            for area in SIZES:
                expired()
                groups = [product(v, mode, p, style, area) for p in P]
                d = np.concatenate([g[2] for g in groups])
                strata = np.repeat(np.arange(6), [len(g[2]) for g in groups])
                for h, records, _, _ in groups:
                    summary.append(h)
                    outcomes.extend(records)
                for j, r in enumerate(groups[0][1]):
                    if r["budget"] == "far_k" and r["rule"] != "far":
                        continue
                    if r["rule"] not in ("weak", "strong", "smallgap", "largegap", "far", "near", "display_far"):
                        continue
                    refs = [g[1][j] for g in groups]
                    observed = sum(q["gain"] for q in refs)
                    # Only an integer score can be compared to this tail law.
                    mock = np.concatenate([np.arange(len(g[2])) < q["k"] for g, q in zip(groups, refs)])
                    expected = sum(q["k"] * g[2].mean() for g, q in zip(groups, refs))
                    matched = []
                    for p, q in zip(P, refs):
                        rule, _ = active(v[v["product"] == p], mode)
                        matched.extend(share(rule[r["rule"]], q["k"]))
                    w = np.array(matched)
                    assert np.allclose(d @ w, observed)
                    if np.any((w > 0) & (w < 1)):
                        tail = None
                    else:
                        expect, tail = quota(d, w > 0, strata)
                        assert np.isclose(expected, expect)
                    nulls.append(dict(mode=mode, style=style, area=area, rule=r["rule"], budget=r["budget"],
                                      k=mock.sum(), gain=observed, mean=expected, ge=tail))
        print(mode, flush=True)
    heads = pd.DataFrame(summary)
    keys = ["mode", "style", "area"]
    h = heads.drop(columns="product").groupby(keys).sum()
    dry = heads.groupby(keys).gain.agg(["max", "min"])
    h["min5"] = h.gain - dry["max"]
    h["max5"] = h.gain - dry["min"]
    h.to_csv(OUT / "opportunity.csv")
    heads.to_csv(OUT / "by.csv", index=False)
    z = pd.DataFrame(outcomes)
    keys += ["budget", "rule"]
    totals = z.drop(columns="product").groupby(keys).sum()
    totals["min5"] = totals.gain - z.groupby(keys).gain.max()
    totals["max5"] = totals.gain - z.groupby(keys).gain.min()
    totals.to_csv(OUT / "rules.csv")
    z.to_csv(OUT / "rules_by.csv", index=False)
    pd.DataFrame(nulls).to_csv(OUT / "exact.csv", index=False)
    save("summary.json", dict(source=job, rules=len(totals), groups=len(h), exact=len(nulls)))


if __name__ == "__main__":
    main()
