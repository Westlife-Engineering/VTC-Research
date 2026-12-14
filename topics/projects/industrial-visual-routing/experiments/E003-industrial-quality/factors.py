"""Secondary matched contrasts. The same image groups are resampled across host models."""

from __future__ import annotations
from analysis_core import *
from concurrent.futures import ProcessPoolExecutor
import sys, math
import consistency

PRIMARY = (("C", "B"), ("C", "L"), ("C", "A"), ("Q", "N"), ("UD", "UP"), ("LD", "LP"))
BASE = ("U", "V", "N", "Q", "A", "B", "C", "L", "Z")
DENSE = tuple((k, "D") for k in BASE)
HOSTS = DENSE + PRIMARY[:4] + (("C", "U"), ("C", "V"), ("C", "Q"), ("C", "Z"))
CHOICE = (
    PRIMARY
    + (
        ("LP", "UP"),
        ("LD", "UD"),
        ("C", "U"),
        ("C", "V"),
        ("C", "Q"),
        ("C", "Z"),
        ("C", "Z616"),
        ("Q", "Z616"),
        ("V", "Z616"),
        ("G", "C"),
        ("H", "C"),
    )
    + DENSE
)
GAPS = (
    ("C", "B"),
    ("C", "L"),
    ("Q", "N"),
    ("C", "A"),
    ("C", "V"),
    ("C", "Q"),
    ("C", "D"),
    ("V", "D"),
    ("Q", "D"),
)


def est(samples, arms, w, d, stats):
    ref = {(r["arm"], r["metric"]): r for r in read(verified_file(stats, d + "/marginal.csv"))}
    cohort = (
        column(samples, "gold").astype(bool)
        if d in DEF
        else np.array([s["gold"] is not None for s in samples])
    )
    labels = {k for pair in HOSTS for k in pair} | set(M4 + M2 + M3 + PRESSURE + ["Z616"])
    out = {}
    if d in DEF:
        by = defaultdict(list)
        for i, s in enumerate(samples):
            by[s["category"]].append(i)
        classes = [np.array(g) for _, g in sorted(by.items())]
        ws = [w[:, idx] for idx in classes]
    for l in sorted(set(arms) & labels):
        rows = arms[l]
        ok = column(rows, "ok")
        if d == "TRODO":
            values = dict(
                exact=ratio(w @ ok, w @ cohort),
                cer=ratio(w @ column(rows, "edits"), w @ column(rows, "chars")),
                numeric=ratio(w @ column(rows, "numeric_ok"), w.sum(axis=1)),
            )
        else:
            tab = []
            p = column(rows, "s")
            alarm = column(rows, "alarm").astype(bool)
            for idx, weights_ in zip(classes, ws, strict=True):
                positive = cohort[idx]
                au, ap = rank_scores(positive, p[idx], weights_)
                tp = ratio(weights_ @ (alarm[idx] & positive), weights_ @ positive)
                fp = ratio(weights_ @ (alarm[idx] & ~positive), weights_ @ ~positive)
                tab.append(np.stack([au, ap, tp, fp]))
            values = dict(zip(("auroc", "ap", "recall", "fpr"), np.mean(tab, axis=0), strict=True))
        for metric, z in values.items():
            a, b = ci(z), ref[l, metric]
            assert all(math.isclose(a[k], float(b[k]), abs_tol=1e-8) for k in a), (d, l, metric, a, b)
        if "coverage" in rows[np.flatnonzero(cohort)[0]]:
            values["coverage"] = ratio(w @ column(rows, "coverage"), w @ cohort)
        out[l] = values
    return out


def effect(out, info, a, b):
    for name in sorted(a.keys() & b.keys()):
        delta = a[name] - b[name]
        out.append(dict(**info, metric=name, left=a[name][0], right=b[name][0], **ci(delta)))


def diff(m, x, y):
    return {k: m[x][k] - m[y][k] for k in m[x].keys() & m[y].keys()}


def interactions(d, samples, e7, e3):
    out = []
    info = dict(
        source=d,
        images=len(samples),
        groups=len({s["group_id"] for s in samples}),
        native_targets=sum(bool(s["gold"]) for s in samples),
    )
    for a, b in HOSTS:
        effect(
            out,
            dict(**info, question="scale", a=a, b=b, left_group="7B", right_group="3B"),
            diff(e7, a, b),
            diff(e3, a, b),
        )
    for a, b in GAPS:
        for suffix in ("128", "64"):
            c = a + suffix
            q = b + suffix if b != "D" else b
            if c in e7 and q in e7:
                effect(
                    out,
                    dict(**info, question="budget", a=a, b=b, left_group=suffix, right_group="192"),
                    diff(e7, c, q),
                    diff(e7, a, b),
                )
    # Average the three prespecified scores, never individual predictions or logits.
    seeds = ["R42", "R43", "R44"]
    avg = {k: np.mean([e7[s][k] for s in seeds], axis=0) for k in e7[seeds[0]]}
    effect(
        out,
        dict(
            **info,
            question="representative",
            a="C",
            b="R42 R43 R44",
            left_group="ERC",
            right_group="mean_of_3_metrics",
        ),
        e7["C"],
        avg,
    )
    for row in out:
        if row["question"] == "representative":
            for s in seeds:
                row[s] = e7[s][row["metric"]][0]
    return out


def decompose_alarm(d, scale, samples, arms, w, masks):
    out = []
    for a, b in CHOICE:
        if a not in arms or b not in arms:
            continue
        scores = column(arms[a], "s")
        base = column(arms[b], "s")
        cut = column(arms[a], "threshold")
        prior = column(arms[b], "threshold")
        since = (scores > cut).astype(int)
        at_b = (scores > prior).astype(int)
        before = (base > prior).astype(int)
        # Two exact paths isolate the dependence on order. Average their
        # contributions to avoid giving either recalibration or scores priority.
        at_a = (base > cut).astype(int)
        score = ((at_b - before) + (since - at_a)) / 2
        rule = ((since - at_b) + (at_a - before)) / 2
        assert np.array_equal(score + rule, since - before)
        for name in ("positive", "normal", "micro", "low_contrast", "high_texture", "highlight"):
            mask = masks[name]
            if not mask.any():
                continue
            n = int(mask.sum())
            strata = np.where(mask)[0]
            denom = w @ mask
            expected = np.asarray([s["gold"] for s in samples])[mask]
            counts = transfer(expected == before[mask], expected == since[mask])
            z = dict(
                scale=scale,
                source=d,
                arm=a,
                reference=b,
                slice=name,
                groups=len({samples[i]["group_id"] for i in strata}),
                **counts,
            )
            for title, v in [
                ("alarms_b", before),
                ("a_at_b", at_b),
                ("b_at_a", at_a),
                ("alarms_a", since),
                ("score_add", score),
                ("cut_add", rule),
                ("net", since - before),
            ]:
                z[title] = float(v[mask].sum())
                if title in ("score_add", "cut_add", "net"):
                    it = ci(ratio(w @ (v * mask), denom))
                    z.update({title + "_" + key: val for key, val in it.items()})
            z.update(
                mean_score_change=np.mean((scores - base)[mask]),
                mean_threshold_change=np.mean((cut - prior)[mask]),
            )
            assert math.isclose(z["net"], z["score_add"] + z["cut_add"])
            assert int(z["net"]) == ((1 if expected.all() else -1) * (z["gain"] - z["loss"]))
            out.append(z)
    return out


def movement(d, scale, samples, arms, w, masks):
    out = []
    good = masks["verified" if d == "TRODO" else "positive"]
    comparisons = [
        (a, b)
        for a, b in CHOICE
        if a in arms and b in arms and not b.startswith("Z") and not a.startswith("Z")
    ]
    for a, b in comparisons:
        new = arms[a]
        old = arms[b]
        ok = column(new, "ok")
        prior = column(old, "ok")
        cohorts = [("coverage", "verified" if d == "TRODO" else "positive", good)]
        if d == "TRODO":
            cohorts.extend(
                [("point_coverage", "point", masks["point"]), ("coverage", "leading", masks["leading"])]
            )
        else:
            cohorts.extend(
                [
                    ("coverage", "micro", masks["micro"]),
                    ("coverage", "low_contrast", masks["low_contrast"]),
                    ("hot_share", "normal", masks["normal"]),
                    ("hot_share", "high_texture", masks["high_texture"]),
                    ("hot_share", "highlight", masks["highlight"]),
                ]
            )
        for field, scope, cohort in cohorts:
            val1 = column(new, field)
            val2 = column(old, field)
            delta = val1 - val2
            cuts = [
                ("all", np.ones(len(cohort), bool)),
                ("increase", delta >= 0.05),
                ("stable", abs(delta) < 0.05),
                ("decrease", delta <= -0.05),
            ]
            assert np.all(sum(mask.astype(int) for _, mask in cuts[1:]) == 1)
            for band, flag in cuts:
                m = flag & cohort
                if not m.any():
                    continue
                cells = transfer(prior[m], ok[m])
                row = dict(
                    scale=scale,
                    source=d,
                    arm=a,
                    reference=b,
                    slice=scope,
                    field=field,
                    band=band,
                    groups=len({samples[t]["group_id"] for t in np.flatnonzero(m)}),
                    **cells,
                    new_mean=val1[m].mean(),
                    old_mean=val2[m].mean(),
                    delta=delta[m].mean(),
                    net=int((ok[m] - prior[m]).sum()),
                )
                if band == "all" or (a, b) in PRIMARY:
                    den = w @ m
                    for name, v in (("accuracy", ok - prior), ("allocation", delta)):
                        row.update({name + "_" + k: x for k, x in ci(ratio(w @ (v * m), den)).items()})
                out.append(row)
    return out


def unit(args):
    d, r7, q7, r3, q3 = args
    samples, a = derived(r7, d)
    other, b = derived(r3, d)
    assert samples == other
    w = weights(samples)
    m = slices(samples)
    result = defaultdict(list)
    e7 = est(samples, a, w, d, q7)
    e3 = est(samples, b, w, d, q3)
    result["interactions"] = interactions(d, samples, e7, e3)
    for scale, arms, estimates in [("7B", a, e7), ("3B", b, e3)]:
        consistency.summarize(d, scale, samples, arms, estimates, m, result)
        if d in DEF:
            result["score_threshold"].extend(decompose_alarm(d, scale, samples, arms, w, m))
        result["evidence_moves"].extend(movement(d, scale, samples, arms, w, m))
    print(d, {k: len(v) for k, v in result.items()}, flush=True)
    return result


def main():
    dest = Path(sys.argv[1])
    parents = parentruns()
    assert len(parents) == 4
    result = defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for a in pool.map(unit, [(d, *parents) for d in IND]):
            for name, rows in a.items():
                result[name].extend(rows)
    for k, v in result.items():
        write(dest / (k + ".csv"), v)
    atomic(
        dest / "summary.json", dict(seed=42, reps=2000, tables={k: len(v) for k, v in result.items()})
    )


if __name__ == "__main__":
    main()
