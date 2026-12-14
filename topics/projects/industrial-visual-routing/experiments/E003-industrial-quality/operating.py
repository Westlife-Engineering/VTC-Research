"""Distinguish natural responses, two-token scores and operational alarms.

All normal and test samples stay in their original denominators. The alternative
0.5 and 0.1 bounds here are descriptive counts for the mass of the two tokens
in the full vocabulary. They never alter an alarm or a sample set.
"""

from analysis_core import *
from concurrent.futures import ProcessPoolExecutor
import sys, math


def answer(rows, meta):
    p = column(rows, "s")
    mass = np.exp(column(rows, "yes")) + np.exp(column(rows, "no"))
    assert np.min(mass) > 0 and np.max(mass) <= 1 + 1e-5
    vals = column(rows, "valid").astype(bool)
    y = column(rows, "natural_yes").astype(bool)

    def invalid(k):
        return sum(v["invalid"] == k for v in rows)

    r = dict(
        **meta,
        n=len(rows),
        invalid=int((~vals).sum()),
        empty=sum(not x["raw"].strip() for x in rows),
        cap=sum(x["stop"] == "limit" for x in rows),
        format=invalid("format"),
        yes=int(y.sum()),
        score_positive=int((p > 0).sum()),
        score_tie=int((p == 0).sum()),
        valid_sign_disagreement=int((vals & (y != (p > 0))).sum()),
        mass_min=mass.min(),
        mass_p01=np.quantile(mass, 0.01),
        mass_mean=mass.mean(),
        below_half=int((mass < 0.5).sum()),
        below_tenth=int((mass < 0.1).sum()),
        low_mass_invalid=int(((mass < 0.5) & ~vals).sum()),
    )
    if rows[0]["split"] == "test":
        av = column(rows, "alarm").astype(bool)
        labels = column(rows, "gold").astype(bool)
        atd = column(rows, "at_dense").astype(bool)
        assert np.array_equal(av, p > column(rows, "threshold"))
        assert np.array_equal(vals & (y == labels), column(rows, "natural").astype(bool))
        r.update(
            invalid_alarms=int((av & ~vals).sum()),
            invalid_positives=int((~vals & labels).sum()),
            cal_alarms=int(av.sum()),
            dense_threshold_alarms=int(atd.sum()),
            sign_to_alarm=int(((p <= 0) & av).sum()),
            sign_to_clear=int(((p > 0) & ~av).sum()),
            dense_clear_to_alarm=int((av & ~atd).sum()),
            dense_alarm_to_clear=int((~av & atd).sum()),
            natural_tp=int((y & labels).sum()),
            natural_fp=int((y & ~labels).sum()),
            calibrated_tp=int((av & labels).sum()),
            calibrated_fp=int((av & ~labels).sum()),
            valid_negative=int((~labels & vals).sum()),
            valid_positive=int((labels & vals).sum()),
            s_at_cut=int((p == column(rows, "threshold")).sum()),
            s_at_cut_positive=int(((p == column(rows, "threshold")) & labels).sum()),
        )
    return r


def tie_sensitivity(samples, arms, cat):
    """Expected contribution from a tied score. No draws or changed classifications."""
    w = weights(samples)
    raw = {(x["category"], x["arm"]): x for x in cat}
    assert len(raw) == len(cat)
    by_class = []
    per_arm = {}
    d = samples[0]["source"]
    cats = np.array([r["category"] for r in samples])
    positive = column(samples, "gold").astype(bool)
    for a in sorted(arms):
        q = arms[a]
        s = column(q, "s")
        cut = column(q, "threshold")
        assert np.array_equal(s > cut, column(q, "alarm").astype(bool))
        strict, equal = s > cut, s == cut
        series = defaultdict(list)
        meta = dict(source=d, scale=q[0]["scale"])
        for k in sorted(set(cats)):
            r = raw[k, a]
            nc, fp, ne = [int(r[f]) for f in ("n_cal", "cal_fp", "cal_ties")]
            assert fp * 20 <= nc < (fp + ne) * 20 and ne > 0
            alpha = (nc - 20 * fp) / (20 * ne)
            active = cats == k
            assert len(np.unique(cut[active])) == 1
            result = dict(
                **meta,
                arm=a,
                category=k,
                cal_n=nc,
                cal_strict=fp,
                cal_equal=ne,
                cal_inclusive=fp + ne,
                equal_weight=alpha,
            )
            for m, flag in [("recall", True), ("fpr", False)]:
                idx = active & (positive == flag)
                part = w[:, idx]
                n = part.sum(axis=1)
                gt, eq = part @ strict[idx], part @ equal[idx]
                assert int(gt[0]) == int(r["tp" if flag else "fp"])
                assert int(n[0]) == int(r["pos" if flag else "neg"])
                expected = gt + alpha * eq
                series[m + "_strict"].append(ratio(gt, n))
                series[m + "_contribution"].append(ratio(alpha * eq, n))
                series[m + "_expectation"].append(ratio(expected, n))
                for suffix, v in [
                    ("denominator", n),
                    ("strict", gt),
                    ("equal", eq),
                    ("expected_count", expected),
                ]:
                    result[m + "_" + suffix] = float(v[0])
            by_class.append(result)
        per_arm[a] = {name: np.mean(series[name], axis=0) for name in series}
        for m in ("recall", "fpr"):
            assert np.allclose(
                per_arm[a][m + "_strict"] + per_arm[a][m + "_contribution"],
                per_arm[a][m + "_expectation"],
                equal_nan=True,
            )
    rows = []
    for a in sorted(arms):
        for m, v in per_arm[a].items():
            rows.append(dict(**meta, arm=a, reference="", metric=m, **ci(v)))
    for a, b in contrasts(sorted(arms)):
        if is_primary(a, b) or b == "D":
            for m, v in per_arm[a].items():
                rows.append(dict(**meta, arm=a, reference=b, metric=m, **ci(v - per_arm[b][m])))
    return by_class, rows


def run_one(params):
    d, cal, test, stats = params
    events = []
    for run, stage in [(cal, "cal"), (test, "test")]:
        samples, arms = derived(run, d)
        for a, q in sorted(arms.items()):
            assert all(x["split"] == stage for x in q)
            meta = dict(source=d, scale=q[0]["scale"], arm=a, split=stage)
            events.append(answer(q, dict(**meta, category="all")))
            groups = defaultdict(list)
            for r in q:
                groups[r["category"]].append(r)
            for k, rr in sorted(groups.items()):
                events.append(answer(rr, dict(**meta, category=k)))
    index = {(row["split"], row["category"], row["arm"]): row for row in events}
    assert len(events) == len(index)
    margins = {(x["arm"], x["metric"]): x for x in read(verified_file(stats, d + "/marginal.csv"))}
    cat = read(verified_file(stats, d + "/categories.csv"))
    changes = []
    for r in read(verified_file(stats, d + "/quality.csv")):
        a = r["arm"]
        rows = [x for x in cat if x["arm"] == a]
        natural = index["test", "all", a]
        assert int(r["fp"]) == natural["calibrated_fp"] and int(r["tp"]) == natural["calibrated_tp"]
        assert int(r["valid"]) + natural["invalid"] == int(r["n"])
        assert index["cal", "all", a]["n"] == int(r["n_cal"])
        extra = {}
        for key in ("recall", "fpr"):
            for title, label in (
                ("main", key),
                ("joint", "recalibrated_" + key),
                ("dense", "dense_" + key),
            ):
                m = margins[a, label]
                for f in ("low", "high", "value", "valid_reps"):
                    extra[f"{key}_{title}_{f}"] = m[f]
        scaled = dict(
            scale=r["scale"],
            source=d,
            arm=a,
            classes=len(rows),
            pos=r["pos"],
            neg=r["neg"],
            tp=r["tp"],
            fp=r["fp"],
        )
        changes.append(
            dict(
                **scaled,
                cal=r["n_cal"],
                cal_fp=r["cal_fp"],
                tied_classes=sum(int(x["cal_ties"]) > 1 for x in rows),
                **extra,
                round5_changed=r["round5_flips"],
                raw_to_cut_ties=natural["s_at_cut"],
                round5_tp=r["round5_tp"],
                round5_fp=r["round5_fp"],
                worst_fpr=max(float(x["fpr"]) for x in rows),
                classes_above_5pct=sum(int(x["fp"]) * 20 > int(x["neg"]) for x in rows),
                zero_recall=sum(int(x["tp"]) == 0 for x in rows),
            )
        )
    details = defaultdict(Counter)
    for e in events:
        if e["category"] == "all":
            details[e["split"]].update(
                {
                    x: e[x]
                    for x in ["n", "invalid", "below_half", "below_tenth", "valid_sign_disagreement"]
                }
            )
    print(d, dict(details), flush=True)
    by_class, tie_rows = tie_sensitivity(samples, arms, cat)
    for entry in tie_rows:
        if entry["reference"] or not entry["metric"].endswith("_strict"):
            continue
        main = margins[entry["arm"], entry["metric"].removesuffix("_strict")]
        for f in ["value", "low", "high", "valid_reps"]:
            assert math.isclose(entry[f], float(main[f]), abs_tol=1e-10)
    return events, changes, details, by_class, tie_rows


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    runs = parentruns()
    assert len(runs) == 6
    tables = defaultdict(list)
    totals = defaultdict(Counter)
    jobs = [(d, *runs[start : start + 3]) for d in DEF for start in (0, 3)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for events, changes, results, by_class, tie_rows in pool.map(run_one, jobs):
            tables["calibration_ties"].extend(by_class)
            tables["tie_sensitivity"].extend(tie_rows)
            tables["token_mass"].extend(events)
            tables["alarm_sensitivity"].extend(changes)
            for k, v in results.items():
                totals[k].update(v)
    for k, table in tables.items():
        write(dest / (k + ".csv"), table)
    assert totals["cal"]["n"] == 443976 and totals["test"]["n"] == 280866 - 1936 * 47
    atomic(
        dest / "summary.json",
        dict(tables={k: len(v) for k, v in tables.items()}, totals=totals, seed=42, reps=2000),
    )
