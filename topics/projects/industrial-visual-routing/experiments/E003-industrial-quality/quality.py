"""Compute separate reading and defect tables. Never pool defect scores across libraries."""

from analysis_core import *
from concurrent.futures import ProcessPoolExecutor
import sys, os, time


def bootstrap_cutoffs(cal, w):
    # Strict threshold. Multiplicity weights reflect resampling groups.
    x = np.asarray(cal, float)
    order = np.argsort(x, kind="stable")
    sorted_x = x[order]
    ans = []
    for start in range(0, w.shape[0], 128):
        batch = w[start : start + 128, order]
        cumulative = np.cumsum(batch, axis=1)
        k = (95 * cumulative[:, -1] + 99) // 100
        assert np.all(k > 0)
        idx = (cumulative >= k[:, None]).argmax(1)
        ans.extend(sorted_x[idx])
    return np.array(ans)


def bootstrap_alarm(p, y, w, thresh):
    cnt = np.zeros((len(w), 2))
    for i in range(0, len(w), 256):
        z = (p[None, :] > thresh[i : i + 256, None]) * w[i : i + 256]
        cnt[i : i + 256, 0] = z[:, y].sum(1)
        cnt[i : i + 256, 1] = z[:, ~y].sum(1)
    return ratio(cnt[:, 0], w @ y), ratio(cnt[:, 1], w @ ~y)


def matched_values(samples, arms, cal_rows, cal_arms, w, meta, dest):
    buckets = defaultdict(list)
    per_class = []
    per_arm = defaultdict(lambda: defaultdict(list))
    y = column(samples, "gold").astype(bool)
    cats = np.array([s["category"] for s in samples])
    cal_cats = np.array([s["category"] for s in cal_rows])
    labels = sorted(arms)
    assert set(arms) == set(cal_arms)
    original = column(arms["D"], "s")
    rng = np.random.default_rng(42)
    alt_weights = {}
    for i, c in enumerate(sorted(set(cats))):
        idx = np.flatnonzero(cats == c)
        nested = w[:, idx]
        target = y[idx]
        g = np.flatnonzero(cal_cats == c)
        # Independent calibrator resampling for the sensitivity analysis.
        weights_cal = weights(
            [cal_rows[k] for k in g], reps=len(w) - 1, seed=np.random.SeedSequence([42, 1, i])
        )
        assert target.sum() and (~target).sum() and len(g)
        pos = nested @ target
        neg = nested @ ~target
        dense_t = cutoff([cal_arms["D"][z]["s"] for z in g])
        for label in labels:
            cohort = [arms[label][k] for k in idx]
            cal = column([cal_arms[label][z] for z in g], "s")
            s = column(cohort, "s")
            t = cutoff(cal)
            estimates = bootstrap_cutoffs(cal, weights_cal)
            assert np.all(column(cohort, "threshold") == t) and estimates[0] == t
            pred = s > t
            assert np.array_equal(pred, column(cohort, "alarm"))
            fixed = s > dense_t
            assert np.array_equal(fixed, column(cohort, "at_dense"))
            p = target == pred
            assert np.array_equal(p, column(cohort, "ok"))
            tp = nested @ (target & pred)
            fp = nested @ (~target & pred)
            ftp = nested @ (target & fixed)
            ffp = nested @ (~target & fixed)
            auc, ap = rank_scores(target, s, nested)
            rec, fpr = bootstrap_alarm(s, target, nested, estimates)
            vals = dict(
                auroc=auc,
                ap=ap,
                recall=ratio(tp, pos),
                fpr=ratio(fp, neg),
                dense_recall=ratio(ftp, pos),
                dense_fpr=ratio(ffp, neg),
                recalibrated_recall=rec,
                recalibrated_fpr=fpr,
            )
            assert rec[0] == vals["recall"][0] and fpr[0] == vals["fpr"][0]
            for k, a in vals.items():
                per_arm[label][k].append(a)
            # Scores derived from log-softmax subtraction can differ by a few ULPs.
            # Report sensitivity to ties, preserving the exact values for primary inference.
            tiecut = cutoff(np.round(cal, 5))
            tied_pred = np.round(s, 5) > tiecut
            per_class.append(
                dict(
                    **meta,
                    category=c,
                    arm=label,
                    n_cal=len(g),
                    threshold=t,
                    dense_threshold=dense_t,
                    threshold_low=np.quantile(estimates[1:], 0.025),
                    threshold_high=np.quantile(estimates[1:], 0.975),
                    cal_fp=int((cal > t).sum()),
                    cal_ties=int((cal == t).sum()),
                    n=len(cohort),
                    pos=int(pos[0]),
                    neg=int(neg[0]),
                    tp=int(tp[0]),
                    fp=int(fp[0]),
                    fn=int(pos[0] - tp[0]),
                    tn=int(neg[0] - fp[0]),
                    dense_tp=int(ftp[0]),
                    dense_fp=int(ffp[0]),
                    natural_ok=int(column(cohort, "natural").sum()),
                    valid=int(column(cohort, "valid").sum()),
                    round5_tp=int((target & tied_pred).sum()),
                    round5_fp=int((~target & tied_pred).sum()),
                    round5_flips=int((tied_pred != pred).sum()),
                    mean_shift=float(np.mean(s - original[idx])),
                    **{k: v[0] for k, v in vals.items() if not k.startswith("recalibrated")},
                )
            )
        print(meta, c, len(g), len(idx), time.time(), flush=True)
    for label in labels:
        subset = [r for r in per_class if r["arm"] == label]
        answers = arms[label]
        total = {
            "n",
            "pos",
            "neg",
            "tp",
            "fp",
            "fn",
            "tn",
            "dense_tp",
            "dense_fp",
            "natural_ok",
            "valid",
            "n_cal",
            "cal_fp",
            "cal_ties",
            "round5_tp",
            "round5_fp",
            "round5_flips",
        }
        counters = {k: sum(r[k] for r in subset) for k in sorted(total)}
        sum_dict = per_arm[label]
        for k, v in list(sum_dict.items()):
            # Drop an undefined replicate as a whole; do not change the class denominator.
            sum_dict[k] = np.mean(np.stack(v), axis=0)
        scores = column(answers, "s")
        alarm = column(answers, "alarm").astype(bool)
        sum_dict.update(
            micro_recall=ratio(w @ (y & alarm), w @ y), micro_fpr=ratio(w @ (~y & alarm), w @ ~y)
        )
        buckets["quality"].append(
            dict(
                **meta,
                arm=label,
                categories=len(subset),
                k=answers[0]["k"],
                n_input=answers[0]["n"],
                **counters,
                **{k: v[0] for k, v in sum_dict.items() if not k.startswith("recalibrated")},
                natural=counters["natural_ok"] / len(answers),
                cal_fpr=counters["cal_fp"] / counters["n_cal"],
                mean_shift=np.mean(scores - original),
                abs_shift=np.mean(abs(scores - original)),
                mean_nt=column(answers, "nt").mean(),
                mean_kv=column(answers, "kv_bytes").mean(),
                **hot(answers),
            )
        )
    buckets["categories"] = per_class
    return per_arm, buckets


def trodo_values(samples, arms, w, meta, masks):
    verified = masks["verified"]
    total = w.sum(1)
    den = w @ verified
    shuff = Counter(s["group_id"] for s in samples if s["gold"])
    factors = np.array([1.0 / shuff[s["group_id"]] if s["gold"] else 0 for s in samples])
    groups = w @ factors
    ests = {}
    out = defaultdict(list)
    for label in sorted(arms):
        a = arms[label]
        nums = column(a, "numeric_ok")
        ok = column(a, "ok")
        assert not ok[~verified].sum()
        pts = column(a, "point_missing")
        shift = column(a, "point_shift")
        extra = column(a, "point_spurious")
        edits = column(a, "edits")
        chars = column(a, "chars")
        correct_digits = column(a, "digits_ok")
        ests[label] = dict(
            exact=ratio(w @ ok, den),
            cer=ratio(w @ edits, w @ chars),
            numeric=ratio(w @ nums, total),
            numeric_only=ratio(w @ (nums * ~verified), total - den),
            verified_numeric=ratio(w @ (nums * verified), den),
            equal_group_exact=ratio(w @ (ok * factors), groups),
            digit_exact=ratio(w @ correct_digits, den),
            point_miss=ratio(w @ pts, w @ masks["point"]),
            point_shift=ratio(w @ shift, w @ masks["point"]),
            false_point=ratio(w @ extra, w @ masks["no_point"]),
            leading_exact=ratio(w @ (ok * masks["leading"]), w @ masks["leading"]),
            leading_drop=ratio(w @ column(a, "leading_dropped"), w @ masks["leading"]),
        )
        out["quality"].append(
            dict(
                **meta,
                arm=label,
                k=a[0]["k"],
                n_input=a[0]["n"],
                n=len(a),
                verified=int(verified.sum()),
                correct=int(ok.sum()),
                edits=int(edits.sum()),
                chars=int(chars.sum()),
                n_numeric_ok=int(nums.sum()),
                n_numeric_only_ok=int(nums[~verified].sum()),
                n_verified_numeric=int(nums[verified].sum()),
                valid=int(column(a, "valid").sum()),
                verified_valid=int(column(a, "valid")[verified].sum()),
                cap=sum(r["stop"] == "limit" for r in a),
                n_point=int(masks["point"].sum()),
                miss=int(pts.sum()),
                shift=int(shift.sum()),
                spurious=int(extra.sum()),
                n_leading=int(masks["leading"].sum()),
                leading_correct=int(ok[masks["leading"]].sum()),
                zero_suffix=int(column(a, "zero_suffix").sum()),
                point_only=int(column(a, "point_only").sum()),
                **{k: v[0] for k, v in ests[label].items()},
                mean_nt=column(a, "nt").mean(),
                mean_kv=column(a, "kv_bytes").mean(),
                **hot(a),
            )
        )
    for a, b in contrasts(sorted(arms)):
        for title, mask in [("all", np.ones(len(verified), bool)), ("unverified", ~verified)]:
            out["numeric_transitions"].append(
                dict(
                    **meta,
                    arm=a,
                    reference=b,
                    subset=title,
                    **transfer(
                        column(arms[b], "numeric_ok")[mask], column(arms[a], "numeric_ok")[mask]
                    ),
                )
            )
    return ests, out


def quality_unit(arg):
    run, cal, d, dest = arg
    samples, arms = derived(run, d)
    scale = arms["D"][0]["scale"]
    meta = dict(scale=scale, source=d)
    w = weights(samples)
    masks = strata_cohort(samples)
    if d == "TRODO":
        estimates, tables = trodo_values(samples, arms, w, meta, masks)
    else:
        train, cal_arms = derived(cal, d)
        assert not ({s["group_id"] for s in samples} & {s["group_id"] for s in train})
        estimates, tables = matched_values(samples, arms, train, cal_arms, w, meta, dest)
        del train, cal_arms
    tables["paired"] = ci_rows(estimates, contrasts(sorted(arms)), dict(**meta, n=len(samples)))
    tables["marginal"] = [
        dict(**meta, arm=l, metric=k, **ci(v))
        for l, entry in estimates.items()
        for k, v in entry.items()
    ]
    tables.update(pair_tables(samples, arms, masks, w, meta))
    for key, tab in tables.items():
        if tab:
            write(dest / d / (key + ".csv"), tab)
    print("DONE", meta, len(arms), sum(len(v) for v in tables.values()), flush=True)
    return dict(
        source=d, scale=scale, rows=len(samples), arms=sorted(arms), test=run.name, cal=cal.name
    )


def main():
    dest = Path(sys.argv[1])
    test, cal = parentruns()[:2]
    with ProcessPoolExecutor(max_workers=4) as pool:
        done = list(pool.map(quality_unit, [(test, cal, d, dest) for d in IND]))
    atomic(dest / "statistics.json", dict(cohorts=done, reps=REPLICATES, seed=42))


if __name__ == "__main__":
    main()
