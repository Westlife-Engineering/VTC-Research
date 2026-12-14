"""Independent score audit from generated text and first-answer log probabilities.

Uses python decimal arithmetic, Levenshtein and scikit-learn. No imports from the
primary scoring, extraction, bootstrap or analysis modules. Never reads image data
to modify a reference or to select an arm. All joins use the actual IDs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from itertools import chain
from pathlib import Path
from statistics import fmean
import csv, gzip, json, math, re, sys

from Levenshtein import distance
from sklearn.metrics import roc_auc_score, average_precision_score
import numpy as np

from shared.evidence import (
    R,
    IND,
    DEF,
    digest,
    load,
    atomic,
    manifest,
    tasks,
    parentruns,
    verify_config,
)


def file(run, name):
    desc = load(run / "complete.json")
    assert desc["config"] == digest(run / "config.json")
    p = run / "outputs" / name
    announced = desc["outputs"]["outputs/" + name]
    assert digest(p) == announced["sha"] and p.stat().st_size == announced["bytes"]
    return p


def csvread(run, name):
    with file(run, name).open(newline="", encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def stream(p):
    with gzip.open(p, "rt", encoding="utf8") as fp:
        for line in fp:
            yield json.loads(line)


def close(x, y, tol=1e-9):
    if x is None:
        return y is None or y == ""
    if isinstance(x, (str, list, dict)):
        return x == y
    if isinstance(x, (int, bool)):
        return int(x) == float(y)
    return math.isclose(float(x), float(y), rel_tol=tol, abs_tol=tol)


def compare(independent, primary, identifier):
    for k, v in independent.items():
        assert k in primary and close(v, primary[k]), (identifier, k, v, primary.get(k))


def reference(d, split):
    table = {}
    edits = load(R / "inputs/TRODO.review.json")["by_id"] if d == "TRODO" else {}
    for s in load(manifest(d)):
        if s["split"] != split:
            continue
        i = s["id"]
        assert i not in table and i.startswith(d + "/")
        if split == "cal":
            assert s["gold"] == 0 and s["official"] == "train"
        if split == "test" and d in DEF:
            assert s["official"] == "test"
        if i in edits:
            assert edits[i]["original"] == s["gold"] and edits[i]["split"] == split == "test"
            s.update(edits[i]["changes"])
        table[i] = s
    return table


def read_display(s, r):
    t = "".join(chr(ord(x) - 65248) if 65281 <= ord(x) <= 65374 else x for x in r["raw"]).strip()
    ok = bool(re.fullmatch(r"[0-9]+([.][0-9]+)?", t)) and r["stop"] != "limit"
    pred = t if ok else ""
    exact_decimal = bool(pred) and Decimal(pred) == Decimal(s["numeric"])
    v = dict(prediction=pred, valid=int(ok), numeric_ok=int(exact_decimal))
    g = s["gold"]
    if g is not None:
        assert Decimal(g) == Decimal(s["numeric"])
        v.update(
            ok=int(pred == g),
            edits=distance(g, pred),
            chars=len(g),
            point_missing=int(g.count(".") == 1 and "." not in pred),
            point_shift=int("." in pred and "." in g and pred[::-1].index(".") != g[::-1].index(".")),
            point_spurious=int("." not in g and "." in pred),
            leading_dropped=int(bool(pred) and re.match(r"0[0-9]", g) is not None and pred[0] != "0"),
        )
        if ok:
            digits = g.replace(".", "") == pred.replace(".", "")
            v.update(
                digits_ok=int(digits),
                point_only=int(digits and g != pred),
                zero_suffix=int(pred == g + ".0"),
            )
    return v


def raw_score(s, r):
    if s["source"] == "TRODO":
        return read_display(s, r)
    score = math.fsum([r["yes"], -r["no"]])
    assert math.isfinite(score) and score == r["s"]
    value = r["raw"].strip().lower()
    valid = bool(value in ("yes", "yes!", "yes.", "no", "no!", "no.")) and r["stop"] != "limit"
    vote = int(value.startswith("yes") and valid)
    return dict(
        s=score,
        yes=r["yes"],
        no=r["no"],
        valid=int(valid),
        natural_yes=vote,
        natural=int(valid and vote == s["gold"]),
    )


def support(s, r):
    if r["n"] != 576 or not s["gold"]:
        return {}
    ids = r.get("focus", r["selected"])
    hits = set(ids)
    maps = s["char_maps"] if s["source"] == "TRODO" else [c["grid"] for c in s["components"]]

    def fraction(area):
        indices, v = area
        return math.fsum(x for i, x in zip(indices, v, strict=True) if i in hits) / math.fsum(v)

    score = fraction(s["target"])
    rates = list(map(fraction, maps))
    b = set(s["target"][0])
    v = dict(
        coverage=score,
        object_count=len(maps),
        object_missed=sum(x <= 1e-8 for x in rates),
        object_half=sum(x >= 0.5 - 1e-8 for x in rates),
        all_hit=int(all(x > 1e-8 for x in rates)),
        slots=r["k"] - len(ids),
        fine=len(ids),
        bg=len(hits - b),
        hits=len(hits & b),
    )
    if s["source"] == "TRODO" and "." in s["gold"]:
        v["point_coverage"] = rates[s["gold"].index(".")]
    return v


def read_instances(raw, scored, d, calibration=None):
    cfg = verify_config(raw)
    scale, split = cfg["scale"], cfg["kind"]
    table = reference(d, split)
    seal = load(R / "inputs/industrial-lock.json")
    assert digest(R / "inputs/industrial-lock.json") == cfg["files"]["inputs/industrial-lock.json"]
    labels = seal["matrices"][scale][split]["labels"][d]
    inspect = load(file(scored, d + ".checks.json"))
    assert inspect["raw"] == raw.name and inspect["config"] == digest(raw / "config.json")
    corpus = {l: {} for l in labels}
    for job, p in tasks(raw, d):
        wanted = {(i, l) for i in job["ids"] for l in labels}
        assert job["labels"] == labels and len(wanted) == job["predictions"]
        for r in stream(p):
            i, l = r["id"], r["arm"]
            s = table[i]
            assert (i, l) in wanted and i not in corpus[l]
            wanted.remove((i, l))
            assert r["source"] == d and r["scale"] == scale and r["gold"] == s["gold"]
            assert s["sha256"] == r["image"] and s["group_id"] == r["group_id"]
            assert len(r["generated_ids"]) == r["nt"] and 0 < r["nt"] <= 32
            assert r["selected"] == sorted(set(r["selected"])) and len(r["selected"]) == r["k"]
            assert cfg["arms"][l]["k"] == r["k"] and cfg["arms"][l]["n"] == r["n"]
            assert r["layer_lengths"] == [
                len(r["mapping"]["input_ids"]) - (0 if j < cfg["arms"][l]["depth"] else r["n"] - r["k"])
                for j in range(28 if scale == "7B" else 36)
            ]
            v = raw_score(s, r)
            if split == "test":
                v.update(support(s, r))
                if d in DEF:
                    threshold = calibration[s["category"], l]["threshold"]
                    q = int(v["s"] > threshold)
                    same = int(v["s"] > calibration[s["category"], "D"]["threshold"])
                    v.update(
                        ok=int(q == s["gold"]),
                        alarm=q,
                        at_dense=same,
                        at_dense_ok=int(same == s["gold"]),
                        threshold=threshold,
                    )
            v.update(
                category=s["category"],
                group=s["group_id"],
                gold=s["gold"],
                split=split,
                source=d,
                scale=scale,
                raw=r["raw"],
                nt=r["nt"],
                stop=r["stop"],
                kv_bytes=r["kv_bytes"],
                k=r["k"],
                n=r["n"],
            )
            corpus[l][i] = v
        assert not wanted
    seen = set()
    for row in stream(file(scored, d + ".jsonl.gz")):
        i, l = row["id"], row["arm"]
        assert (i, l) not in seen
        seen.add((i, l))
        compare(corpus[l][i], row, (d, l, i))
    assert len(seen) == len(table) * len(labels)
    assert all(a.keys() == table.keys() for a in corpus.values())
    print("per ID", scale, d, split, len(seen), "verified", flush=True)
    return table, corpus


def regenerate_calibration(scored, d, data):
    expected = load(file(scored, d + ".thresholds.json"))["data"]
    index = {(x["category"], x["arm"]): x for x in expected}
    ans = {}
    for l, rows in data.items():
        cat = defaultdict(list)
        for i, v in rows.items():
            cat[v["category"]].append(v["s"])
        for c, values in cat.items():
            n = len(values)
            rank = math.ceil(Decimal(n) * Decimal("0.95"))
            threshold = sorted(values)[rank - 1]
            count = len([z for z in values if z > threshold])
            r = dict(
                n=n,
                rank=rank,
                threshold=threshold,
                alarm_count=count,
                ties=values.count(threshold),
                rate=count / n,
            )
            compare(r, index[c, l], (d, c, l))
            ans[c, l] = r
    assert ans.keys() == index.keys() and len(ans) == len(expected)
    return ans


def readout_summary(table, events):
    v = list(events.values())
    good = [r for r in v if r["gold"] is not None]
    leading = [r for r in good if re.match("0[0-9]", r["gold"])]
    totals = lambda k, a=good: sum(r.get(k, 0) for r in a)
    missing = totals("point_missing")
    shifted = totals("point_shift")
    spurious = totals("point_spurious")
    chars = totals("chars")
    pts = sum("." in r["gold"] for r in good)
    n = len(v)
    nv = len(good)
    assert (n, nv, chars, len(leading), pts) == (1936, 1662, 9463, 473, 192)
    means = defaultdict(list)
    for row in good:
        means[row["group"]].append(row["ok"])
    exact = totals("ok")
    numeric = totals("numeric_ok", v)
    sub = totals("numeric_ok")
    return dict(
        n=n,
        verified=nv,
        correct=exact,
        edits=totals("edits"),
        chars=chars,
        n_numeric_ok=numeric,
        n_numeric_only_ok=numeric - sub,
        n_verified_numeric=sub,
        valid=totals("valid", v),
        verified_valid=totals("valid"),
        cap=sum(r["stop"] == "limit" for r in v),
        n_point=pts,
        miss=missing,
        shift=shifted,
        spurious=spurious,
        n_leading=len(leading),
        leading_correct=totals("ok", leading),
        zero_suffix=totals("zero_suffix"),
        point_only=totals("point_only"),
        exact=exact / nv,
        cer=totals("edits") / chars,
        numeric=numeric / n,
        numeric_only=(numeric - sub) / (n - nv),
        verified_numeric=sub / nv,
        equal_group_exact=fmean(fmean(a) for a in means.values()),
        digit_exact=totals("digits_ok") / nv,
        point_miss=missing / pts,
        point_shift=shifted / pts,
        false_point=spurious / (nv - pts),
        leading_exact=totals("ok", leading) / len(leading),
        leading_drop=totals("leading_dropped", leading) / len(leading),
    )


def classes(events, dense, calibration, arm):
    categories = defaultdict(list)
    for i, s in events.items():
        categories[s["category"]].append(i)
    results = {}
    for c, ids in categories.items():
        scores = [events[i]["s"] for i in ids]
        y = [events[i]["gold"] for i in ids]
        pos = sum(y)
        neg = len(y) - pos
        assert pos and neg
        t = calibration[c, arm]
        td = calibration[c, "D"]
        cm = lambda key: sum(events[i][key] * events[i]["gold"] for i in ids)
        tp = cm("alarm")
        fp = sum(events[i]["alarm"] for i in ids) - tp
        altp = cm("at_dense")
        alfp = sum(events[i]["at_dense"] for i in ids) - altp
        results[c] = dict(
            n_cal=t["n"],
            threshold=t["threshold"],
            dense_threshold=td["threshold"],
            cal_fp=t["alarm_count"],
            cal_ties=t["ties"],
            n=len(ids),
            pos=pos,
            neg=neg,
            tp=tp,
            fp=fp,
            fn=pos - tp,
            tn=neg - fp,
            dense_tp=altp,
            dense_fp=alfp,
            natural_ok=sum(events[i]["natural"] for i in ids),
            valid=sum(events[i]["valid"] for i in ids),
            mean_shift=fmean(events[i]["s"] - dense[i]["s"] for i in ids),
            auroc=roc_auc_score(y, scores),
            ap=average_precision_score(y, scores),
            recall=tp / pos,
            fpr=fp / neg,
            dense_recall=altp / pos,
            dense_fpr=alfp / neg,
        )
    return results


def defect_summary(by_c, events, dense):
    rows = list(by_c.values())
    counts = "n_cal cal_fp cal_ties n pos neg tp fp fn tn dense_tp dense_fp natural_ok valid".split()
    sums = {k: sum(r[k] for r in rows) for k in counts}
    rates = {k: fmean(x[k] for x in rows) for k in "auroc ap recall fpr dense_recall dense_fpr".split()}
    gaps = [v["s"] - dense[i]["s"] for i, v in events.items()]
    return dict(
        **sums,
        **rates,
        categories=len(rows),
        micro_recall=sums["tp"] / sums["pos"],
        micro_fpr=sums["fp"] / sums["neg"],
        cal_fpr=sums["cal_fp"] / sums["n_cal"],
        natural=sums["natural_ok"] / sums["n"],
        mean_shift=fmean(gaps),
        abs_shift=fmean(map(abs, gaps)),
    )


def audit_transitions(stats, d, events, ratios):
    cells = 0
    check_value = 0
    for x in csvread(stats, d + "/transitions.csv"):
        if x["slice"] not in ("verified", "all"):
            continue
        test = events[x["arm"]]
        base = events[x["reference"]]
        counts = Counter((r["ok"], test[i]["ok"]) for i, r in base.items() if "ok" in r)
        v = dict(
            n=sum(counts.values()),
            both_right=counts[1, 1],
            loss=counts[1, 0],
            gain=counts[0, 1],
            both_wrong=counts[0, 0],
            n_right=counts[1, 1] + counts[1, 0],
            n_wrong=counts[0, 0] + counts[0, 1],
        )
        compare(v, x, (d, x["reference"], x["arm"]))
        cells += 1

    def value(arm, key):
        if "-" in arm:
            a, b = arm.split("-")
            return value(a, key) - value(b, key)
        return ratios[arm][key.removeprefix("recalibrated_")]

    for x in csvread(stats, d + "/paired.csv"):
        k = x["metric"]
        a = value(x["arm"], k)
        b = value(x["reference"], k)
        compare(dict(value=a - b, arm_value=a, reference_value=b), x, (d, x["reference"], x["arm"], k))
        assert int(x["valid_reps"]) <= 2000 and (
            float(x["low"]) <= float(x["high"]) or int(x["valid_reps"]) == 0
        )
        check_value += 1
    assert cells > 0 and check_value > 0
    return dict(transition_rows=cells, paired_estimates=check_value)


def audit_unit(settings):
    d, dest, parents = settings
    cal, cscore = parents[:2]
    scale = verify_config(cal)["scale"]
    diagnostic = dict(source=d, scale=scale)
    cuts = {}
    if d in DEF:
        train, data = read_instances(cal, cscore, d)
        cuts = regenerate_calibration(cscore, d, data)
        diagnostic.update(cal_rows=len(train) * len(data), cutoffs=len(cuts))
        del data
    if len(parents) == 2:
        return diagnostic
    raw, scored, stats = parents[2:5]
    assert verify_config(raw)["scale"] == scale
    samples, events = read_instances(raw, scored, d, cuts)
    if d in DEF:
        assert not {s["group_id"] for s in samples.values()} & {s["group_id"] for s in train.values()}
    summary = csvread(stats, d + "/quality.csv")
    prior = {r["arm"]: r for r in summary}
    assert len(prior) == len(summary) and prior.keys() == events.keys()
    results = {}
    by_class = {}
    if d in DEF:
        categories = csvread(stats, d + "/categories.csv")
        by_class = {(v["category"], v["arm"]): v for v in categories}
        assert len(categories) == len(by_class) == len(cuts)
    for l, table in events.items():
        if d == "TRODO":
            values = readout_summary(samples, table)
        else:
            classes_rows = classes(table, events["D"], cuts, l)
            for c, r in classes_rows.items():
                compare(r, by_class[c, l], (d, c, l))
            values = defect_summary(classes_rows, table, events["D"])
        unit = next(iter(table.values()))
        values.update(
            k=unit["k"],
            n_input=unit["n"],
            mean_nt=fmean(r["nt"] for r in table.values()),
            mean_kv=fmean(r["kv_bytes"] for r in table.values()),
        )
        compare(values, prior[l], (d, l))
        results[l] = values
    diagnostic.update(
        test_rows=len(events) * len(samples),
        classes=len(by_class),
        quality_rows=len(events),
        **audit_transitions(stats, d, events, results),
    )
    atomic(dest / (d + ".json"), dict(verified=diagnostic, statistics=results))
    print("matched", diagnostic, flush=True)
    return diagnostic


def main():
    parents = parentruns()
    assert len(parents) in (2, 5)
    ds = DEF if len(parents) == 2 else IND
    dest = Path(sys.argv[1])
    with ProcessPoolExecutor(max_workers=len(ds)) as executor:
        reports = list(executor.map(audit_unit, [(d, dest, parents) for d in ds]))
    combined = Counter()
    for q in reports:
        combined.update({k: v for k, v in q.items() if type(v) is int})
    assert combined["cal_rows"] == load(parents[0] / "complete.json")["predictions"]
    if len(parents) > 2:
        assert combined["test_rows"] == load(parents[2] / "complete.json")["predictions"]
    atomic(
        dest / "verified.json",
        dict(
            libraries=reports,
            totals=combined,
            method="Python sort, Levenshtein, sklearn ROC/Average Precision",
        ),
    )
    print(combined, flush=True)


if __name__ == "__main__":
    main()
