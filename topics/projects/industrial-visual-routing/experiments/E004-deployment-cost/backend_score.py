"""Compare both backends by identity before any SDPA timing. Full, independently calibrated cohorts."""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import gzip, json, math, sys
from pathlib import Path
import numpy as np
from extract import check_unit, outcome
from shared.evidence import (
    DEF,
    IND,
    R,
    load,
    atomic,
    digest,
    groups,
    verify_config,
    prepared,
    parentruns,
    raw_rows,
)
from shared.scoring import calibrate, rank_scores
from shared.statistics_utils import weights, ratio, ci, write, read, REPLICATES
from shared.holdout import config_hash
from timing_anchor import COMPARE, verified_file
from timing_health import labels, frozen_cohort
from sdpa import ADD, check_backend, project


def same_input(a, b):
    for k in (
        "source",
        "group_id",
        "id",
        "arm",
        "split",
        "scale",
        "k",
        "n",
        "image",
        "gold",
        "layer_lengths",
        "kv_shape",
        "kv_bytes",
    ):
        assert a[k] == b[k], (a["id"], k)
    ma, mb = (r["mapping"] for r in (a, b))
    assert set(ma) == set(mb)
    assert all(ma[k] == mb[k] for k in ma if k != "visual_hash")
    sel = set(a["selected"])
    other = set(b["selected"])
    assert len(sel) == len(other) == a["k"]
    diff = len(sel - other)
    if a["arm"] in ("D", "Z", "U", "Z616", "UD", "UP", "LD", "LP"):
        assert not diff
    if not diff:
        assert a["position_hash"] == b["position_hash"]
    return dict(
        replaced=diff,
        fraction=diff / len(sel),
        jaccard=len(sel & other) / len(sel | other),
        visual_changed=int(ma["visual_hash"] != mb["visual_hash"]),
        first_changed=int(a["first_id"] != b["first_id"]),
        ids_changed=int(a["generated_ids"] != b["generated_ids"]),
        text_changed=int(a["raw"] != b["raw"]),
        tokens_delta=b["nt"] - a["nt"],
    )


def make_anchor(s, r, e):
    x = {k: r[k] for k in COMPARE if k in r}
    x.update(
        sha=r["image"],
        group=s["group_id"],
        category=s["category"],
        truth=s["gold"],
        text=len(r["mapping"]["input_ids"]) - r["n"],
        index=r["k"],
        visual=r["n"],
        cache_prompt=r["kv_bytes"],
        prefill_shape=r["kv_shape"],
        prompt_hash=config_hash(r["mapping"]["input_ids"]),
    )
    x.update(
        {
            k: e[k]
            for k in ("ok", "alarm", "threshold", "valid", "invalid", "edits", "chars", "natural_yes")
            if k in e
        }
    )
    return x


def metrics(samples, rows, w):
    def col(k):
        return np.asarray([r.get(k, 0) for r in rows], float)

    if samples[0]["source"] == "TRODO":
        eligible = np.array([s["gold"] is not None for s in samples])
        assert eligible.sum() == 1662
        return dict(
            exact=ratio(w @ col("ok"), w @ eligible),
            numeric=ratio(w @ col("numeric_ok"), w.sum(axis=1)),
            cer=ratio(w @ col("edits"), w @ col("chars")),
            digit_exact=ratio(w @ col("digits_ok"), w @ eligible),
        )
    cats = np.array([s["category"] for s in samples])
    y = np.array([s["gold"] for s in samples], bool)
    p = col("s")
    alert = col("alarm").astype(bool)
    assert np.array_equal(p > col("threshold"), alert)
    macro = defaultdict(list)
    for c in sorted(set(cats)):
        idx = cats == c
        v = w[:, idx]
        t = y[idx]
        au, ap = rank_scores(t, p[idx], v)
        macro["auroc"].append(au)
        macro["ap"].append(ap)
        macro["recall"].append(ratio(v @ (alert[idx] & t), v @ t))
        macro["fpr"].append(ratio(v @ (alert[idx] & ~t), v @ ~t))
    return {k: np.mean(np.array(v), axis=0) for k, v in macro.items()}


def aggregate(scale, d, split, label, scope, rows):
    ans = dict(scale=scale, source=d, split=split, arm=label, scope=scope, n=len(rows))

    def vals(k):
        return np.array([r[k] for r in rows])

    for k in ("ids_changed", "text_changed", "first_changed", "visual_changed", "tokens_delta"):
        ans[k] = int(vals(k).sum())
    ans["route_changed"] = int((vals("replaced") > 0).sum())
    for k in ("replaced", "fraction", "jaccard"):
        ans["mean_" + k] = float(np.mean(vals(k)))
    if d != "TRODO":
        ans.update(
            log_odds_changed=int((vals("score_delta") != 0).sum()),
            abs_delta=np.mean(np.abs(vals("score_delta"))),
            max_abs=np.max(np.abs(vals("score_delta"))),
        )
    if split == "test":
        ok = [r for r in rows if "prior" in r]
        gain = sum(r["prior"] < r["now"] for r in ok)
        loss = sum(r["prior"] > r["now"] for r in ok)
        ans.update(eligible=len(ok), gain=gain, loss=loss)
        if d != "TRODO":
            ans.update(
                alarm_flips=gain + loss,
                fix_fn=sum(r["prior"] < r["now"] and r["gold"] == 1 for r in ok),
                add_fn=sum(r["prior"] > r["now"] and r["gold"] == 1 for r in ok),
                fix_fp=sum(r["prior"] < r["now"] and r["gold"] == 0 for r in ok),
                add_fp=sum(r["prior"] > r["now"] and r["gold"] == 0 for r in ok),
                old_cut_flips=sum(r["transfer_flip"] for r in ok),
            )
    return ans


def compare_dataset(args):
    d, scale, runs, old_stats, old_anchor, dest = args
    names = labels(scale)
    primary = {r["arm"]: r for r in read(verified_file(old_stats, d + "/quality.csv"))}
    anchor = load(verified_file(old_anchor, "reference.json"))["cases"]
    wanted = {
        item["id"]: scope
        for group in frozen_cohort().values()
        for phase, scope in (("timed", "timed"), ("warm", "warm"))
        for item in group[phase]
        if item["source"] == d
    }
    blocks = load(R / "inputs" / (d + ".blocks.json"))
    cuts = [{}, {}]
    cals = defaultdict(list)
    tables = defaultdict(list)
    references = {}
    test = [{}, {}]
    for split in ["cal", "test"] if d in DEF else ["test"]:
        a, b = runs[split]
        book = {l: {} for l in names}
        source = prepared(d, split)
        path = dest / (d + "-" + split + ".jsonl.gz")
        with gzip.GzipFile(str(path), "wb", compresslevel=2, mtime=0) as stream:
            for (s, orig), (z, alt) in zip(groups(a, d), groups(b, d), strict=True):
                i = s["id"]
                assert s == z and s["split"] == split
                check_unit(alt, s, scale, names, blocks)
                if split == "test":
                    for records in test:
                        assert i not in records
                        records[i] = {}
                for l in names:
                    x, y = orig[l], alt[l]
                    v = same_input(x, y)
                    assert x["image"] == s["sha256"] and s["gold"] == x["gold"] and i not in book[l]
                    if d != "TRODO":
                        v.update(score_delta=y["s"] - x["s"])
                    scores = []
                    for j, r in enumerate((x, y)):
                        e = outcome(s, r, cuts[j])
                        scores.append(e)
                        if split == "cal":
                            cals[j, s["category"], l].append((s, e["s"]))
                        else:
                            test[j][i][l] = e
                            if i in wanted:
                                w = make_anchor(s, r, e)
                                if j == 0:
                                    assert w == anchor[i][l], (i, l, set(w) ^ set(anchor[i][l]))
                                else:
                                    references.setdefault(i, {})[l] = w
                    if split == "test" and "ok" in scores[0]:
                        v.update(prior=scores[0]["ok"], now=scores[1]["ok"], gold=s["gold"])
                        if d in DEF:
                            old = cuts[0][s["category"], l]
                            v["transfer_flip"] = int((scores[1]["s"] > old) != scores[0]["alarm"])
                    book[l][i] = v
                    stream.write(
                        (
                            json.dumps(
                                dict(eager=scores[0], sdpa=scores[1], difference=v),
                                ensure_ascii=False,
                                separators=(",", ":"),
                                allow_nan=False,
                            )
                            + "\n"
                        ).encode()
                    )
        for l, v in book.items():
            assert set(v) == {s["id"] for s in source}
            tables["drift"].append(aggregate(scale, d, split, l, "all", list(v.values())))
            if split == "test":
                for scope in ("timed", "warm"):
                    cohort = [v[i] for i, value in wanted.items() if value == scope]
                    if cohort:
                        tables["drift"].append(aggregate(scale, d, split, l, scope, cohort))
        if split == "cal":
            for (j, c, l), rows in cals.items():
                pop, val = zip(*rows)
                cuts[j][c, l] = calibrate(pop, val)
            assert cuts[0].keys() == cuts[1].keys()
            for c, l in sorted(cuts[0]):
                tables["cutoffs"].append(
                    dict(
                        scale=scale,
                        source=d,
                        category=c,
                        arm=l,
                        n=len(cals[0, c, l]),
                        eager=cuts[0][c, l],
                        sdpa=cuts[1][c, l],
                    )
                )
        print(scale, d, split, len(source) * len(names), flush=True)
    assert set(references) == set(wanted)
    assert all(set(z) == set(names) for z in references.values())
    assert all(set(x) == {s["id"] for s in source} for x in test)
    w = weights(source)
    values = {}
    for l in names:
        rows = [[x[s["id"]][l] for s in source] for x in test]
        original, current = [metrics(source, q, w) for q in rows]
        values[l] = (original, current)
        for k, r in original.items():
            assert abs(r[0] - float(primary[l][k])) < 1e-10, (scale, d, l, k, r[0], primary[l][k])
            delta = ci(current[k] - r)
            deltaD = ci(current[k] - values["D"][1][k])
            interaction = ci((current[k] - values["D"][1][k]) - (r - values["D"][0][k]))
            curr = ci(current[k])
            tables["quality"].append(
                dict(
                    scale=scale,
                    source=d,
                    arm=l,
                    metric=k,
                    n_total=len(source),
                    n_scored=sum(
                        1
                        for s in source
                        if (d == "TRODO" and (k == "numeric" or s["gold"] is not None))
                        or (
                            d != "TRODO"
                            and (k in ("auroc", "ap") or (k == "recall") == bool(s["gold"]))
                        )
                    ),
                    denominator=sum(len(s["gold"] or "") for s in source)
                    if k == "cer"
                    else len({s["category"] for s in source})
                    if d != "TRODO"
                    else len(source)
                    if k == "numeric"
                    else sum(s["gold"] is not None for s in source),
                    denominator_unit="verified_characters"
                    if k == "cer"
                    else "macro_categories"
                    if d != "TRODO"
                    else "images",
                    eager=r[0],
                    sdpa=curr["value"],
                    low=curr["low"],
                    high=curr["high"],
                    delta=delta["value"],
                    delta_low=delta["low"],
                    delta_high=delta["high"],
                    vs_D=deltaD["value"],
                    vs_D_low=deltaD["low"],
                    vs_D_high=deltaD["high"],
                    effect_change=interaction["value"],
                    change_low=interaction["low"],
                    change_high=interaction["high"],
                    valid=interaction["valid_reps"],
                )
            )
    return tables, references


def main():
    dest = Path(sys.argv[1])
    cal, test, ref_cal, ref_test, stats, anchor = parentruns()
    orig = load(verified_file(anchor, "reference.json"))
    cfg = verify_config(test)
    scale = cfg["scale"]
    prior = orig["protocol"]
    assert orig["raw"] == ref_test.name and prior["backend"] == "eager"
    assert all(cfg[k] == v for k, v in prior.items() if k != "backend")
    runs = {"cal": (ref_cal, cal), "test": (ref_test, test)}
    for split, (base, added) in runs.items():
        c = verify_config(added)
        old = verify_config(base)
        assert c["kind"] == "sdpa_" + split and c["scale"] == scale and c["parents"][0] == base.name
        check_backend(added, c)
        assert c["jobs"] == project(scale, split)
        assert config_hash(c["jobs"]) == load(ADD)["protocol"]["scales"][scale][split]
        for k in old["files"]:
            assert old["files"][k] == c["files"][k]
        for k in ("shared/worker.py", "shared/jobs.py", "shared/routing.py"):
            assert old["code"][k] == c["code"][k]
    assert cfg["parents"][1] == cal.name
    result = defaultdict(list)
    cases = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for tables, refs in pool.map(
            compare_dataset, [(d, scale, runs, stats, anchor, dest) for d in IND]
        ):
            assert not set(cases) & set(refs)
            cases.update(refs)
            for k, t in tables.items():
                result[k].extend(t)
    assert set(cases) == set(orig["cases"]) and len(cases) == 220 and orig["arms"] == cfg["arms"]
    ref = dict(
        orig,
        cases=cases,
        raw=test.name,
        config=digest(test / "config.json"),
        protocol=dict(prior, backend="sdpa"),
    )
    atomic(dest / "reference.json", ref)
    n = len(labels(scale))
    for k, t in result.items():
        write(dest / (k + ".csv"), t)
    assert len(result["quality"]) == 16 * n
    drift = result["drift"]
    totals = {k: sum(r["n"] for r in drift if r["split"] == k and r["scope"] == "all") for k in runs}
    assert totals == {"cal": 11508 * n, "test": 6827 * n}
    assert sum(r["n"] for r in drift if r["scope"] == "timed") == 200 * n
    assert sum(r["n"] for r in drift if r["scope"] == "warm") == 20 * n
    summary = dict(
        backend="sdpa",
        scale=scale,
        arms=labels(scale),
        references=len(cases),
        input_mismatch=0,
        eager_scores_verified=16 * n,
        seed=42,
        reps=REPLICATES,
        totals=totals,
        protocol=digest(ADD),
        tables={k: len(t) for k, t in result.items()},
    )
    atomic(dest / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
