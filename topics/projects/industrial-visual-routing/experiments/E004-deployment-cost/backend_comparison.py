"""Exploratory cross-backend analysis. Preserve per-UUID dense controls and exact timing cohorts."""

from __future__ import annotations
from pathlib import Path
import bisect, datetime as dt, math, sys
from collections import defaultdict
import numpy as np
from shared.evidence import IND, R, parentruns, atomic, digest, load
from shared.ledger import telemetry
from sdpa_isolation import check as live_workers
from shared.statistics_utils import ci, write
from timing_results import timed_resamples
from timing_health import labels
from fronts import decompose, on_front
from sensitivity import lengths
from audit_timing import raw, rows, checked, parents


def stamp(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat(timespec="milliseconds")


def within_request(blocks, monitor, index, scale, backend, tables):
    """Describe the position of driver polls. Windows can reach into earlier requests."""
    for length in (16, 64):
        counts = [[] for _ in range(10)]
        fractions = []
        padding = []
        for (task, arm, n), batch in blocks.items():
            if n != length:
                continue
            for r in batch:
                u = r["gpu"]
                a, b = r["before"]["utc"], r["after"]["utc"]
                interval_ms = (b - a) * 1e3
                fractions.append(r["ttft"] / interval_ms)
                padding.append(interval_ms - r["e2e"])
                start = bisect.bisect_left(index[u], a)
                stop = bisect.bisect_right(index[u], b)
                for point in monitor[u][start:stop]:
                    dec = min(9, int(10 * (point[0] - a) / (b - a)))
                    assert 0 <= dec < 10
                    counts[dec].append((point[0], u, point[3], task, arm))
        expected = [
            row
            for row in tables["activity"]
            if (row["scale"], row["backend"], row["fixed"]) == (scale, backend, length)
        ]
        assert sum(row["samples"] for row in expected) == sum(map(len, counts))
        assert len(fractions) == sum(r["requests"] for r in expected)
        assert min(fractions) > 0 and max(fractions) < 1
        for i, block in enumerate(counts):
            util = [r[2] for r in block]
            assert len(util) == len({(r[0], r[1]) for r in block}) > 0
            tables["request_position"].append(
                dict(
                    scale=scale,
                    backend=backend,
                    fixed=length,
                    start_pct=i * 10,
                    end_pct=(i + 1) * 10,
                    requests=len(fractions),
                    samples=len(util),
                    devices=len({r[1] for r in block}),
                    pairs=len({(r[3], r[4]) for r in block}),
                    sample_mean=np.mean(util),
                    sample_p10=np.quantile(util, 0.10),
                    sample_median=np.median(util),
                    sample_p90=np.quantile(util, 0.90),
                    sample_zero=util.count(0),
                    approximate_ttft_pct=100 * np.median(fractions),
                    ttft_pct_p95=100 * np.quantile(fractions, 0.95),
                    outside_wall_ms_median=np.median(padding),
                    outside_wall_ms_p95=np.quantile(padding, 0.95),
                )
            )


def measured(run, expected, scale, watches, tables):
    anchor, *runs = parents(run)
    ref = load(checked(anchor, "reference.json"))
    assert ref["protocol"]["backend"] == expected and ref["protocol"]["scale"] == scale
    which = {
        (r["tag"], r["task"], r["arm"], int(r["fixed"])): r
        for r in rows(run, "decisions")
        if r["included"] == "1"
    }
    allrows = {}
    timeidx = {k: [x[0] for x in v] for k, v in watches.items()}
    for source in runs:
        for cfg, job, done, n, chunk in raw(source):
            task, arm = job["task"], job["labels"][1]
            key = cfg["tag"], task, arm, n
            if key not in which:
                continue
            dec = which.pop(key)
            assert cfg["backend"] == expected and dec["status"] == "clean"
            u = done["uuid"]
            assert u == dec["uuid"]
            measured = [r for r in chunk if not r["warm"]]
            assert len(measured) == 400 and (task, arm, n) not in allrows
            allrows[task, arm, n] = measured
            traces = []
            by = defaultdict(list)
            for r in measured:
                start = r["before"]["utc"]
                stop = r["after"]["utc"]
                assert start < stop and r["gpu"] == u and r["pid"] == done["pid"]
                left = bisect.bisect_left(timeidx[u], start)
                right = bisect.bisect_right(timeidx[u], stop)
                observations = watches[u][left:right]
                assert all(x[1] == int(dec["card"]) for x in observations)
                traces.extend(observations)
                by[r["arm"]].append(r)
            assert len({r[0] for r in traces}) == len(traces)
            assert all(len(z) == 200 for z in by.values()) and traces
            vals = [x[3] for x in traces]
            end = [r["after"]["utilization"] for r in measured]
            tables["activity"].append(
                dict(
                    scale=scale,
                    backend=expected,
                    task=task,
                    arm=arm,
                    fixed=n,
                    card=dec["card"],
                    uuid=u,
                    run=source.name,
                    job=job["name"],
                    pid=done["pid"],
                    first_utc=stamp(measured[0]["before"]["utc"]),
                    last_utc=stamp(measured[-1]["after"]["utc"]),
                    requests=len(measured),
                    after_mean=np.mean(end),
                    after_median=np.median(end),
                    after_D=np.mean([r["after"]["utilization"] for r in by["D"]]),
                    after_arm=np.mean([r["after"]["utilization"] for r in by[arm]]),
                    samples=len(traces),
                    sample_mean=np.mean(vals),
                    sample_median=np.median(vals),
                    sample_p10=np.quantile(vals, 0.1),
                    sample_p90=np.quantile(vals, 0.9),
                    sample_zeros=sum(x == 0 for x in vals),
                    mean_W=np.mean([x[5] for x in traces]),
                    max_T=max(x[4] for x in traces),
                    mean_clock=np.mean([x[6] for x in traces]),
                )
            )
    assert not which and len(allrows) == (len(labels(scale)) - 1) * 8
    within_request(allrows, watches, timeidx, scale, expected, tables)
    return ref, allrows


def order(t):
    return t["id"], t["phase"], t["iteration"]


def median(v):
    w = [x for x in v if x is not None]
    return float(np.median(w)) if w else float("nan")


def within_hardware(coll, scale):
    # For a common card, balance repeated dense visits to the same image and phase.
    # Equal weight for each image x phase, or each iteration x phase for fixed generation.
    align = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for backend, study in coll.items():
        for (task, a, n), group in study.items():
            for r in group:
                key = task, r["arm"], n, r["gpu"]
                align[key][backend][order(r)].append(r)
    out = []
    for (task, arm, n, uuid), pair in sorted(align.items()):
        if len(pair) != 2:
            continue
        one, two = pair["eager"], pair["sdpa"]
        assert one.keys() == two.keys() and len(one) == 200
        assert all(len(set(len(a) for a in g.values())) == 1 for g in [one, two])

        def pull(book, k):
            return [median(r[k] for r in book[i]) for i in sorted(book)]

        row = dict(
            scale=scale,
            task=task,
            arm=arm,
            fixed=n,
            uuid=uuid,
            visits=200,
            eager_blocks=len(next(iter(one.values()))),
            sdpa_blocks=len(next(iter(two.values()))),
        )
        for book in (one, two):
            for group in book.values():
                assert len({tuple(r["generated_ids"]) for r in group}) == 1
        row.update(
            same_ids=sum(one[i][0]["generated_ids"] == two[i][0]["generated_ids"] for i in one),
            same_length=sum(one[i][0]["nt"] == two[i][0]["nt"] for i in one),
        )
        for k in ("ttft", "e2e", "decision", "tpot", "peak", "nt"):
            if k == "decision" and task != "defect" or k == "tpot" and n == 1:
                continue
            a, b = (float(np.nanmedian(pull(s, k))) for s in (one, two))
            row.update({k + "_eager": a, k + "_sdpa": b, k + "_ratio": b / a})
        out.append(row)
    return out


def comparisons(scale, arm, task, n, block, official, ref):
    # All four visits are paired on ID, not on row position or card.
    meta = dict(scale=scale, task=task, arm=arm, fixed=n)
    ordered = []
    trial = []
    for name in ("eager", "sdpa"):
        seq = block[name][task, arm, n]
        x, y = [sorted((r for r in seq if r["arm"] == l), key=order) for l in ("D", arm)]
        assert len(x) == len(y) == 200
        assert len({r["gpu"] for r in seq}) == len({r["pid"] for r in seq}) == 1
        ordered.extend([x, y])
        trial.append(official[name][task, arm, n])
    assert all(list(map(order, z)) == list(map(order, ordered[0])) for z in ordered)
    meta.update(
        eager_device=trial[0]["card"],
        sdpa_device=trial[1]["card"],
        same_device=int(trial[0]["uuid"] == trial[1]["uuid"]),
    )
    for suffix, a, b in (("dense", ordered[0], ordered[2]), ("arm", ordered[1], ordered[3])):
        meta[suffix + "_ids_changed"] = sum(
            i["generated_ids"] != j["generated_ids"] for i, j in zip(a, b, strict=True)
        )
        meta[suffix + "_length_changed"] = sum(i["nt"] != j["nt"] for i, j in zip(a, b, strict=True))
    idx = timed_resamples(ordered[0] + ordered[1], ref) if not n else None
    out = []
    for metric in ("ttft", "decision", "e2e", "tpot", "peak", "cache_prompt"):
        if metric == "decision" and task != "defect" or n == 1 and metric == "tpot":
            continue
        prefix = metric + "_"
        a, b = [float(t[prefix + "ratio"]) for t in trial]
        row = dict(
            **meta,
            metric=metric,
            eager=a,
            sdpa=b,
            relative_change=b / a - 1,
            cross_one=int((a - 1) * (b - 1) < 0),
        )
        if metric not in ("peak", "cache_prompt"):
            arrays = [
                np.asarray([r[metric] if r[metric] is not None else np.nan for r in z]) for z in ordered
            ]

            def rate(v):
                x, y, z, w = v
                return y / x, w / z

            q = rate([np.nanmedian(x) for x in arrays])
            assert np.allclose(q, [a, b], atol=1e-9)
            if idx is not None:
                q0, q1 = rate([np.nanmedian(x[idx], axis=1) for x in arrays])
                interval = ci(q1 / q0 - 1)
                row.update(low=interval["low"], high=interval["high"], valid=interval["valid_reps"])
        out.append(row)
    return out


def points(scale, q, bench, tag, base):
    quality = {(r["source"], r["arm"], r["metric"]): r for r in rows(q, "quality")}
    costs = {(r["task"], r["arm"]): r for r in rows(bench, "natural") if r["scope"] == "pooled"}
    out = []
    for d in IND:
        task = "reading" if d == "TRODO" else "defect"
        metric = "exact" if task == "reading" else "auroc"
        risk = ("numeric", "cer", "digit_exact") if task == "reading" else ("recall", "fpr", "ap")
        time = ("ttft", "e2e", "peak") + (("decision",) if d != "TRODO" else ())
        block = []
        for a in labels(scale):
            rec = quality[d, a, metric]
            p = dict(
                scale=scale,
                backend=tag,
                source=d,
                arm=a,
                metric=metric,
                n=rec["n_scored"],
                score=float(rec[tag]),
            )
            for name in risk:
                p[name] = float(quality[d, a, name][tag])
            for m in time:
                p[m] = 1.0 if a == "D" else float(costs[task, a][m + "_ratio"])
            block.append(p)
        for p in block:
            for k in time:
                p["front_" + k] = int(not on_front(p, block, [k]))
                if tag == "eager":
                    q0 = base[scale, d, p["arm"]]
                    assert math.isclose(float(q0["score"]), p["score"], abs_tol=1e-10)
                    assert math.isclose(float(q0[k]), p[k], abs_tol=1e-10)
                    assert int(q0["efficient_" + k]) == p["front_" + k]
            if task == "defect":
                cost = ("decision", "fpr")
                p["front_alarm"] = int(
                    not any(
                        all(
                            (
                                o["recall"] >= p["recall"],
                                o["decision"] <= p["decision"],
                                o["fpr"] <= p["fpr"],
                            )
                        )
                        and (o["recall"] > p["recall"] or any(o[k] < p[k] for k in cost))
                        for o in block
                    )
                )
        out.extend(block)
    return out


def combine(scale, benchmark, parts, sdbench, sdparts, quality, ver, monitor, tables, base):
    audit = load(checked(ver, "audit.json"))
    assert audit["scale"] == scale and not audit["mismatches"]
    assert [p["run"] for p in audit["proofs"]] == [sdbench.name, sdparts.name]
    assert parents(sdbench)[0] == quality
    refs = {}
    blocks = {}
    official = {}
    for key, b, g in [("eager", benchmark, parts), ("sdpa", sdbench, sdparts)]:
        ref, block = measured(b, key, scale, monitor, tables)
        refs[key] = ref
        blocks[key] = block
        official[key] = {
            (r["task"], r["arm"], int(r["fixed"])): r
            for t in ("natural", "fixed")
            for r in rows(b, t)
            if r["scope"] == "pooled"
        }
        assert block.keys() == official[key].keys()
        tables["points"].extend(points(scale, quality, b, key, base))
        if key == "sdpa":
            tables["length_effects"].extend(lengths(b))
            tables["decomposition"].extend(decompose(g, b))
    assert blocks["eager"].keys() == blocks["sdpa"].keys()
    assert refs["eager"]["arms"] == refs["sdpa"]["arms"]
    assert refs["eager"]["cases"].keys() == refs["sdpa"]["cases"].keys()
    for i, cases in refs["eager"]["cases"].items():
        for a, r in cases.items():
            other = refs["sdpa"]["cases"][i][a]
            for k in (
                "sha",
                "scale",
                "category",
                "truth",
                "group",
                "text",
                "visual",
                "cache_prompt",
                "prompt_hash",
            ):
                assert r[k] == other[k]
    for task, a, n in sorted(blocks["eager"]):
        tables["ratios"].extend(comparisons(scale, a, task, n, blocks, official, refs["eager"]))
    tables["same_card"].extend(within_hardware(blocks, scale))


def main():
    dest = Path(sys.argv[1])
    files = load(dest.parent / "config.json")["files"]
    path = R / "telemetry.csv"
    assert files[str(path)] == digest(path)
    monitor = telemetry(path)
    fronts, *studies = parentruns()
    assert len(studies) == 12
    base = {
        (r["scale"], r["source"], r["arm"]): r for r in rows(fronts, "points") if r["scope"] == "pooled"
    }
    tables = defaultdict(list)
    for i, k in enumerate(("3B", "7B")):
        accepted = [p.name for p in parents(studies[6 * i + 2])[1:]]
        tables["isolation"].extend(live_workers(k, files, accepted))
        combine(k, *studies[6 * i : 6 * i + 6], monitor, tables, base)
        print(k, len(tables["activity"]), flush=True)
    assert len(tables["isolation"]) == 16 and len({x["pid"] for x in tables["isolation"]}) == 16
    assert len(tables["request_position"]) == 80
    assert len(tables["points"]) == 160 and len(tables["activity"]) == 288
    assert len(tables["length_effects"]) == 90 and len(tables["decomposition"]) == 180
    assert sum(t["requests"] for t in tables["activity"]) == 115200
    assert {r["scale"] for r in tables["same_card"] if r["arm"] == "D"} == {"3B", "7B"}
    for n, arr in tables.items():
        write(dest / (n + ".csv"), arr)
    atomic(
        dest / "summary.json",
        dict(
            tables={k: len(z) for k, z in tables.items()},
            scope="full matched programs, exploratory backend contrasts",
            natural_draws=2000,
            seed=42,
            telemetry=digest(path),
            time_origin="within measured requests including final host-side sync",
            timing_windows=sum(x["requests"] for x in tables["activity"]),
        ),
    )


if __name__ == "__main__":
    main()
