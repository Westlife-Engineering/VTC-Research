"""Link each frozen test quality to its paired relative costs. Point fronts are descriptive."""

from __future__ import annotations
from timing_results import *
from shared.statistics_utils import read


def on_front(r, rows, names):
    def dominates(t):
        # Ties on all axes are both retained.
        weak = t["score"] >= r["score"] and all(t[k] <= r[k] for k in names)
        strict = t["score"] > r["score"] or any(t[k] < r[k] for k in names)
        return weak and strict

    return [t["arm"] for t in rows if dominates(t)]


def costs(stat, scaled, source, unit, scope):
    task = "reading" if source == "TRODO" else "defect"
    metric = "exact" if task == "reading" else "auroc"

    def table(name):
        return read(verified_file(stat, source + "/" + name + ".csv"))

    quality = {r["arm"]: r for r in table("quality")}
    bounds = {r["arm"]: r for r in table("marginal") if r["metric"] == metric}
    paired = {(r["arm"], r["reference"]): r for r in table("paired") if r["metric"] == metric}
    timed = {
        r["arm"]: r
        for r in read(verified_file(unit, "natural.csv"))
        if r["task"] == task and r["scope"] == scope
    }
    assert set(timed) == set(labels(scaled)[1:])
    out = []
    dimensions = ["ttft", "e2e", "peak"] + (["decision"] if task == "defect" else [])
    for a in labels(scaled):
        q = quality[a]
        margin = bounds[a]
        assert q["scale"] == scaled and q["source"] == source and q[metric] == margin["value"]
        score = float(q[metric])
        effect = paired.get((a, "D"))
        assert (effect is None) == (a == "D")
        k = dict(
            scale=scaled,
            source=source,
            scope=scope,
            arm=a,
            metric=metric,
            k=int(q["k"]),
            n_input=int(q["n_input"]),
            n=int(q.get("verified", q["n"])),
            ids=int(next(iter(timed.values()))["ids"]),
            score=score,
            low=float(margin["low"]),
            high=float(margin["high"]),
            valid_reps=int(margin["valid_reps"]),
            delta=float(effect["value"]) if effect else 0.0,
            delta_low=float(effect["low"]) if effect else 0.0,
            delta_high=float(effect["high"]) if effect else 0.0,
        )
        for name in (
            "correct",
            "chars",
            "edits",
            "cer",
            "numeric",
            "valid",
            "ap",
            "recall",
            "fpr",
            "pos",
            "neg",
            "tp",
            "fp",
            "dense_fpr",
            "dense_recall",
        ):
            if name in q:
                k[name] = float(q[name])
        for key in dimensions:
            k[key] = float(timed[a][key + "_ratio"]) if a != "D" else 1.0
            if key != "peak":
                for v in ("low", "high", "forward", "reverse"):
                    k[key + "_" + v] = float(timed[a][key + "_" + v]) if a != "D" else 1.0
        if a != "D":
            assert k["ids"] == int(timed[a]["ids"])
            k.update({key: timed[a][key] for key in ("tag", "card", "job", "pid")})
        out.append(k)
    for r in out:
        for tag, names in [(key, [key]) for key in dimensions] + [("joint", dimensions[:3])]:
            better = on_front(r, out, names)
            r["efficient_" + tag] = int(not better)
            r["dominators_" + tag] = " ".join(better)
    return out, paired


def matched(rows, pairs, margins):
    by = {r["arm"]: r for r in rows}
    table = []
    # Ratios of two within-card relative costs. There is no cross-card ms subtraction.
    for lock in load(LOCK)["protocol"]["iso"]["selection"]:
        a = lock["target"]
        z = zlabel(lock["side"])
        r = by[a]
        other = by[z]
        effect = pairs[a, z]
        assert r["score"] == float(effect["arm_value"]) and other["score"] == float(
            effect["reference_value"]
        )
        comparisons = {col: float(effect[col]) for col in ("value", "low", "high", "valid_reps")}
        record = dict(
            source=r["source"],
            scope=r["scope"],
            scale="7B",
            arm=a,
            resize=z,
            side=lock["side"],
            rule=lock["rule"],
            dev_ttft_gap=lock["relative_error"],
            task_metric=r["metric"],
            n=r["n"],
            score=r["score"],
            resize_score=other["score"],
            **comparisons,
        )
        for metric in ("ttft", "e2e", "peak", "decision"):
            if metric in r:
                record[metric + "_gap"] = other[metric] / r[metric] - 1
                if metric != "peak":
                    for p in ("forward", "reverse"):
                        record[metric + "_" + p + "_gap"] = (
                            other[metric + "_" + p] / r[metric + "_" + p] - 1
                        )
        for name in ("ap", "recall", "fpr", "cer", "numeric"):
            if name in r:
                m = margins[a, z, name]
                record[name + "_delta"] = m["value"]
                record[name + "_low"] = m["low"]
                record[name + "_high"] = m["high"]
        table.append(record)
    return table


def decompose(a, b):
    # Means, not medians, close additively. Instrumented values are never
    # inserted in the uninstrumented TTFT/E2E results.
    labs = labels(load(verified_file(a, "summary.json"))["scale"])
    parts = read(verified_file(a, "segments.csv"))
    times = read(verified_file(b, "distribution.csv"))
    primary = {
        (x["task"], x["arm"], x["scope"], x["measured"], x["metric"]): float(x["mean"])
        for x in times
        if x["phase"] == "both" and x["fixed"] == "0" and x["metric"] in ("ttft", "e2e")
    }
    pairs = defaultdict(dict)
    for r in parts:
        k = tuple(r[name] for name in ("scale", "task", "scope", "arm", "clock"))
        pairs[k][r["measured"], r["stage"]] = float(r["mean"])
    out = []
    for (scale, task, scope, arm, clock), cells in sorted(pairs.items()):
        rec = dict(scale=scale, task=task, scope=scope, arm=arm, clock=clock)
        for stage in STAGES:
            rec[stage] = cells[arm, stage] - cells["D", stage]
        if clock == "wall":
            assert math.isclose(rec["ttft"], sum(rec[k] for k in STAGES[:6]), abs_tol=1e-6)
            assert math.isclose(rec["end"], rec["ttft"] + rec["decode"], abs_tol=1e-6)
            for end, stage in [("ttft", "ttft"), ("e2e", "end")]:
                p = primary[task, arm, scope, arm, end]
                d = primary[task, arm, scope, "D", end]
                rec["primary_" + end + "_ms"] = p - d
                rec["primary_" + end + "_ratio"] = p / d
                rec["instrumented_" + end + "_ratio"] = cells[arm, stage] / cells["D", stage]
            rec["prefill_projection_saved"] = -(rec["lm"] + rec["projection"])
            rec["prefill_net_saved"] = rec["prefill_projection_saved"] - rec["routing"]
        out.append(rec)
    assert len(out) == (len(labs) - 1) * 5 * 2
    return out


def main():
    output = Path(sys.argv[1])
    sets = parentruns()
    assert len(sets) == 6
    all_points = []
    comparisons = []
    stages = []
    summary = []
    for scale, (stat, bench, parts) in zip(("7B", "3B"), [sets[:3], sets[3:]], strict=True):
        for run, suite in [(bench, "main"), (parts, "segments")]:
            d = load(verified_file(run, "summary.json"))
            assert not d["pending"] and d["scale"] == scale and d["suite"] == suite
            parents = load(stat / "config.json")["parents"]
            assert d["quality_run"] == load(R / parents[0] / "config.json")["parents"][0]
        stages.extend(decompose(parts, bench))
        for source in IND:
            margins = {
                (r["arm"], r["reference"], r["metric"]): r
                for r in read(verified_file(stat, source + "/paired.csv"))
            }
            for scope in ["pooled"] if source == "TRODO" else ["pooled", source]:
                out, pairs = costs(stat, scale, source, bench, scope)
                all_points.extend(out)
                if scale == "7B":
                    comparisons.extend(matched(out, pairs, margins))
                for metric in ("ttft", "e2e", "peak", "joint", "decision"):
                    key = "efficient_" + metric
                    if key not in out[0]:
                        continue
                    arms = [x["arm"] for x in sorted(out, key=lambda r: r["score"]) if x[key]]
                    summary.append(
                        dict(
                            scale=scale,
                            source=source,
                            scope=scope,
                            metric=metric,
                            efficient=" ".join(arms),
                        )
                    )
    write(output / "points.csv", all_points)
    write(output / "fronts.csv", summary)
    write(output / "equal_time.csv", comparisons)
    write(output / "decomposition.csv", stages)
    atomic(
        output / "audit.json",
        dict(
            rows=len(all_points),
            fronts=len(summary),
            matched=len(comparisons),
            decompositions=len(stages),
            quality_and_timing_sources=[r.name for r in sets],
        ),
    )


if __name__ == "__main__":
    main()
