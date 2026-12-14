"""Same-device dense pairs, fixed greedy prefixes and non-overlapping timed stages."""

from __future__ import annotations
import numpy as np
from timing_anchor import *
from shared.statistics_utils import ci, ratio, write, REPLICATES

TIME = ("ttft", "e2e", "decision", "tpot")
MEM = ("peak", "reserved", "nvml", "cache_prompt", "cache_final")
STAGES = ("process", "vision", "routing", "lm", "projection", "unassigned", "decode", "ttft", "end")


def moments(v):
    x = np.asarray([y for y in v if y is not None], float)
    if not len(x):
        return {"n": 0}
    assert np.isfinite(x).all()
    return dict(
        n=len(x),
        mean=np.mean(x),
        median=np.median(x),
        p95=np.quantile(x, 0.95),
        sd=np.std(x),
        p05=np.quantile(x, 0.05),
        minimum=x.min(),
        maximum=x.max(),
    )


def metadata(row):
    return {
        k: row[k]
        for k in ("tag", "scale", "suite", "task", "arm", "fixed", "card", "uuid", "job", "pid")
    }


def group_filter(a, part, n):
    yield "pooled", a
    if part == "defect" and not n:
        for d, num in (("KSDD2", 32), ("MVTec", 34), ("VisA", 34)):
            sub = [x for x in a if x["source"] == d]
            assert len(sub) == num * len(a) // 100
            yield d, sub


def grouped(a, suite):
    yield "both" if suite == "main" else "segments", a
    if suite == "main":
        for phase, title in [(0, "forward"), (1, "reverse")]:
            yield title, [x for x in a if x["phase"] == phase]


def phase_rows(meta, a, tables):
    for phase, group in grouped(a, meta["suite"]):
        for l in ("D", meta["arm"]):
            sub = [x for x in group if x["arm"] == l]
            key = dict(**meta, phase=phase, measured=l)
            for k in TIME:
                if k == "decision" and meta["task"] != "defect":
                    continue
                measures = moments([x[k] for x in sub])
                tables["distribution"].append(dict(**key, metric=k, **measures))
            total = sum(x["e2e"] for x in sub)
            nt = sum(x["nt"] for x in sub)
            heads = 4 if meta["scale"] == "7B" else 2
            stats = dict(
                **key,
                calls=len(sub),
                ids=len({x["id"] for x in sub}),
                generated=nt,
                mean_nt=nt / len(sub),
                min_nt=min(x["nt"] for x in sub),
                max_nt=max(x["nt"] for x in sub),
                empty=sum(x["empty"] for x in sub),
                truncated=sum(x["stop"] == "limit" for x in sub),
                visual=sub[0]["visual"],
                kept=sub[0]["index"],
                min_text=min(x["text"] for x in sub),
                max_text=max(x["text"] for x in sub),
                min_rows=min(x["rows"] for x in sub),
                max_rows=max(x["rows"] for x in sub),
                kv_layers=28 if heads == 4 else 36,
                kv_heads=heads,
                dim=128,
                sequential_calls_per_s=1000 * len(sub) / total,
                generated_ids_per_e2e_s=1000 * nt / total,
            )
            for k in MEM:
                stats[k + "_max"] = max(x[k] for x in sub)
                stats[k + "_median"] = np.median([x[k] for x in sub])
            tables["memory"].append(stats)
            watches = [x[t] for x in sub for t in ("before", "after")]
            stats = dict(
                **key,
                snapshots=len(watches),
                power_cap=sum(bool(x["reasons"] & 4) for x in watches),
                power_limit=min(x["limit_mw"] for x in watches) / 1000,
            )
            for k in ("temperature", "sm", "memclock", "power_mw", "load1", "utilization"):
                v = [x[k] for x in watches]
                stats.update({k + "_min": min(v), k + "_mean": np.mean(v), k + "_max": max(v)})
            tables["telemetry"].append(stats)


def timed_resamples(rows, ref):
    # One timing image per source group. Preserve all repeats, and stratum totals.
    # Each arm sees the same image on both orders. Resample images, not iterations.
    labels = defaultdict(list)
    for r in rows:
        labels[r["id"]].append(r)
    assert all(len(rs) == 4 for rs in labels.values())
    groups = defaultdict(list)
    ids = sorted(labels)
    for i, sid in enumerate(ids):
        d = ref["cases"][sid]["D"]
        s = (d["source"], d["truth"] if d["source"] in DEF else d["category"])
        groups[s].append(i)
    rng = np.random.default_rng(42)
    pick = np.arange(len(ids))[None, :].repeat(REPLICATES + 1, axis=0)
    for s in sorted(groups):
        g = groups[s]
        pick[1:, g] = rng.choice(g, (REPLICATES, len(g)), replace=True)
    index = np.stack([2 * pick, 2 * pick + 1], axis=-1).reshape(REPLICATES + 1, -1)
    return index


def pair_time(meta, a, ref, tables):
    natural = meta["fixed"] == 0
    dense, alt = [
        sorted((x for x in a if x["arm"] == l), key=lambda r: (r["id"], r["phase"], r["iteration"]))
        for l in ("D", meta["arm"])
    ]
    assert len(dense) == len(alt) > 0
    assert all(
        (x["id"], x["phase"], x["iteration"], x["order"])
        == (y["id"], y["phase"], y["iteration"], 1 - y["order"])
        for x, y in zip(dense, alt, strict=True)
    )
    selected = timed_resamples(a, ref) if natural else None
    row = dict(
        **meta,
        requests_per_arm=len(dense),
        ids=len({x["id"] for x in alt}),
        fixed_experiment=int(not natural),
        longer=sum(y["nt"] > x["nt"] for x, y in zip(dense, alt, strict=True)),
        shorter=sum(y["nt"] < x["nt"] for x, y in zip(dense, alt, strict=True)),
    )
    for k in TIME:
        if k == "decision" and meta["task"] != "defect":
            continue
        x, y = [
            np.asarray([r[k] if r[k] is not None else np.nan for r in arm], dtype=float)
            for arm in (dense, alt)
        ]
        if not np.isfinite(x).any() or not np.isfinite(y).any():
            continue
        refval, cand = map(np.nanmedian, (x, y))
        phase = []
        for zz in (0, 1):
            h = np.array([r["phase"] == zz for r in dense])
            phase.append(np.nanmedian(y[h]) / np.nanmedian(x[h]))
        rel = cand / refval
        paired = np.isfinite(x) & np.isfinite(y)
        values = dict(
            **meta,
            metric=k,
            n=len(x),
            paired=int(paired.sum()),
            ids=row["ids"],
            candidate=cand,
            dense=refval,
            ms=cand - refval,
            ratio=rel,
            mean_ratio=np.nanmean(y) / np.nanmean(x),
            p95_ratio=np.nanquantile(y, 0.95) / np.nanquantile(x, 0.95),
            speedup=1 / rel,
            paired_median_ms=np.median(y[paired] - x[paired]) if paired.any() else None,
            forward=phase[0],
            reverse=phase[1],
            order_gap=abs(phase[0] - phase[1]),
            faster_calls=int((y < x).sum()),
            both_phases_faster=int(max(phase) < 1),
            both_phases_slower=int(min(phase) > 1),
        )
        if natural:
            # Estimate the ratio of the two medians. Exclude one-ID calls for TPOT.
            statx, staty = [
                (
                    np.median(v[selected], axis=1)
                    if np.isfinite(v).all()
                    else np.nanmedian(v[selected], axis=1)
                )
                for v in (x, y)
            ]
            inter = ci(staty / statx)
            delta = ci(staty - statx)
            assert abs(inter["value"] - rel) < 1e-8 and abs(delta["value"] - (cand - refval)) < 1e-8
            values.update(
                low=inter["low"],
                high=inter["high"],
                delta_low=delta["low"],
                delta_high=delta["high"],
                reps=inter["valid_reps"],
            )
        tables["timing_pairs"].append(values)
        for f in (
            "candidate",
            "dense",
            "ms",
            "ratio",
            "speedup",
            "low",
            "high",
            "forward",
            "reverse",
            "p95_ratio",
        ):
            row[k + "_" + f] = values.get(f)
    for k in MEM:
        x, y = (max(v[k] for v in arm) for arm in (dense, alt))
        row.update({k + "_dense": x, k + "_candidate": y, k + "_ratio": y / x})
    tables["fixed" if meta["fixed"] else "natural"].append(row)


def segments(meta, a, tables):
    for measured in ("D", meta["arm"]):
        sub = [x for x in a if x["arm"] == measured]
        for clock in ("wall", "event"):
            times = [x[clock + "_parts"].copy() for x in sub]
            for t in times:
                t["unassigned"] = t["ttft"] - sum(t[k] for k in STAGES[:5])
                if clock == "wall":
                    assert t["unassigned"] >= -1e-5
            for k in STAGES:
                vals = [v[k] for v in times]
                tables["segments"].append(
                    dict(**meta, measured=measured, clock=clock, stage=k, **moments(vals))
                )


def preflight(ref, runs, dest):
    tables = defaultdict(list)
    seen = set()
    prefixes = {}
    winners = {}
    parity = Counter()
    for key, q, payload in batches(runs):
        tables["decisions"].append(q)
        accepted = q["included"] == 1
        meta = metadata(q)
        measured = [r for r in payload if not r["warm"]]
        assert measured
        anchor = ref["cases"]
        matches = 0
        for r in payload:
            i, l = r["id"], r["arm"]
            baseline = anchor[i][l]
            matches += validate_trial(r, baseline, q["suite"] == "segments")
            # Compare fixed 1, 16 and 64 even if they were repeated in separate processes.
            if r["fixed"]:
                ids = r["generated_ids"]
                prev = prefixes.get((i, l), [])
                k = min(len(prev), len(ids))
                assert ids[:k] == prev[:k], (r["arm"], r["id"], r["fixed"])
                if k < len(ids):
                    prefixes[i, l] = ids
        parity["all"] += len(payload)
        parity["prefix_ids"] += matches
        if accepted:
            parity["accepted"] += len(payload)
            parity["timed"] += len(measured)
        tables["prefix"].append(
            dict(
                **meta,
                included=int(accepted),
                first_correct=len(payload),
                verified_ids=matches,
                natural_full=len(payload) if not q["fixed"] else 0,
                scores_exact=len(payload) if q["task"] == "defect" else 0,
                prefix_mismatch=0,
                kv_mismatch=0,
            )
        )
        if not accepted:
            for l in ("D", q["arm"]):
                sub = [r for r in measured if r["arm"] == l]
                tables["rejected"].append(
                    dict(
                        **meta,
                        measured=l,
                        reason=q["status"],
                        n=len(sub),
                        flagged=q["flags"],
                        ttft=np.median([r["ttft"] for r in sub]),
                        e2e=np.median([r["e2e"] for r in sub]),
                        peak=max(r["peak"] for r in sub),
                    )
                )
            continue
        assert key not in seen
        seen.add(key)
        for group, rows in group_filter(measured, q["task"], q["fixed"]):
            m = dict(**meta, scope=group)
            phase_rows(m, rows, tables)
            if q["suite"] == "main":
                pair_time(m, rows, ref, tables)
            else:
                segments(m, rows, tables)
        winners[key] = meta
    missing = required(q["scale"], q["suite"]) - seen
    if prefixes:
        assert all(len(v) == 64 for v in prefixes.values())
        assert len(prefixes) == len(ref["arms"]) * 2
    for name, t in tables.items():
        write(dest / (name + ".csv"), t)
    outcome = dict(
        **parity,
        selected=len(winners),
        pending=sorted(missing),
        attempts=len(tables["decisions"]),
        scale=q["scale"],
        suite=q["suite"],
        quality_run=ref["raw"],
        checked_prefix64=len(prefixes),
        bootstraps=REPLICATES,
        seed=42,
        references=len(ref["cases"]),
        receipts={r.name: digest(r / "complete.json") for r in runs},
    )
    print(outcome, flush=True)
    atomic(dest / "summary.json", outcome)
    assert not missing, missing


def main():
    ref_run, *runs = parentruns()
    reference = read_reference(ref_run, runs)
    preflight(reference, runs, Path(sys.argv[1]))


if __name__ == "__main__":
    main()
