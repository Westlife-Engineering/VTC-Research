"""Descriptive extensions on accepted natural pairs. No changes to the main analyses."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from single_device import check, OBS
from audit_timing import parents, rows, raw, checked, sha, load, ci_draw
from shared.evidence import parentruns, atomic
from shared.statistics_utils import write, ci


def term(d, x):
    """An exact symmetric difference over matched natural outputs, in ms."""
    n0, n1 = d["nt"] - 1, x["nt"] - 1
    assert min(n0, n1) >= 0 and all((z["nt"] == 1) == (z["tpot"] is None) for z in (d, x))
    p0, p1 = (z["tpot"] or 0 for z in (d, x))
    tt = x["ttft"] - d["ttft"]
    outcome = x["e2e"] - d["e2e"]
    tail0, tail1 = d["e2e"] - d["ttft"] - n0 * p0, x["e2e"] - x["ttft"] - n1 * p1
    assert min(tail0, tail1) >= -1e-7
    length = rate = unmatched = 0.0
    if n0 and n1:
        length = (n1 - n0) * (p0 + p1) / 2
        rate = (p1 - p0) * (n0 + n1) / 2
    else:
        unmatched = n1 * p1 - n0 * p0
    residual = tail1 - tail0
    assert abs(tt + length + rate + unmatched + residual - outcome) < 1e-7
    return tt, length, rate, unmatched, residual, outcome


def paired(block, arm, cohort, meta):
    index = {}
    for r in block:
        key = (r["id"], r["phase"], r["arm"])
        assert key not in index and not r["warm"] and r["fixed"] == 0
        index[key] = r
    ids = sorted({r["id"] for r in block})
    assert len(ids) * 4 == len(index)
    matched = []
    for item in ids:
        for order in (0, 1):
            base, candidate = (index[item, order, l] for l in ("D", arm))
            assert base["order"] != candidate["order"] and base["iteration"] == candidate["iteration"]
            assert (base["gpu"], base["pid"]) == (candidate["gpu"], candidate["pid"])
            assert base["source"] == candidate["source"]
            matched.append((base, candidate))
    ident = np.array([d["generated_ids"] == x["generated_ids"] for d, x in matched])
    delta = np.array([x["nt"] - d["nt"] for d, x in matched])
    assert np.all(delta[ident] == 0) and np.array_equal(ident[::2], ident[1::2])
    assert np.array_equal(delta[::2], delta[1::2])
    end = np.array([[d["e2e"], x["e2e"]] for d, x in matched])

    def median_ratio(mask):
        if not mask.any():
            return None
        a, b = np.median(end[mask], axis=0)
        return b / a

    effects = np.array([term(d, x) for d, x in matched]).reshape(len(ids), 2, 6).mean(axis=1)
    boot = ci_draw(ids, cohort)
    observed = effects.mean(axis=0)
    est = np.vstack([observed, effects[boot].mean(axis=1)])
    assert np.allclose(est[:, :5].sum(axis=1), est[:, 5], atol=1e-8, rtol=0)
    record = dict(
        scale=meta["scale"],
        task=meta["task"],
        arm=arm,
        scope=meta["scope"],
        tag=meta["tag"],
        job=meta["job"],
        card=meta["card"],
        ids=len(ids),
        pairs=len(matched),
        shorter_ids=(delta[::2] < 0).sum(),
        longer_ids=(delta[::2] > 0).sum(),
        equal_ids=(delta[::2] == 0).sum(),
        same_generated_ids=ident[::2].sum(),
        at_least_one_single_id=sum(min(d["nt"], x["nt"]) == 1 for d, x in matched[::2]),
        same_length_median_ratio=median_ratio(delta == 0),
        same_sequence_median_ratio=median_ratio(ident),
        mean_length_delta=delta.mean(),
    )
    for j, name in enumerate(("ttft", "length", "per_step", "unmatched", "tail", "total")):
        values = ci(est[:, j])
        assert values["valid_reps"] == 2000
        for key in ("value", "low", "high"):
            record[name + "_" + key] = values[key]
    assert abs(end[:, 1].mean() - end[:, 0].mean() - record["total_value"]) < 1e-7
    assert abs(median_ratio(np.ones(len(end), dtype=bool)) - float(meta["e2e_ratio"])) < 1e-8
    for key in ("shorter", "longer"):
        assert record[key + "_ids"] * 2 == int(meta[key])
    return record


def lengths(bench):
    anchor, *runs = parents(bench)
    cohort = load(checked(anchor, "reference.json"))["cases"]
    official = {(r["tag"], r["task"], r["arm"], r["scope"]): r for r in rows(bench, "natural")}
    decisions = {
        (r["tag"], r["task"], r["arm"])
        for r in rows(bench, "decisions")
        if r["fixed"] == "0" and r["included"] == "1" and r["status"] == "clean"
    }
    results = []
    for run in runs:
        for config, job, done, n, chunk in raw(run):
            arm = job["labels"][1]
            k = (config["tag"], job["task"], arm)
            if n or k not in decisions:
                continue
            decisions.remove(k)
            active = [r for r in chunk if not r["warm"]]
            assert len(active) == 400
            subsets = {"pooled": active}
            if k[1] == "defect":
                for d in ("MVTec", "VisA", "KSDD2"):
                    subsets[d] = [r for r in active if r["source"] == d]
            for scope, data in subsets.items():
                info = official.pop(k + (scope,))
                assert info["uuid"] == done["uuid"] and info["pid"] == str(done["pid"])
                results.append(paired(data, arm, cohort, info))
    assert not official and not decisions
    return results


def front_matrix(points, metric, order="", alarms=False):
    axes = [metric] if metric != "joint" else ["ttft", "e2e", "peak"]
    costs = [[float(p[key + order if key != "peak" else key]) for key in axes] for p in points]
    quality = [
        [-float(p["recall"]), float(p["fpr"])] if alarms else [-float(p["score"])] for p in points
    ]
    x = np.hstack([quality, costs])
    assert np.isfinite(x).all()
    weak = (x[:, None, :] <= x[None, :, :]).all(-1)
    strict = (x[:, None, :] < x[None, :, :]).any(-1)
    return [p["arm"] for p, ok in zip(points, ~(weak & strict).any(0), strict=True) if ok]


def changes(fronts):
    groups = defaultdict(list)
    for p in rows(fronts, "points"):
        groups[p["scale"], p["source"], p["scope"]].append(p)
    out = []
    for r in rows(fronts, "fronts"):
        k = (r["scale"], r["source"], r["scope"])
        metric = r["metric"]
        for alarms in [False, True] if metric == "decision" else [False]:
            overall, first, last = (
                front_matrix(groups[k], metric, phase, alarms) for phase in ("", "_forward", "_reverse")
            )
            if not alarms:
                assert set(overall) == set(r["efficient"].split())
            stable = [a for a in overall if a in first and a in last]
            out.append(
                dict(
                    scale=k[0],
                    source=k[1],
                    scope=k[2],
                    metric=metric,
                    quality="recall_and_fpr" if alarms else "exact" if k[1] == "TRODO" else "auroc",
                    pooled_order=" ".join(overall),
                    forward=" ".join(first),
                    reverse=" ".join(last),
                    stable=" ".join(stable),
                    count=len(overall),
                    stable_count=len(stable),
                    agree=int(set(overall) == set(first) == set(last)),
                )
            )
    return out


def main():
    fronts, audit = parentruns()
    verification = load(checked(audit, "verification.json"))
    assert verification["mismatches"] == 0 and verification["fronts"] == sha(fronts / "complete.json")
    _, bench7, _, _, bench3, _ = parents(fronts)
    changeset = changes(fronts)
    dec = lengths(bench7) + lengths(bench3)
    assert len(dec) == 90 and len(changeset) == 80
    assert sum(r["pairs"] for r in dec if r["scope"] == "pooled") == 7200
    dest = Path(sys.argv[1])
    isolation = check()
    assert load(dest.parent / "config.json")["files"][str(OBS)] == sha(OBS)
    write(dest / "single_device.csv", isolation)
    write(dest / "length_effects.csv", dec)
    write(dest / "order_sensitivity.csv", changeset)
    atomic(
        dest / "sensitivity.json",
        dict(
            exploratory=True,
            single_device_snapshot=sha(OBS),
            seed=42,
            reps=2000,
            checked_pairs=7200,
            checked_fronts=68,
            alarm_fronts=12,
            rows=len(dec),
            audit=sha(audit / "complete.json"),
        ),
    )
    print("checked", len(dec), len(changeset))


if __name__ == "__main__":
    main()
