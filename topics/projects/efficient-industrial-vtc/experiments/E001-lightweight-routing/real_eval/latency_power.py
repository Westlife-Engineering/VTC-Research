"""Design-only planning simulations for the Real-IAD E001 natural generation E2E gate."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ivt.spec import put, read, sha
from real_eval.stimuli import Cohort
from real_eval.time_export import TARGETS
from real_eval.timescore import BOOTSTRAPS, paired_runs, read_run

SEED = 421025
PER_CLASS = (2, 4, 8, 16, 32, 64, 128)
OUTER = 256
SCENARIOS = (("empirical", None), ("boundary", .90), ("margin", .85), ("parity", 1.0))


def profile(paired, *, expected_classes=24):
    """Use exactly the two observed objects per category; never resample individual requests."""
    strata = defaultdict(set)
    keys, times = [], []
    directions = defaultdict(set)
    for left, right in paired:
        parts = ("category", "group", "id", "direction")
        ident = tuple(left[k] for k in parts)
        category, obj, qid, direction = ident
        if ident != tuple(right[k] for k in parts) or direction in directions[(category, obj, qid)]:
            raise ValueError("Mismatched or duplicate object-direction pair")
        directions[category, obj, qid].add(direction)
        strata[category].add(obj)
        keys.append((category, obj))
        times.append([left["e2e"], right["e2e"]])
    if (len(strata) != expected_classes or any(len(g) != 2 for g in strata.values())
            or any(ds != {"forward", "reverse"} for ds in directions.values())
            or len({obj for _, obj in keys}) != 2 * expected_classes
            or len({q for _, _, q in directions}) != len(directions)):
        raise ValueError("Require two distinct objects per category and both directions per question")
    lookup = {key: i for i, key in enumerate(sorted(set(keys)))}
    values = np.array(times, dtype=np.float64)
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise ValueError("Invalid paired latency")
    mapping = np.array([lookup[k] for k in keys], dtype=np.int32)
    profiles = []
    for column in values.T:
        order = np.argsort(column, kind="stable")
        profiles.append((column[order], mapping[order]))
    return profiles


def weighted_quantiles(values, membership, weights):
    """Equivalent to linear np.quantile on a multiset of all requests of the sampled pieces."""
    ordered = np.take(weights, membership, axis=1)
    cumulative = np.cumsum(ordered, axis=1, dtype=np.int32)
    n = cumulative[:, -1]
    if np.any(n <= 0):
        raise ValueError("Empty bootstrap sample")
    output = []
    for probability in (.50, .95):
        x = (n - 1) * probability
        floor = x.astype(np.int32)
        left = np.sum(cumulative <= floor[:, None], axis=1)
        right = np.sum(cumulative <= np.ceil(x).astype(np.int32)[:, None], axis=1)
        output.append(values[left] + (x - floor) * (values[right] - values[left]))
    return np.column_stack(output)


def ratios(profiles, weights):
    full, candidate = [weighted_quantiles(values, groups, weights) for values, groups in profiles]
    return candidate / full


def trials(profiles, n, *, categories=24, outer=OUTER, inner=BOOTSTRAPS):
    """With two empirical objects, category multiplicities are exactly binomial."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, n]))
    data = np.empty((outer, 3, 2))
    lower_speedup = np.empty(outer)
    for j in range(outer):
        weights = np.empty((inner + 1, 2 * categories), dtype=np.int32)
        weights[0, ::2] = rng.binomial(n, .5, size=categories)
        weights[1:, ::2] = rng.binomial(n, weights[0, ::2] / n, size=(inner, categories))
        weights[:, 1::2] = n - weights[:, ::2]
        values = ratios(profiles, weights)
        data[j, 0] = values[0]
        data[j, 1:] = np.quantile(values[1:], [.025, .975], axis=0)
        lower_speedup[j] = np.quantile(1. / values[1:, 0], .025)
    return data, lower_speedup


def evaluate(trial, original, factor, *, target=None):
    """Scale the whole candidate latency distribution together in each scenario."""
    points, lower_speedup = trial
    point, lo, hi = (points[:, i] for i in range(3))
    truth = original * factor
    if target is not None:
        if factor != target / original[0]:
            raise ValueError("Scenario scale differs from the intended population P50")
        truth[0] = target
    # With discrete resampling there are real ties.  The boundary experiment
    # maps the pilot median ratio to exactly .90; multiplication after division
    # can introduce an extra ulp.  Compare in the original coordinates there.
    usable = (hi > lo)
    coverage = usable & (lo <= original) & (original <= hi)
    cutoff = original[0] if target == .90 else .90 / factor
    p50 = usable[:, 0] & (point[:, 0] <= cutoff) & (lower_speedup > factor)
    p95 = usable[:, 1] & (hi[:, 1] <= 1.05 / factor)
    joint = p50 & p95
    # A Wilson interval measures simulation error only.
    p, count, z = float(np.mean(joint)), len(joint), 1.959963984540054
    denom = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denom
    radius = z * np.sqrt(p * (1 - p) / count + (z / (2 * count)) ** 2) / denom
    return dict(population_p50_ratio=truth[0], population_p95_ratio=truth[1],
                p50_coverage=coverage[:, 0].mean(), p95_coverage=coverage[:, 1].mean(),
                p50_nondegenerate=usable[:, 0].mean(), p95_nondegenerate=usable[:, 1].mean(),
                p50_pass=p50.mean(), p95_pass=p95.mean(), timing_pass=p,
                timing_mc_lo=max(0., center - radius), timing_mc_hi=min(1., center + radius),
                timing_ref80=p >= .80)


def observations(group, cohort):
    runs = []
    for pair in group["pairs"]:
        for arm in ("full", "candidate"):
            path = Path(pair[arm])
            stages = [x for x in read_run(path, cohort) if x.fixed == 0]
            expected = ("main", 672, group["candidate"], "last", "wall", pair["shard"], 0, pair["direction"], arm)
            if len(stages) != 1 or stages[0].key != expected or list(stages[0].gpu) != pair["gpu"]:
                raise ValueError("Wrong experiment, sample, direction, card or endpoint")
            if not stages[0].exit_sha256 or stages[0].exit_sha256 != pair.get(arm + "_exit_sha256"):
                raise ValueError("Timing launcher receipt differs from the frozen summary")
            runs.append(stages[0])
    checked, errors = paired_runs(runs)
    if errors or len(checked) != 8:
        raise ValueError("Require all eight adjacent direction pairs")
    output = [record for pair in checked.values() for record in pair.observations]
    if len(output) != 284:
        raise ValueError("Expected 142 natural requests in both directions")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or sha(args.summary) != args.sha256:
        parser.error("new output and frozen summary required")
    data, cohort = read(args.summary), Cohort()
    if data["design_sha256"] != cohort.sha or data["issues"]:
        parser.error("expected clean development timing evidence")
    groups = [r for r in data["pair_groups"] if (r["scope"], r["edge"], r["projection"], r["suite"], r["fixed"])
              == ("main", 672, "last", "wall", 0) and r["candidate"] in TARGETS]
    if (len(groups) != len(TARGETS) or set(r["candidate"] for r in groups) != set(TARGETS)
            or any(not r["complete"] for r in groups)):
        parser.error("missing or duplicate comparison")
    rows = []
    for group in sorted(groups, key=lambda g: g["candidate"]):
        profiles = profile(observations(group, cohort))
        original = ratios(profiles, np.ones((1, 48), dtype=np.int32))[0]
        claim = group["subsets"]["both"]["all"]["e2e"]
        if not np.allclose(original, [claim["p50_ratio"], claim["p95_ratio"]], rtol=1.e-12, atol=0.):
            raise ValueError("raw pilot ratios differ from the frozen summary")
        for n in PER_CLASS:
            draws = trials(profiles, n)
            for case, target in SCENARIOS:
                factor = 1. if target is None else target / original[0]
                rows.append(dict(arm=group["candidate"], scenario=case, per_class=n, objects=24 * n,
                                 rescale=factor, **evaluate(draws, original, factor, target=target)))
        print(group["candidate"], original, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp) / "latency"
        root.mkdir()
        with (root / "planning.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        put(root / "summary.json", dict(
            schema="vtc-real-timing-planning-v1", provenance="estimate",
            design_sha256=cohort.sha, source=args.sha256, algorithm=sha(Path(__file__)),
            pilot_objects=48, classes=24, outer=OUTER, inner=BOOTSTRAPS, seed=SEED, rows=len(rows),
            file_sha256=sha(root / "planning.csv"), formal_size="undetermined"))
        root.rename(args.output)


if __name__ == "__main__":
    main()
