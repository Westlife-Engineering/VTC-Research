"""Certificates on archived E006 A0 maps and directed local cosines."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import partial
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from penalty6 import BUDGET, CELLS, F32, NEIGHBOR, VALID


DIR = Path(__file__).resolve().parent
NAME = "scales-certificates"
MAX_BETA = float(np.finfo(F32).max)
FIRST_PROGRESS = np.float64(1) / (BUDGET - 1)
SOURCES, DIRECTIONS = np.nonzero(VALID)
TARGETS = NEIGHBOR[SOURCES, DIRECTIONS]
LEVELS = (0, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
BOUND_FIELDS = (
    "beta_ideal_boundary", "linear_ideal_boundary", "beta_f32", "linear_f32",
    "lambda_strict_upper",
)


def _upper_f32(value):
    """Round upward on the finite FP32 grid, capping before the edge check."""
    value = min(value, MAX_BETA)
    beta = F32(value)
    return np.nextafter(beta, F32(np.inf)) if float(beta) < value else beta


def _remaining(target, cover, beta):
    # The archival C++ kernel rounds the multiplication before subtraction.
    with np.errstate(over="ignore", under="ignore"):
        deduction = F32(beta) * cover
        return np.maximum(F32(0), target - deduction)


def _linear_first(terminal):
    # Keep the frozen order of operations: FP64 progress, then FP32 coefficient.
    return F32(float(terminal) * FIRST_PROGRESS)


def _certificate(target, cover, start, coefficient):
    """Return a finite sufficient value and the preceding FP32 grid point's misses."""
    candidate = _upper_f32(start)
    if _remaining(target, cover, coefficient(candidate)).any():
        # Check one higher coefficient. This also handles float64 division rounding.
        if candidate < MAX_BETA:
            candidate = np.nextafter(candidate, F32(np.inf))
        if _remaining(target, cover, coefficient(candidate)).any():
            if candidate != MAX_BETA:
                raise ArithmeticError("conservative coefficient failed the full edge check")
            return None, None
    previous = np.nextafter(candidate, F32(0))
    misses = np.count_nonzero(_remaining(target, cover, coefficient(previous)))
    return float(candidate), int(misses)


def _lambda_bound(anomaly):
    # Sorting by A alone is sufficient because only the set is certified.
    last = len(anomaly) - BUDGET
    partitioned = np.partition(anomaly, (last - 1, last))
    gap = Fraction(float(partitioned[last])) - Fraction(float(partitioned[last - 1]))
    if gap == 0:
        return 0.0, None
    boundary = Fraction(2) / gap
    upper = float(boundary)
    if Fraction(upper) < boundary:
        upper = math.nextafter(upper, math.inf)
    return float(gap), upper


def summarize_image(anomaly, cosine):
    """Measure one image, with distinct ideal-real and FP32 saturation thresholds."""
    if (anomaly.shape != (CELLS,) or anomaly.dtype != F32
            or not np.isfinite(anomaly).all() or ((anomaly < 0) | (anomaly > 2)).any()):
        raise ValueError("expected the original finite FP32 A0 vector in [0, 2]")
    if (cosine.shape != NEIGHBOR.shape or cosine.dtype != F32
            or not np.isfinite(cosine).all() or np.abs(cosine).max() > 1.0001
            or np.any(cosine[~VALID] != 0)):
        raise ValueError("expected the archived FP32 eight-neighbor cosines")

    similarity = np.maximum(cosine[SOURCES, DIRECTIONS], F32(0))
    source, target = anomaly[SOURCES], anomaly[TARGETS]
    ideal_cover = source.astype(np.float64) * similarity
    ideal = ideal_cover > 0
    ideal_bound = 0.0
    witness_source = witness_target = None
    if ideal.any():
        valid_indexes = np.flatnonzero(ideal)
        ratios = target[ideal] / ideal_cover[ideal]
        witness = valid_indexes[int(ratios.argmax())]
        witness_source, witness_target = int(SOURCES[witness]), int(TARGETS[witness])
        ideal_bound = float(ratios.max())

    with np.errstate(under="ignore"):
        covers = source * similarity
    positive = covers > 0
    c, a = covers[positive], target[positive]
    fp32_ratio = float(np.max(a.astype(np.float64) / c, initial=0))
    beta, beta_misses = _certificate(a, c, fp32_ratio, F32)
    if beta is None:
        linear = linear_misses = None
    else:
        # Round the first-step requirement before scaling. With subnormal
        # coefficients, scaling the real ratio can round the first step to zero.
        linear, linear_misses = _certificate(a, c, beta * (BUDGET - 1), _linear_first)
    gap, limit = _lambda_bound(anomaly)
    return dict(ideal_positive_edges=int(ideal.sum()), fp32_positive_edges=int(positive.sum()),
                cover_underflow_edges=int(np.count_nonzero(ideal & ~positive)),
                beta_ideal_boundary=ideal_bound,
                linear_ideal_boundary=ideal_bound * (BUDGET - 1),
                ideal_witness_source=witness_source, ideal_witness_target=witness_target,
                beta_f32=beta, beta_previous_f32_edge_misses=beta_misses,
                linear_f32=linear, linear_previous_f32_edge_misses=linear_misses,
                an_gap=gap, lambda_strict_upper=limit)


def _read_chunk(tasks, *, stamp):
    from common6 import require
    from contract6 import read_row, unpack, unpack_edges

    start = time.process_time()
    rows = []
    for tag, sample, receipt in tasks:
        record = read_row(receipt)
        phase = "dev" if tag == "dev" else tag.split("-", 1)[0]
        phases = ("dev", "smoke") if phase == "dev" else (phase,)
        require(record["phase"] in phases and record["stamp"] == stamp
                and record["image"] == sample["sha256"]
                and all(record[k] == sample[k]
                        for k in ("source", "split", "id", "category", "group_id")),
                f"certificate input identity: {tag}/{sample['id']}")
        stats = summarize_image(unpack(record["signals"]["a0"]),
                                unpack_edges(record["neighbor_cosines"]))
        gold, micro = int(sample["gold"]), int(bool(sample.get("micro")))
        require(gold in (0, 1) and micro <= gold, "invalid certificate reporting labels")
        rows.append(dict(dataset=sample["source"], phase=phase, source_phase=record["phase"],
                         category=sample["category"], id=sample["id"], group_id=sample["group_id"],
                         gold=gold, micro=micro, row_sha256=receipt["sha"], **stats))
    return rows, time.process_time() - start


def _groups(rows):
    groups = defaultdict(list)
    for row in rows:
        ds, phase, category = (row[key] for key in ("dataset", "phase", "category"))
        pop = "defect" if row["gold"] else "normal"
        for key in (("all", "all", "all"), (ds, "all", "all"),
                    (ds, phase, "all"), (ds, phase, category)):
            groups[(*key, "all")].append(row)
            groups[(*key, pop)].append(row)
            if row["micro"]:
                groups[(*key, "micro")].append(row)
    return sorted(groups.items())


def _level_count(values, field, level):
    if field == "lambda_strict_upper":
        return int(np.count_nonzero(values < level))
    if field == "linear_f32":
        # The input value is the FP64 terminal multiplier before schedule rounding.
        return int(np.count_nonzero(values <= level))
    return int(np.count_nonzero(values <= float(F32(level))))


def summarize_groups(rows):
    summaries, coverage = [], []
    for key, group in _groups(rows):
        identity = dict(zip(("dataset", "phase", "category", "population"), key))
        count = len(group)
        summary = dict(**identity, images=count,
                       fp32_no_positive_cover=sum(r["fp32_positive_edges"] == 0 for r in group),
                       underflow_images=sum(r["cover_underflow_edges"] > 0 for r in group),
                       underflow_edges=sum(r["cover_underflow_edges"] for r in group),
                       an_ties=sum(r["an_gap"] == 0 for r in group))
        for field in BOUND_FIELDS:
            values = np.asarray([r[field] for r in group if r[field] is not None], dtype=np.float64)
            quantiles = (np.quantile(values, [.5, .9, .95, .99, 1.], method="higher")
                         if len(values) else [None] * 5)
            summary[f"{field}_finite"] = len(values)
            for stat, value in zip(("p50", "p90", "p95", "p99", "max"), quantiles):
                summary[f"{field}_{stat}"] = None if value is None else float(value)
            if field in ("beta_f32", "linear_f32", "lambda_strict_upper"):
                for level in LEVELS:
                    passed = _level_count(values, field, level)
                    coverage.append(dict(**identity, bound=field, level=level, images=count,
                                         certified=passed, fraction=passed / count))
        summaries.append(summary)
    return summaries, coverage


def _prepare(stamp):
    from common6 import DS, cohort, hashfile, keyset, load, require, run_dir
    from stage6 import read_index

    parents, inputs, tasks = [], {}, []
    partitions = (("dev", "dev", "KSDD2"), *((f"{phase}-{ds}", phase, ds)
                  for phase in ("cal", "test") for ds in DS))
    for tag, phase, ds in partitions:
        index = read_index(tag, stamp)
        folder = run_dir(tag)
        acceptance = load(folder / "accepted.json")
        samples = cohort(ds, phase)[1]
        order = keyset(samples)
        ids = {sample["id"] for sample in samples}
        require(len(samples) == len(ids) == len(index) == acceptance["images"]
                and ids == set(index) and acceptance["order"] == order
                and acceptance["phase"] == phase and acceptance["datasets"] == [ds],
                f"wrong archived cohort {tag}")
        parents.append(folder.name)
        inputs[tag] = dict(run=folder.name, acceptance=hashfile(folder / "accepted.json"),
                           index=acceptance["index_sha256"], order=order, images=len(samples))
        tasks.extend((tag, sample, index[sample["id"]]) for sample in samples)
    require(len(tasks) == 17030 and len({(tag, s["id"]) for tag, s, _ in tasks}) == len(tasks),
            "expected all 17,030 archived image instances")
    return parents, inputs, tasks


def run(workers, verify):
    from analysis6 import checked_csv
    from common6 import HERE, allocate, digest, hashfile, load, put, require, run_dir
    from verification.archived import install

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and 2 <= workers <= 6,
            "use runtime.sh and 2–6 CPU workers")
    start = time.monotonic()
    stamp = install()
    parents, inputs, tasks = _prepare(stamp)
    paths = (DIR / "certificates.py", DIR / "test_certificates.py", DIR / "CERTIFICATES.md",
             *(HERE / name for name in ("routes.cpp", "routes.py", "penalty6.py",
                                        "stage6.py", "contract6.py", "verification/archived.py")))
    sources = {str(path.relative_to(HERE)): hashfile(path) for path in paths}
    design = dict(stamp=stamp, inputs=inputs, sources=sources, budget=BUDGET,
                  levels=list(LEVELS), numpy=np.__version__)
    folder = run_dir(NAME) if verify else allocate(NAME, parents, design=design)
    meta = load(folder / "config.json")
    require(meta["scope"]["design"] == design and meta["parents"] == parents, "changed run design")
    if verify:
        saved = load(folder / "accepted.json")
    chunks = [tasks[i:i + 48] for i in range(0, len(tasks), 48)]
    rows = []
    cpu = 0.0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        for result, seconds in pool.map(partial(_read_chunk, stamp=stamp), chunks, chunksize=1):
            rows.extend(result)
            cpu += seconds
    require(len(rows) == 17030 and sum(row["source_phase"] == "smoke" for row in rows) == 16
            and all(hashfile(HERE / name) == expected for name, expected in sources.items())
            and all(hashfile(run_dir(tag) / "accepted.json") == v["acceptance"]
                    for tag, v in inputs.items()), "incomplete replay or changed inputs")

    summaries, coverage = summarize_groups(rows)
    artifacts = {
        "rows": checked_csv(folder / "rows.csv", rows, verify),
        "certificates": checked_csv(DIR / "results/certificates.csv", summaries, verify),
        "certificate_levels": checked_csv(DIR / "results/certificate_levels.csv", coverage, verify),
    }
    record = dict(design=design, artifacts=artifacts, images=len(rows),
                  evidence_sha256=digest(dict(design=design, artifacts=artifacts)))
    acceptance = folder / "accepted.json"
    if not verify and not acceptance.exists():
        put(acceptance, dict(**record, sealed=time.time()))
    accepted = saved if verify else load(acceptance)
    require({key: value for key, value in accepted.items() if key != "sealed"} == record,
            "certificate evidence mismatch")
    print("verified" if verify else "accepted", folder.name, record["evidence_sha256"],
          f"{len(rows)} images, {time.monotonic() - start:.2f}s wall, {cpu:.2f}s worker CPU",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(2, 7), default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.workers, args.verify)
