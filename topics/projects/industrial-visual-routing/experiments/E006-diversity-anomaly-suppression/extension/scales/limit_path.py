"""Replay and certify the saturated beta trajectory on held-out normal images."""

import argparse
import base64
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import routes

import certificates as cert


DIR = Path(__file__).resolve().parent
NAME = "normal-scale-limit-path"
NORMAL_TAG = "adaptive-normal-responses"
MODES = ("fixed", "linear")
LEVELS = (0.0, 0.1, 0.25, 0.5, *(float(1 << j) for j in range(31)))
ANCHORS = (
    ("ST", "fixed", 0.0), ("B1", "fixed", 0.1), ("DY", "fixed", 1.0),
    ("B_progress_linear_max_0p2", "linear", 0.2),
    ("B_progress_linear_max_1", "linear", 1.0),
)
ANCHOR_LEVELS = {(mode, level) for _, mode, level in ANCHORS}
K = cert.BUDGET
F32 = cert.F32
LAM = F32(4)
NEIGHBOR, VALID = cert.NEIGHBOR, cert.VALID
CELLS = cert.CELLS


@dataclass(frozen=True)
class Prefix:
    diversity: np.ndarray
    cover: np.ndarray
    saturated_pivots: np.ndarray


@dataclass(frozen=True)
class Rivals:
    steps: np.ndarray
    strict: np.ndarray
    diversity: np.ndarray
    cover: np.ndarray
    anomaly: np.ndarray
    floor: np.ndarray

    def violations(self, schedule):
        score = _priority(self.diversity, self.anomaly, self.cover, schedule[self.steps])
        return _exceeds(score, self.floor, self.strict)


def _priority(diversity, anomaly, cover, coefficient):
    # Match routes.cpp's separately rounded product, subtraction, product, sum.
    return diversity + LAM * cert._remaining(anomaly, cover, coefficient)


def _exceeds(score, floor, strict):
    return (score > floor) | (strict & (score == floor))


def schedule(mode, value, size=K):
    if mode == "fixed":
        return np.full(size, value, dtype=F32)
    if mode == "linear":
        return routes._progress("linear_max", float(value), size)
    raise ValueError(f"unknown beta mode {mode}")


def record_prefix(gram, distance, anomaly, order):
    """Capture the exact CPU FP32 states just before each saturated pick."""
    n = len(anomaly)
    d = distance.copy()
    np.fill_diagonal(d, np.inf)
    diversity = d.min(axis=0)
    cover = np.zeros(n, dtype=F32)
    active = np.ones(n, dtype=bool)
    d_trace = np.zeros((len(order), n), dtype=F32)
    c_trace = np.zeros_like(d_trace)
    pivots = np.empty(len(order), dtype=F32)
    for t, winner in enumerate(order):
        d_trace[t, active] = diversity[active]
        c_trace[t, active] = cover[active]
        score = diversity + LAM * np.where(cover > 0, F32(0), anomaly)
        score[~active] = -np.inf
        if int(score.argmax()) != winner:
            raise ValueError(f"archived selector differs from saturated step {t + 1}")
        pivots[t] = score[winner]
        active[winner] = False
        if t == 0:
            diversity = distance[winner].copy()
        else:
            np.minimum(diversity, distance[winner], out=diversity)
        neighbors = NEIGHBOR[winner, VALID[winner]]
        with np.errstate(under="ignore"):
            contribution = np.maximum(F32(0), gram[winner, neighbors]) * anomaly[winner]
        cover[neighbors] = np.maximum(cover[neighbors], contribution)
    return Prefix(d_trace, c_trace, pivots)


def rival_constraints(anomaly, order, prefix):
    """Discard rivals already below the tie-adjusted floor at beta=0."""
    step = np.arange(len(order))
    picked = np.full(len(anomaly), len(order))
    picked[order] = step
    live_rivals = picked[None, :] > step[:, None]
    strict = np.arange(len(anomaly))[None, :] < order[:, None]
    floor = prefix.saturated_pivots[:, None]
    at_zero = prefix.diversity + LAM * anomaly
    affected = live_rivals & _exceeds(at_zero, floor, strict)
    t, i = np.nonzero(affected)
    if np.any(prefix.cover[t, i] <= 0):
        raise ValueError("an unaffected rival beats the saturated winner")
    return Rivals(t, strict[t, i], prefix.diversity[t, i], prefix.cover[t, i],
                  anomaly[i], prefix.saturated_pivots[t])


def minimum_certificate(rivals, mode, upper, size=K):
    """Find the least finite nonnegative FP32 point satisfying the rival test."""
    if not 0 <= upper <= cert.MAX_BETA:
        raise ValueError("expected a finite nonnegative FP32 upper bound")
    high = int(F32(upper or 0.0).view(np.uint32))
    low = -1

    def value(bits):
        return np.uint32(bits).view(F32)

    def failures(bits):
        return rivals.violations(schedule(mode, value(bits), size))

    if failures(high).any():
        raise ValueError("all-edge coefficient fails the prefix certificate")
    while high - low > 1:
        middle = (high + low) // 2
        if failures(middle).any():
            low = middle
        else:
            high = middle
    if failures(high).any():
        raise AssertionError("certificate fails at the binary-search endpoint")
    if high == 0:
        return 0.0, None, None, None
    failed = failures(high - 1)
    if not failed.any():
        raise AssertionError("adjacent lower FP32 point satisfies the certificate")
    return (float(value(high)), float(value(high - 1)), int(failed.sum()),
            int(rivals.steps[np.argmax(failed)]) + 1)


def difference(order, reference):
    steps = np.flatnonzero(order != reference)
    replaced = len(reference) - np.count_nonzero(np.isin(reference, order, assume_unique=True))
    return dict(same_order=int(len(steps) == 0), same_set=int(replaced == 0),
                different_cells=int(replaced), first_different_step=int(steps[0]) + 1 if len(steps) else None)


def _suffix_level(rows, field):
    """Smallest scanned level after which all scanned levels satisfy a condition."""
    misses = [i for i, row in enumerate(rows) if not row[field]]
    start = misses[-1] + 1 if misses else 0
    return rows[start]["level"] if start < len(rows) else None


def analyze_image(gram, a0, outputs):
    gram, distance, anomaly = routes._image_scores(gram, a0)

    def select(mode, value):
        return routes._trajectory(gram, distance, anomaly, k=K, lam=float(LAM),
                                  beta=schedule(mode, value))[:2]

    cosine = np.zeros(NEIGHBOR.shape, dtype=F32)
    cosine[cert.SOURCES, cert.DIRECTIONS] = gram[cert.SOURCES, cert.TARGETS]
    edges = cert.summarize_image(anomaly, cosine)
    upper = dict(fixed=edges["beta_f32"], linear=edges["linear_f32"])
    if any(upper[mode] is None for mode in MODES):
        raise ValueError("no finite all-edge coefficient to replay the saturated CPU path")
    limit, fixed_pivots = select("fixed", upper["fixed"])
    linear_limit, linear_pivots = select("linear", upper["linear"])
    prefix = record_prefix(gram, distance, anomaly, limit)
    if (not np.array_equal(limit, linear_limit)
            or not np.array_equal(fixed_pivots, prefix.saturated_pivots)
            or not np.array_equal(linear_pivots, prefix.saturated_pivots)):
        raise ValueError("fixed, linear, or independently recorded saturated path differs")

    rivals = rival_constraints(anomaly, limit, prefix)
    bounds, scans, anchors = [], [], []
    orders = {}
    for mode in MODES:
        tight, previous, failed_count, failed_step = minimum_certificate(rivals, mode, upper[mode])
        order, pivots = select(mode, tight)
        if not np.array_equal(order, limit) or np.any(pivots < prefix.saturated_pivots):
            raise ValueError("real selector fails the prefix certificate")
        below = dict.fromkeys(("same_order", "same_set", "different_cells", "first_different_step"))
        if previous is not None:
            below = difference(select(mode, previous)[0], limit)
        rows = []
        for level in LEVELS:
            order = select(mode, level)[0]
            if (mode, level) in ANCHOR_LEVELS:
                orders[mode, level] = order
            comparison = difference(order, limit)
            certified = int(float(F32(level)) >= tight) if mode == "fixed" else int(level >= tight)
            if certified and not comparison["same_order"]:
                raise ValueError("real selector changes above the prefix certificate")
            rows.append(dict(mode=mode, level=level, certified=certified, **comparison))
        bounds.append(dict(mode=mode, all_edge=upper[mode], prefix_bound=tight, previous=previous,
                           previous_failed_pairs=failed_count, previous_failed_step=failed_step,
                           rival_pairs=len(rivals.steps),
                           scanned_order_suffix=_suffix_level(rows, "same_order"),
                           scanned_set_suffix=_suffix_level(rows, "same_set"),
                           **{f"previous_{key}": val for key, val in below.items()}))
        scans.extend(rows)

    for arm, mode, level in ANCHORS:
        gpu = np.asarray(outputs[arm]["selection_order"])
        if (gpu.dtype.kind not in "iu" or gpu.shape != (K,) or len(np.unique(gpu)) != K
                or gpu.min() < 0 or gpu.max() >= CELLS):
            raise ValueError(f"invalid stored GPU anchor {arm}")
        cpu = orders[mode, level] if (mode, level) in orders else select(mode, level)[0]
        anchors.append(dict(arm=arm, mode=mode, level=level, **difference(cpu, gpu)))
    return bounds, scans, anchors, prefix, limit


def trace_receipt(prefix, order, anomaly):
    # Hash each ordered step's D/C pair without retaining the dense arrays.
    checksum = hashlib.sha256()
    for diversity, cover in zip(prefix.diversity, prefix.cover, strict=True):
        checksum.update(diversity.astype("<f4", copy=False).tobytes())
        checksum.update(cover.astype("<f4", copy=False).tobytes())
    return dict(order_i16le=base64.b64encode(order.astype("<i2").tobytes()).decode("ascii"),
                prefix_dc_sha256=checksum.hexdigest(),
                saturated_pivots_sha256=hashlib.sha256(prefix.saturated_pivots.astype("<f4", copy=False)
                                                      .tobytes()).hexdigest(),
                a0_sha256=hashlib.sha256(anomaly.astype("<f4", copy=False).tobytes()).hexdigest())


def worker(job, *, stamp, response, response_stamp):
    import torch
    from safetensors.torch import load_file

    from common6 import cohort, hashfile, keyset, load, require
    from contract6 import bank_source, read_row, unpack
    from features6 import normalize, tensor_hash

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    start = time.process_time()
    ds, cat, receipts = job
    where, bank_meta_sha = bank_source(ds, cat, stamp)
    meta = load(where / "bank.json")
    refs = cohort(ds, "cal")[0][cat]
    require(hashfile(where / "bank.json") == bank_meta_sha and meta["protocol"] == stamp
            and meta["keyset"] == keyset(refs) and meta["sha256"] == hashfile(where / "bank.safetensors")
            and all(not s["gold"] and s["split"] == "dev" and s["official"] == "train" for s in refs)
            and len({s["group_id"] for s in refs}) == len(refs),
            f"invalid reference library {ds}/{cat}")
    tables = defaultdict(list)
    with torch.inference_mode():
        merger = load_file(str(where / "bank.safetensors"), device="cpu")["merger"]
        require(tensor_hash(merger) == meta["tensors"]["merger"]["sha"], "merger digest")
        unit = normalize(merger).reshape(len(refs), CELLS, -1)
        del merger
        for image, receipt in receipts:
            sample = refs[image]
            item = read_row(receipt)
            held_in = refs[:image] + refs[image + 1:]
            require(item["run"] == response and item["experiment"] == response_stamp
                    and item["id"] == sample["id"] and item["image"] == sample["sha256"]
                    and item["excluded"] == image and item["membership"] == keyset(held_in)
                    and item["library"] == meta["sha256"]
                    and all(item[key] == sample[key] for key in ("source", "split", "group_id", "category")),
                    f"reference drift {ds}/{cat}/{image}")
            x = unit[image]
            bank = torch.cat((unit[:image], unit[image + 1:])).reshape(-1, x.shape[1])
            cpu_a0 = (1.0 - (x @ bank.T).amax(dim=1).clamp(-1, 1)).numpy()
            del bank
            a0 = unpack(item["maps"]["a0"])
            require(a0.dtype == F32 and a0.shape == cpu_a0.shape, "archived A0 shape/dtype")
            max_a0_err = float(np.abs(cpu_a0 - a0).max())
            require(max_a0_err < 1e-4, "normal nearest-neighbor replay discrepancy")
            result = analyze_image((x @ x.T).numpy(), a0, item["outputs"])
            bounds, scans, anchors, prefix, order = result
            base = dict(dataset=ds, category=cat, image=image, id=sample["id"])
            tables["bounds"].extend(dict(**base, max_cpu_a0_error=max_a0_err, row_sha256=receipt["sha"],
                                         **row) for row in bounds)
            tables["scan"].extend(dict(**base, **row) for row in scans)
            tables["anchors"].extend(dict(**base, max_cpu_a0_error=max_a0_err, **row)
                                     for row in anchors)
            tables["prefixes"].append(dict(**base, row_sha256=receipt["sha"],
                                          **trace_receipt(prefix, order, a0)))
    return f"{ds}/{cat}", dict(tables), time.process_time() - start


def _summaries(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        for ds, cat in (("ALL", "ALL"), (row["dataset"], "ALL"), (row["dataset"], row["category"])):
            groups[(ds, cat, *(row[field] for field in fields))].append(row)
    for label, group in sorted(groups.items()):
        summary = dict(zip(("dataset", "category", *fields), label, strict=True), images=len(group))
        for key in group[0]:
            if key in (*fields, "dataset", "category", "image", "id", "row_sha256"):
                continue
            values = np.array([row[key] for row in group if row[key] is not None], dtype=np.float64)
            summary[f"{key}_n"] = len(values)
            if key in ("same_order", "same_set", "certified", "previous_same_order", "previous_same_set"):
                summary[f"{key}_count"] = int(values.sum())
            summary[f"{key}_mean"] = float(values.mean()) if len(values) else None
            if key in ("same_order", "same_set", "certified", "previous_same_order", "previous_same_set"):
                continue
            quantiles = np.quantile(values, (.1, .5, .9, 1.)) if len(values) else [None] * 4
            summary.update({f"{key}_{tag}": val for tag, val in zip(("p10", "p50", "p90", "max"), quantiles)})
        yield summary


def run(smoke, workers, verify):
    import torch

    from analysis6 import checked_csv
    from common6 import DS, HERE, R, allocate, cohort, digest, hashfile, keyset, load, put, require, run_dir
    from verification.archived import install

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and 1 <= workers <= 8
            and not (smoke and verify), "CPU runtime, 1–8 workers, and separate smoke or verify")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    start = time.monotonic()
    stamp = install()
    bank_folder, normal_folder = run_dir("banks"), run_dir(NORMAL_TAG)
    normal = load(normal_folder / "accepted.json")
    index = load(normal_folder / "index.json")
    require(normal["phase"] == "normal_loo" and normal["run"] == normal_folder.name
            and normal["index_sha256"] == hashfile(normal_folder / "index.json")
            and normal["images"] == len(index) == 876
            and {arm for arm, _, _ in ANCHORS} <= set(normal["arms"]), "normal archive mismatch")
    refs = {(ds, cat): rows for ds in DS for cat, rows in sorted(cohort(ds, "cal")[0].items())}
    expected = {f"{ds}/{cat}/{i}" for (ds, cat), rows in refs.items() for i in range(len(rows))}
    require(len(refs) == 28 and set(index) == expected, "wrong normal reference population")
    jobs = [(ds, cat, [(i, index[f"{ds}/{cat}/{i}"]) for i in range(1 if smoke else len(rows))])
            for (ds, cat), rows in refs.items()]
    if smoke:
        jobs = [next(job for job in jobs if job[0] == ds) for ds in DS]

    files = (
        "extension/scales/limit_path.py", "extension/scales/test_limit_path.py",
        "extension/scales/PATH.md", "extension/scales/certificates.py", "extension/scales/probe.py",
        "extension/adaptive/response_plan.py", "verification/archived.py",
        "routes.cpp", "routes.py", "penalty6.py", "contract6.py", "features6.py", "runtime.sh",
    )
    code = {name: hashfile(HERE / name) for name in files}
    kernel_tag = hashlib.sha256((HERE / "routes.cpp").read_bytes()
                               + " ".join(routes.KERNEL_FLAGS).encode()).hexdigest()[:20]
    kernel = R / "route_tmp" / f"routes-{kernel_tag}.so"
    # The prior probe has already built this kernel. Never rebuild in smoke or verify.
    if not smoke and not verify and not kernel.is_file():
        require(routes.prepare_kernel() == kernel, "selector cache path drift")
    require(kernel.is_file(), "expected the compiled frozen selector from probe.py")
    provenance_paths = (bank_folder / "accepted.json", normal_folder / "accepted.json")
    receipts = {str(path): hashfile(path) for path in provenance_paths}
    design = dict(archive=stamp, references={f"{ds}/{cat}": keyset(q) for (ds, cat), q in refs.items()},
                  receipts=receipts, index=normal["index_sha256"], code=code, kernel=hashfile(kernel),
                  budget=K, lam=float(LAM), levels=list(LEVELS), threads=1,
                  numpy=np.__version__, torch=str(torch.__version__))
    folder = None
    if not smoke:
        parents = [bank_folder.name, normal_folder.name]
        folder = run_dir(NAME) if verify else allocate(NAME, parents, design=design)
        meta = load(folder / "config.json")
        require(meta["scope"]["design"] == design and meta["parents"] == parents, "changed run design")
        if verify:
            load(folder / "accepted.json")

    rows = defaultdict(list)
    cpu = 0.0
    execute = partial(worker, stamp=stamp, response=normal_folder.name, response_stamp=normal["stamp"])
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        for family, tables, seconds in pool.map(execute, jobs, chunksize=1):
            for kind, part in tables.items():
                rows[kind].extend(part)
            cpu += seconds
            print("product", family, len(tables["bounds"]) // len(MODES), round(seconds, 2), flush=True)
    n = len(DS) if smoke else 876
    require(len(rows["bounds"]) == n * len(MODES) and len(rows["anchors"]) == n * len(ANCHORS)
            and len(rows["scan"]) == n * len(LEVELS) * len(MODES)
            and len(rows["prefixes"]) == n
            and all(hashfile(HERE / name) == sha for name, sha in code.items())
            and all(hashfile(path) == sha for path, sha in receipts.items())
            and hashfile(normal_folder / "index.json") == design["index"]
            and hashfile(kernel) == design["kernel"], "incomplete or changed data")
    if smoke:
        for row in rows["bounds"]:
            print("smoke", row, flush=True)
    else:
        names = {"bounds": ("mode",), "scan": ("mode", "level"),
                 "anchors": ("arm", "mode", "level")}
        raw = {key: checked_csv(folder / (key + ".csv"), rows[key], verify)
               for key in (*names, "prefixes")}
        public = {key: checked_csv(DIR / "results" / f"limit_path_{key}.csv",
                                   list(_summaries(rows[key], fields)), verify)
                  for key, fields in names.items()}
        record = dict(design=design, images=n, raw=raw, public=public)
        record["evidence_sha256"] = digest(record)
        acceptance = folder / "accepted.json"
        if not verify and not acceptance.exists():
            put(acceptance, dict(**record, sealed=time.time()))
        require({k: v for k, v in load(acceptance).items() if k != "sealed"} == record,
                "limit path evidence changed")
        print("verified" if verify else "accepted", folder.name, record["evidence_sha256"], flush=True)
    print(f"{time.monotonic() - start:.2f}s wall, {cpu:.2f}s worker CPU", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    run(options.smoke, options.workers, options.verify)
