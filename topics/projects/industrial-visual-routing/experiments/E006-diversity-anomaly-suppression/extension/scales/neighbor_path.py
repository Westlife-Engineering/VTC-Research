"""Scan full leave-one-image-out A1 and D1 neighbor paths on frozen normal features."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file

from analysis6 import checked_csv
from common6 import DS, R, allocate, cohort, digest, hashfile, keyset, load, put, require, run_dir
from contract6 import bank_source, read_row, unpack
from features6 import normalize, tensor_hash
import geometry
import prefix_means
from limit_path import difference
import routes
from verification.archived import install


DIR = Path(__file__).resolve().parent
NAME = "normal-neighbor-path"
NORMAL = "adaptive-normal-responses"
GEOMETRY = "normal-scale-geometry"
FIXED = (1, 5, 10, 32, 128, 512, 1024, 2048, 4096, 8192, 16384)
FRACTIONS = ((1, 4), (1, 2), (3, 4), (7, 8), (15, 16))
CELLS, BUDGET, F32 = routes.CELLS, routes.BUDGET, routes.F32
D1_IMAGES = 4
SUM_BLOCK = 64
A0_TOLERANCE = 1e-4
ANCHORS = {("ST", 0): "ST", ("D1", 5): "D1_neighbors_5", ("D1", 10): "D1_neighbors_10"}
SOURCE = (
    "neighbor_path.py", "test_neighbor_path.py", "NEIGHBORS.md", "geometry.py", "probe.py",
    "prefix_means.py", "neighbor_sum.cpp",
    "limit_path.py", "../../routes.py", "../../routes.cpp", "../../features6.py",
    "../../common6.py", "../../contract6.py", "../../analysis6.py", "../../runtime.sh",
    "../../verification/archived.py",
)


def levels(width):
    if width < 1:
        raise ValueError("the leave-one-out bank must contain at least one row")
    counts = (*FIXED, *(width * p // q for p, q in FRACTIONS), width - 1, width)
    return tuple(sorted({k for k in counts if 1 <= k <= width}))


def ordered_centers(bank, indices, counts, block=SUM_BLOCK):
    """Save FP32 prefix means, gathering one query's neighbors in small blocks."""
    centers = {k: np.empty((len(indices), bank.shape[1]), dtype=F32) for k in counts}
    for cell, order in enumerate(indices):
        total = np.zeros(bank.shape[1], dtype=F32)
        start = 0
        for count in counts:
            while start < count:
                end = min(start + block, count)
                part = bank[order[start:end]]
                np.add(total, part[0], out=part[0])
                np.add.accumulate(part, axis=0, out=part)
                total = part[-1]
                start = end
            np.divide(total, F32(count), out=centers[count][cell])
    return centers


def residual_path(x, center):
    residual = x - center
    norms = torch.linalg.vector_norm(residual, dim=1, keepdim=True)
    fallback = norms < routes.EPS
    direction = torch.where(fallback, x, residual / norms.clamp_min(routes.EPS))
    return F32(1) - (direction @ direction.T).numpy(), int(fallback.sum().item())


def _order_hash(order):
    return hashlib.sha256(np.ascontiguousarray(order, dtype="<i8")).hexdigest()


def _changes(order, reference, prefix):
    pair = difference(order, reference) if reference is not None else {
        "same_order": None, "same_set": None, "different_cells": None, "first_different_step": None,
    }
    return {f"{prefix}_{key}": value for key, value in pair.items()}


def trace_path(orders, st):
    """Compare positions on one per-image, per-family path."""
    last_k, prior = None, None
    final = orders[max(orders)]
    for k, order in orders.items():
        yield dict(neighbors=k, previous_k=last_k, order_sha256=_order_hash(order),
                   **_changes(order, prior, "previous"), **_changes(order, final, "endpoint"),
                   **_changes(order, st, "st"))
        last_k, prior = k, order


def _replaced(archive_fraction, size):
    return int(round(float(archive_fraction) * size))


def geometry_compatibility(paths, st, an, archived):
    """Compare only quantities present in the archived geometry trajectory CSV."""
    for family, old_axis, old_levels in (
        ("A1", "A1", geometry.NEIGHBORS), ("D1", "D1_wide", geometry.WIDE),
    ):
        if family not in paths:
            continue
        orders = paths[family]
        for j, k in enumerate(old_levels):
            if k not in orders:
                continue
            order = orders[k]
            old = archived[old_axis, k]
            row = dict(family=family, neighbors=k, previous_cells_delta=None, first_step_delta=None)
            for key, field, reference, size in (
                ("st_cells_delta", "changed_base", st, BUDGET),
                ("an_cells_delta", "changed_top", an, BUDGET),
                ("st32_cells_delta", "changed32", st, 32),
                ("st64_cells_delta", "changed64", st, 64),
            ):
                new = difference(order[:size], reference[:size])["different_cells"]
                row[key] = new - _replaced(old[field], size)
            if j > 0 and old_levels[j - 1] in orders:
                delta = difference(order, orders[old_levels[j - 1]])
                first = delta["first_different_step"] or BUDGET + 1
                row["previous_cells_delta"] = delta["different_cells"] - _replaced(old["changed_prior"], BUDGET)
                row["first_step_delta"] = first - int(float(old["first_change"]))
            row["all_metrics_match"] = int(all(v in (None, 0) for key, v in row.items() if key.endswith("_delta")))
            yield row


@torch.inference_mode()
def scan_image(x, bank, gpu_a0, d1, outputs, archived):
    """Use one 2-D query–bank GEMM and stable sort with the geometry probe's arithmetic."""
    gram, distance, a0 = routes._image_scores(x @ x.T, gpu_a0)
    width = len(bank)
    counts = levels(width)
    distances = (x @ bank.T).clamp_(-1, 1).neg_().add_(1)
    values, indices = torch.sort(distances, dim=1, stable=True)
    del distances
    a0_error = float(np.max(np.abs(values[:, 0].numpy() - a0)))
    require(a0_error < A0_TOLERANCE, "CPU nearest-neighbor distance differs from GPU A0")
    sorted_a0 = np.sort(a0, kind="stable")
    st = routes._trajectory(gram, distance, a0, k=BUDGET)[0]
    an = routes._stable_top(a0, BUDGET)
    paths = {"A1": {}}
    fallbacks = {}
    for k in counts:
        # The earlier geometry path used torch.mean on the sorted FP32 prefix.
        raw = values[:, :k].mean(dim=1).numpy()
        scaled, fallback = routes._rank_scale(raw, sorted_a0, a0)
        paths["A1"][k] = routes._trajectory(gram, distance, scaled, k=BUDGET)[0]
        fallbacks["A1", k] = dict(rank_scale_fallback=fallback, rank_scale_fallback_steps=None,
                                  small_residual_fallback_cells=None)
    del values

    global_rows = []
    if d1:
        centers = prefix_means.accelerated(bank.numpy(), indices.numpy(), counts, ordered_centers)
        d1_orders = paths["D1"] = {}
        for k in counts:
            center = centers.pop(k)
            residual, cells = residual_path(x, torch.from_numpy(center))
            order, _, steps, _ = routes._trajectory(gram, distance, a0, k=BUDGET, residual=residual)
            d1_orders[k] = order
            fallbacks["D1", k] = dict(rank_scale_fallback=None, rank_scale_fallback_steps=steps,
                                      small_residual_fallback_cells=cells)
        # The last loop iteration is N, so its residual and ordered center remain available.
        global_center = bank.mean(dim=0)
        global_residual, global_cells = residual_path(x, global_center)
        global_order, _, global_steps, _ = routes._trajectory(
            gram, distance, a0, k=BUDGET, residual=global_residual,
        )
        center_gap = center.astype(np.float64) - global_center.numpy().astype(np.float64)
        global_rows.append(dict(
            family="D1", neighbors=width,
            max_abs_mean_delta=float(np.abs(center_gap).max()),
            rms_mean_delta=float(np.sqrt(np.square(center_gap).mean())),
            max_abs_residual_distance_delta=float(np.abs(residual - global_residual).max()),
            ordered_center_sha256=tensor_hash(torch.from_numpy(center)),
            global_center_sha256=tensor_hash(global_center),
            global_rank_scale_fallback_steps=global_steps, global_small_residual_fallback_cells=global_cells,
            **_changes(d1_orders[width], global_order, "global"),
        ))

    scan = [
        dict(family=family, **row, **fallbacks[family, row["neighbors"]])
        for family, orders in paths.items() for row in trace_path(orders, st)
    ]
    anchors = []
    for (family, k), arm in ANCHORS.items():
        if family == "ST":
            order = st
        elif family in paths and k in paths[family]:
            order = paths[family][k]
        else:
            continue
        gpu = np.asarray(outputs[arm]["selection_order"], dtype=np.int64)
        require(gpu.shape == (BUDGET,) and len(np.unique(gpu)) == BUDGET
                and gpu.min() >= 0 and gpu.max() < CELLS, "invalid archived GPU selection")
        anchors.append(dict(family=family, neighbors=k or None, arm=arm, max_cpu_a0_error=a0_error,
                            **difference(order, gpu)))
    compatibility = list(geometry_compatibility(paths, st, an, archived))
    return dict(scan=scan, global_mean=global_rows, anchors=anchors, geometry=compatibility)


def archived_metrics(path):
    rows = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["axis"] not in ("A1", "D1_wide"):
                continue
            image = (row["dataset"], row["category"], int(row["image"]))
            key = (row["axis"], int(row["value"]))
            require(key not in rows[image], "duplicate normal-scale-geometry row")
            rows[image][key] = row
    return dict(rows)


@torch.inference_mode()
def worker(job, *, stamp, normal):
    ds, product, refs, selected = job
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    start = time.process_time()
    folder, meta_sha = bank_source(ds, product, stamp)
    meta_path, bank_path = folder / "bank.json", folder / "bank.safetensors"
    meta = load(meta_path)
    require(hashfile(meta_path) == meta_sha and meta["protocol"] == stamp
            and meta["keyset"] == keyset(refs) and hashfile(bank_path) == meta["sha256"]
            and len({r["group_id"] for r in refs}) == len(refs)
            and all(not r["gold"] and r["official"] == "train" for r in refs), "normal bank identity")
    raw = load_file(str(bank_path), device="cpu")["merger"]
    require(tensor_hash(raw) == meta["tensors"]["merger"]["sha"], "merger hash")
    unit = normalize(raw).view(len(refs), CELLS, -1)
    del raw
    width = (len(refs) - 1) * CELLS
    bank = unit.new_empty((width, unit.shape[-1]))
    results = defaultdict(list)
    for i, receipt, previous in selected:
        ref, row = refs[i], read_row(receipt)
        require(row["run"] == normal["run"] and row["experiment"] == normal["stamp"]
                and row["excluded"] == i and row["library"] == meta["sha256"]
                and row["image"] == ref["sha256"] and row["membership"] == keyset(refs[:i] + refs[i + 1:])
                and all(row[k] == ref[k] for k in ("source", "split", "category", "id", "group_id")),
                "normal response identity")
        torch.cat((unit[:i], unit[i + 1:]), out=bank.view(len(refs) - 1, CELLS, -1))
        a0 = unpack(row["maps"]["a0"])
        require(a0.dtype == F32, "expected archived GPU FP32 A0")
        for name, part in scan_image(unit[i], bank, a0, i < D1_IMAGES, row["outputs"], previous).items():
            for entry in part:
                scope = "first_4_per_product" if entry["family"] == "D1" else "all_normal_images"
                results[name].append(dict(dataset=ds, category=product, image=i, id=ref["id"],
                                          row_sha256=receipt["sha"], sample=scope, n_bank=width, **entry))
    return f"{ds}/{product}", dict(results), time.process_time() - start


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        for category in ("ALL", row["category"]):
            key = (row["dataset"], category, *(row[k] for k in keys))
            groups[key].append(row)
    ignored = {"dataset", "category", "image", "id", "row_sha256", *keys}
    for key, group in groups.items():
        summary = dict(zip(("dataset", "category", *keys), key, strict=True), images=len(group))
        for field in group[0]:
            if field in ignored or field.endswith("_sha256"):
                continue
            values = np.asarray([row[field] for row in group if row[field] is not None], dtype=np.float64)
            summary[f"{field}_n"] = len(values)
            summary[f"{field}_mean"] = float(values.mean()) if len(values) else None
            if field.endswith(("same_order", "same_set", "_match")):
                summary[f"{field}_count"] = int(values.sum()) if len(values) else None
            else:
                quantiles = np.quantile(values, (0.1, 0.5, 0.9, 1.0)) if len(values) else [None] * 4
                summary.update({f"{field}_{tag}": v for tag, v in zip(("p10", "p50", "p90", "max"), quantiles)})
        yield summary


def run(smoke, workers, verify):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and 1 <= workers <= 8
            and not (smoke and verify), "CPU-only runtime, 1–8 workers, separate smoke/verify modes")
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    stamp = install()
    normal_folder, geometry_folder, bank_folder = (run_dir(tag) for tag in (NORMAL, GEOMETRY, "banks"))
    normal_path, geometry_path = normal_folder / "accepted.json", geometry_folder / "accepted.json"
    index_path, old_path = normal_folder / "index.json", geometry_folder / "trajectory.csv"
    evidence_paths = (normal_path, geometry_path, index_path, old_path, bank_folder / "accepted.json")
    evidence = {str(path): hashfile(path) for path in evidence_paths}
    normal, old = load(normal_path), load(geometry_path)
    require(normal["phase"] == "normal_loo" and normal["run"] == normal_folder.name
            and normal["index_sha256"] == evidence[str(index_path)]
            and set(ANCHORS.values()) <= set(normal["arms"])
            and old["spec"]["root"] == stamp and old["spec"]["receipt"] == evidence[str(normal_path)]
            and old["raw"]["trajectory"]["sha256"] == evidence[str(old_path)], "prior evidence identity")
    codes = {name: hashfile(DIR / name) for name in SOURCE}
    require(all(hashfile(DIR / name) == sha for name, sha in old["spec"]["source"].items()),
            "normal-scale-geometry source changed")
    index, previous = load(index_path), archived_metrics(old_path)
    products = {(ds, cat): refs for ds in DS for cat, refs in sorted(cohort(ds, "cal")[0].items())}
    expected = [(ds, cat, i) for (ds, cat), refs in products.items() for i in range(len(refs))]
    require(len(products) == 28 and len(expected) == normal["images"] == 876
            and set(index) == {f"{ds}/{cat}/{i}" for ds, cat, i in expected}
            and set(previous) == set(expected), "normal population coverage")
    jobs = []
    for (ds, cat), refs in products.items():
        ids = (0, D1_IMAGES) if smoke else range(len(refs))
        selected = [(i, index[f"{ds}/{cat}/{i}"], previous[ds, cat, i]) for i in ids]
        jobs.append((ds, cat, refs, selected))
    if smoke:
        jobs = [min((job for job in jobs if job[0] == ds), key=lambda job: len(job[2])) for ds in DS]

    source = (routes.HERE / "routes.cpp").read_bytes()
    kernel_tag = hashlib.sha256(source + " ".join(routes.KERNEL_FLAGS).encode()).hexdigest()[:20]
    kernel = R / "route_tmp" / f"routes-{kernel_tag}.so"
    require(kernel.is_file(), "expected the prebuilt E006 selector")
    native = prefix_means.prepare()[0]
    design = dict(archive=stamp, evidence=evidence, code=codes, kernel=hashfile(kernel),
                  native_sum=hashfile(native),
                  cohorts={f"{ds}/{cat}": keyset(refs) for (ds, cat), refs in products.items()},
                  fixed=list(FIXED), fractions=[list(p) for p in FRACTIONS], budget=BUDGET, lam=4,
                  d1_images_per_product=D1_IMAGES, sum_block=SUM_BLOCK, a0_tolerance=A0_TOLERANCE,
                  threads=1, numpy=np.__version__, torch=str(torch.__version__))
    folder = None
    if not smoke:
        parents = [bank_folder.name, normal_folder.name, geometry_folder.name]
        folder = run_dir(NAME) if verify else allocate(NAME, parents, design=design)
        config = load(folder / "config.json")
        require(config["scope"]["design"] == design and config["parents"] == parents, "run config drift")
        if verify:
            load(folder / "accepted.json")

    results = defaultdict(list)
    effort = 0.0
    execute = partial(worker, stamp=stamp, normal=normal)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        for product, tables, seconds in pool.map(execute, jobs, chunksize=1):
            effort += seconds
            for name, part in tables.items():
                results[name].extend(part)
            print("product", product, len(tables["scan"]), round(seconds, 2), flush=True)
    samples = {"A1": sum(len(selected) for _, _, _, selected in jobs),
               "D1": sum(i < D1_IMAGES for _, _, _, selected in jobs for i, _, _ in selected)}
    expected_scan = sum(len(levels((len(refs) - 1) * CELLS)) * sum(1 + (i < D1_IMAGES) for i, _, _ in selected)
                        for _, _, refs, selected in jobs)
    require((smoke or samples == {"A1": 876, "D1": 112})
            and len(results["scan"]) == expected_scan and len(results["global_mean"]) == samples["D1"]
            and len(results["anchors"]) == samples["A1"] + 2 * samples["D1"]
            and all(hashfile(path) == sha for path, sha in evidence.items())
            and all(hashfile(DIR / name) == sha for name, sha in codes.items())
            and hashfile(native) == design["native_sum"]
            and hashfile(kernel) == design["kernel"], "incomplete scan or changed inputs")
    mismatches = sum(not row["all_metrics_match"] for row in results["geometry"])
    if smoke:
        print("smoke", samples, {name: len(rows) for name, rows in results.items()},
              "geometry_mismatches", mismatches, flush=True)
    else:
        group = ("sample", "family", "n_bank", "neighbors")
        fields = {"scan": (*group, "previous_k"), "global_mean": group, "anchors": (*group, "arm"), "geometry": group}
        raw = {name: checked_csv(folder / f"{name}.csv", results[name], verify) for name in fields}
        public = {name: checked_csv(DIR / "results" / f"neighbors_{name}.csv",
                                    list(summarize(results[name], keys)), verify) for name, keys in fields.items()}
        record = dict(design=design, samples=samples, raw=raw, public=public, geometry_mismatches=mismatches)
        record["evidence_sha256"] = digest(record)
        acceptance = folder / "accepted.json"
        if not verify and not acceptance.exists():
            put(acceptance, dict(**record, sealed=time.time()))
        require({k: v for k, v in load(acceptance).items() if k != "sealed"} == record, "evidence drift")
        print("verified" if verify else "accepted", folder.name, record["evidence_sha256"], flush=True)
    print(f"{time.monotonic() - start:.2f}s wall, {effort:.2f}s worker CPU", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    run(options.smoke, options.workers, options.verify)
