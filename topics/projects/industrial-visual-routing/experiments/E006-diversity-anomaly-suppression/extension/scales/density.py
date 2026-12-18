"""Dense A1 and D1 paths on the complete frozen normal leave-one-image-out cohort."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import re
import time

import numpy as np
import torch
from safetensors.torch import load_file

from analysis6 import checked_csv
from common6 import DS, R, allocate, cohort, digest, hashfile, keyset, load, put, require, run_dir
from contract6 import bank_source, read_row, unpack
from features6 import normalize, tensor_hash
from limit_path import difference
import neighbor_path as parent
import prefix_means
import routes
from verification.archived import install


DIR = Path(__file__).resolve().parent
NAME = "normal-neighbor-density"
FIXED = (*range(1, 17), 20, 24, 48, 64, 96, 128, 192, 256, 384, 512, 768,
         1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
DIVISOR = 32
END_OFFSETS = (1, 2, 4, 8, 16, 32, 64, 128)
SAMPLE = "all_normal_images"
SHARED_ROWS = 17752
CELLS, BUDGET, F32 = parent.CELLS, parent.BUDGET, parent.F32
SHA256 = re.compile(r"[0-9a-f]{64}")
COLUMNS = {
    "scan": ("sample", "family", "n_bank", "neighbors", "previous_k"),
    "suffix": ("sample", "family", "n_bank"),
    "global_mean": ("sample", "family", "n_bank", "neighbors"),
    "anchors": ("sample", "family", "n_bank", "neighbors", "arm"),
    "compatibility": ("sample", "old_sample", "family", "n_bank", "neighbors"),
}


def levels(width):
    candidates = (
        *parent.levels(width), *FIXED,
        *(width * j // DIVISOR for j in range(1, DIVISOR + 1)),
        *(width - d for d in END_OFFSETS),
    )
    return tuple(sorted({k for k in candidates if 1 <= k <= width}))


def terminal_suffix(trace):
    """Describe the final contiguous run of scanned K values matching the path at N."""
    require(trace and trace[-1]["endpoint_same_order"] and trace[-1]["endpoint_same_set"],
            "a path must end at its own endpoint")
    width = trace[-1]["neighbors"]
    result = {"grid_levels": len(trace)}
    for kind in ("order", "set"):
        equality = f"endpoint_same_{kind}"
        last_mismatch = max((i for i, row in enumerate(trace) if not row[equality]), default=-1)
        first_k = trace[last_mismatch + 1]["neighbors"]
        result.update({
            f"{kind}_suffix_first_k": first_k,
            f"{kind}_suffix_levels": len(trace) - last_mismatch - 1,
            f"{kind}_suffix_first_fraction": first_k / width,
            f"{kind}_suffix_last_mismatch_k": trace[last_mismatch]["neighbors"] if last_mismatch >= 0 else None,
        })
    return result


@torch.inference_mode()
def scan_image(x, bank, gpu_a0, outputs):
    """Use the first scan's FP32 operators and selector on the new count grid."""
    gram, distance, a0 = routes._image_scores(x @ x.T, gpu_a0)
    counts = levels(len(bank))
    dist = (x @ bank.T).clamp_(-1, 1).neg_().add_(1)
    values, indices = torch.sort(dist, dim=1, stable=True)
    del dist
    a0_error = float(np.max(np.abs(values[:, 0].numpy() - a0)))
    require(a0_error < parent.A0_TOLERANCE, "CPU nearest-neighbor distance differs from GPU A0")
    sorted_a0 = np.sort(a0, kind="stable")
    st = routes._trajectory(gram, distance, a0, k=BUDGET)[0]
    paths = {"A1": {}, "D1": {}}
    fallbacks = {}
    for k in counts:
        raw = values[:, :k].mean(dim=1).numpy()
        scaled, fallback = routes._rank_scale(raw, sorted_a0, a0)
        paths["A1"][k] = routes._trajectory(gram, distance, scaled, k=BUDGET)[0]
        fallbacks["A1", k] = dict(rank_scale_fallback=fallback, rank_scale_fallback_steps=None,
                                  small_residual_fallback_cells=None)
    del values

    centers = prefix_means.accelerated(bank.numpy(), indices.numpy(), counts, parent.ordered_centers)
    del indices
    for k in counts:
        center = centers.pop(k)
        residual, cells = parent.residual_path(x, torch.from_numpy(center))
        order, _, steps, _ = routes._trajectory(gram, distance, a0, k=BUDGET, residual=residual)
        paths["D1"][k] = order
        fallbacks["D1", k] = dict(rank_scale_fallback=None, rank_scale_fallback_steps=steps,
                                  small_residual_fallback_cells=cells)

    # The final D1 center is the distance-ordered FP32 mean over all N rows.
    global_center = bank.mean(dim=0)
    global_residual, global_cells = parent.residual_path(x, global_center)
    global_order, _, global_steps, _ = routes._trajectory(gram, distance, a0, k=BUDGET, residual=global_residual)
    center_gap = center.astype(np.float64) - global_center.numpy().astype(np.float64)
    global_mean = dict(
        family="D1", neighbors=len(bank),
        max_abs_mean_delta=float(np.abs(center_gap).max()),
        rms_mean_delta=float(np.sqrt(np.square(center_gap).mean())),
        max_abs_residual_distance_delta=float(np.abs(residual - global_residual).max()),
        ordered_center_sha256=tensor_hash(torch.from_numpy(center)),
        global_center_sha256=tensor_hash(global_center),
        global_order_sha256=parent._order_hash(global_order),
        global_rank_scale_fallback_steps=global_steps, global_small_residual_fallback_cells=global_cells,
        **parent._changes(paths["D1"][len(bank)], global_order, "global"),
    )

    scan, suffix, anchors = [], [], []
    for family, orders in paths.items():
        trace = list(parent.trace_path(orders, st))
        scan.extend(dict(family=family, **row, **fallbacks[family, row["neighbors"]]) for row in trace)
        suffix.append(dict(family=family, **terminal_suffix(trace)))

    for (family, k), arm in parent.ANCHORS.items():
        if family != "ST" and k not in paths[family]:
            continue
        order = st if family == "ST" else paths[family][k]
        gpu = np.asarray(outputs[arm]["selection_order"], dtype=np.int64)
        require(gpu.shape == (BUDGET,) and len(np.unique(gpu)) == BUDGET
                and gpu.min() >= 0 and gpu.max() < CELLS, "invalid archived GPU selection")
        anchors.append(dict(family=family, neighbors=k or None, arm=arm, max_cpu_a0_error=a0_error,
                            **difference(order, gpu)))
    return dict(scan=scan, suffix=suffix, global_mean=[global_mean], anchors=anchors)


def expected_old(products, index):
    expected = {}
    for (ds, cat), refs in products.items():
        width = (len(refs) - 1) * CELLS
        for i, ref in enumerate(refs):
            for family in ("A1", "D1") if i < parent.D1_IMAGES else ("A1",):
                sample = "first_4_per_product" if family == "D1" else SAMPLE
                for k in parent.levels(width):
                    key = ds, cat, i, family, k
                    expected[key] = (ref["id"], index[f"{ds}/{cat}/{i}"]["sha"], width, sample)
    return expected


def _row_key(row):
    return row["dataset"], row["category"], int(row["image"]), row["family"], int(row["neighbors"])


def old_scan(path, expected):
    records = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = _row_key(row)
            identity = row["id"], row["row_sha256"], int(row["n_bank"]), row["sample"]
            require(key in expected and key not in records and identity == expected[key]
                    and SHA256.fullmatch(row["order_sha256"]), f"old scan identity mismatch: {key}")
            records[key] = identity, row["order_sha256"]
    require(set(records) == set(expected), "old scan coverage mismatch")
    return records


def compare_orders(new, old, selected):
    """Join every expected shared key once and retain both order digests."""
    expected = {key for key in old if key[:3] in selected}
    found = set()
    for row in new:
        key = _row_key(row)
        if key not in expected:
            continue
        require(key not in found, f"duplicate dense scan key: {key}")
        found.add(key)
        (image_id, row_sha, width, old_sample), order_sha = old[key]
        require((row["id"], row["row_sha256"], row["n_bank"], row["sample"])
                == (image_id, row_sha, width, SAMPLE)
                and SHA256.fullmatch(row["order_sha256"]), f"new scan identity mismatch: {key}")
        yield dict(
            dataset=key[0], category=key[1], image=key[2], family=key[3], neighbors=key[4],
            id=image_id, row_sha256=row_sha, n_bank=width, sample=SAMPLE, old_sample=old_sample,
            old_order_sha256=order_sha, new_order_sha256=row["order_sha256"],
            order_sha_match=int(order_sha == row["order_sha256"]),
        )
    require(found == expected, "missing shared scan rows")


@torch.inference_mode()
def worker(job, *, stamp, normal):
    ds, product, refs, selected = job
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cpu = time.process_time()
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
    for i, receipt in selected:
        ref, row = refs[i], read_row(receipt)
        require(row["run"] == normal["run"] and row["experiment"] == normal["stamp"]
                and row["excluded"] == i and row["library"] == meta["sha256"]
                and row["image"] == ref["sha256"] and row["membership"] == keyset(refs[:i] + refs[i + 1:])
                and all(row[k] == ref[k] for k in ("source", "split", "category", "id", "group_id")),
                "normal response identity")
        torch.cat((unit[:i], unit[i + 1:]), out=bank.view(len(refs) - 1, CELLS, -1))
        a0 = unpack(row["maps"]["a0"])
        require(a0.dtype == F32, "expected archived GPU FP32 A0")
        label = dict(dataset=ds, category=product, image=i, id=ref["id"],
                     row_sha256=receipt["sha"], sample=SAMPLE, n_bank=width)
        for name, table in scan_image(unit[i], bank, a0, row["outputs"]).items():
            results[name].extend(dict(**label, **entry) for entry in table)
    return f"{ds}/{product}", dict(results), time.process_time() - cpu


def prebuilt():
    route_code = (routes.HERE / "routes.cpp").read_bytes()
    route_key = hashlib.sha256(route_code + " ".join(routes.KERNEL_FLAGS).encode()).hexdigest()[:20]
    sum_code = prefix_means.SOURCE.read_bytes()
    sum_key = hashlib.sha256(b"\0".join((sum_code, *(f.encode() for f in routes.KERNEL_FLAGS)))).hexdigest()
    kernel = R / "route_tmp" / f"routes-{route_key}.so"
    native = R / "extension/build" / f"neighbor-sum-{sum_key}.so"
    require(kernel.is_file() and native.is_file(), "expected both prebuilt E006 libraries")
    return kernel, native


def run(smoke, workers, verify):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and 1 <= workers <= 8
            and not (smoke and verify), "CPU-only runtime, 1–8 workers, separate smoke/verify modes")
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    context = mp.get_context("fork")
    # The historical archive attestation installs hooks only inside its verifier process.
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as verifier:
        stamp = verifier.submit(install).result()

    bank_folder, normal_folder, old_folder = (run_dir(tag) for tag in ("banks", parent.NORMAL, parent.NAME))
    bank_path, normal_path, old_path = (folder / "accepted.json" for folder in (bank_folder, normal_folder, old_folder))
    index_path, scan_path = normal_folder / "index.json", old_folder / "scan.csv"
    evidence_paths = (bank_path, normal_path, old_path, index_path, scan_path)
    evidence = {str(path): hashfile(path) for path in evidence_paths}
    normal, old = load(normal_path), load(old_path)
    frozen = old["design"]
    require(normal["phase"] == "normal_loo" and normal["run"] == normal_folder.name
            and normal["index_sha256"] == evidence[str(index_path)]
            and set(parent.ANCHORS.values()) <= set(normal["arms"]), "normal response evidence drift")
    require(old["evidence_sha256"] == digest({k: v for k, v in old.items() if k not in ("sealed", "evidence_sha256")})
            and old["samples"] == {"A1": 876, "D1": 112} and old["raw"]["scan"]["rows"] == SHARED_ROWS
            and old["raw"]["scan"]["sha256"] == evidence[str(scan_path)]
            and all(frozen["evidence"][str(path)] == evidence[str(path)] for path in (bank_path, normal_path, index_path))
            and frozen["archive"] == stamp, "signed first neighbor scan mismatch")
    require(all(hashfile(DIR / name) == sha for name, sha in frozen["code"].items()),
            "first neighbor scan source drift")
    codes = {name: hashfile(DIR / name) for name in (*frozen["code"], "density.py", "test_density.py", "DENSITY.md")}
    kernel, native = prebuilt()
    require(hashfile(kernel) == frozen["kernel"] and hashfile(native) == frozen["native_sum"],
            "first neighbor scan native libraries drift")
    require(prefix_means.prepare()[0] == native, "prefix library path drift")

    index = load(index_path)
    products = {(ds, cat): refs for ds in DS for cat, refs in sorted(cohort(ds, "cal")[0].items())}
    members = {f"{ds}/{cat}/{i}" for (ds, cat), refs in products.items() for i in range(len(refs))}
    cohort_keys = {f"{ds}/{cat}": keyset(refs) for (ds, cat), refs in products.items()}
    require(len(products) == 28 and len(members) == normal["images"] == 876 and set(index) == members
            and cohort_keys == frozen["cohorts"], "normal population coverage")
    previous = old_scan(scan_path, expected_old(products, index))
    jobs = [(ds, cat, refs, [(i, index[f"{ds}/{cat}/{i}"]) for i in (
        (0, parent.D1_IMAGES) if smoke else range(len(refs))
    )]) for (ds, cat), refs in products.items()]
    if smoke:
        jobs = [min((job for job in jobs if job[0] == ds), key=lambda job: len(job[2])) for ds in DS]
    design = dict(
        archive=stamp, evidence=evidence, code=codes, kernel=frozen["kernel"], native_sum=frozen["native_sum"],
        cohorts=cohort_keys, fixed=list(FIXED), divisor=DIVISOR, end_offsets=list(END_OFFSETS),
        prior_grid=frozen["fixed"], prior_fractions=frozen["fractions"], budget=BUDGET, lam=4,
        a0_tolerance=parent.A0_TOLERANCE, sample=SAMPLE, threads=1,
        numpy=np.__version__, torch=str(torch.__version__),
    )
    folder = None
    if not smoke:
        parents = [bank_folder.name, normal_folder.name, old_folder.name]
        folder = run_dir(NAME) if verify else allocate(NAME, parents, design=design)
        config = load(folder / "config.json")
        require(config["scope"]["design"] == design and config["parents"] == parents, "run config drift")
        if verify:
            load(folder / "accepted.json")

    results = defaultdict(list)
    effort = 0.0
    execute = partial(worker, stamp=stamp, normal=normal)
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for product, tables, seconds in pool.map(execute, jobs, chunksize=1):
            effort += seconds
            for name, part in tables.items():
                results[name].extend(part)
            print("product", product, len(tables["scan"]), round(seconds, 2), flush=True)

    selected = {(ds, cat, i) for ds, cat, _, images in jobs for i, _ in images}
    n = len(selected)
    wanted_scan = 2 * sum(len(images) * len(levels((len(refs) - 1) * CELLS)) for _, _, refs, images in jobs)
    require((smoke or n == 876) and len(results["scan"]) == wanted_scan
            and len(results["anchors"]) == 3 * n and len(results["suffix"]) == 2 * n
            and len(results["global_mean"]) == n, "incomplete dense scan")
    results["compatibility"] = list(compare_orders(results["scan"], previous, selected))
    shared = len(results["compatibility"])
    mismatches = sum(not row["order_sha_match"] for row in results["compatibility"])
    require((smoke or shared == SHARED_ROWS)
            and all(hashfile(path) == sha for path, sha in evidence.items())
            and all(hashfile(DIR / name) == sha for name, sha in codes.items())
            and hashfile(kernel) == design["kernel"] and hashfile(native) == design["native_sum"],
            "changed inputs or incomplete prior order comparisons")
    if smoke:
        print("smoke", n, {name: len(rows) for name, rows in results.items()},
              "shared_order_mismatches", mismatches, flush=True)
    else:
        raw = {name: checked_csv(folder / f"{name}.csv", results[name], verify) for name in COLUMNS}
        public = {name: checked_csv(DIR / "results" / f"density_{name}.csv",
                                    list(parent.summarize(results[name], keys)), verify)
                  for name, keys in COLUMNS.items()}
        record = dict(design=design, samples={"A1": n, "D1": n}, shared_rows=shared,
                      shared_order_mismatches=mismatches, raw=raw, public=public)
        record["evidence_sha256"] = digest(record)
        acceptance = folder / "accepted.json"
        if not verify and not acceptance.exists():
            put(acceptance, dict(**record, sealed=time.time()))
        require({k: v for k, v in load(acceptance).items() if k != "sealed"} == record, "evidence drift")
        print("verified" if verify else "accepted", folder.name, record["evidence_sha256"],
              "shared_order_mismatches", mismatches, flush=True)
    print(f"{time.monotonic() - start:.2f}s wall, {effort:.2f}s worker CPU", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    run(options.smoke, options.workers, options.verify)
