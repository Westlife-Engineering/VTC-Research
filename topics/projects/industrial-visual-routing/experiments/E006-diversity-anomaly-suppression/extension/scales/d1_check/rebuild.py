"""Read-only CPU reconstruction of the P8 D1 k=10 discordant images and matched controls."""

import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import density
from common6 import R, cohort, digest, hashfile, keyset, load, require
from contract6 import bank_source, read_row, unpack
from features6 import normalize, stable_neighbors, tensor_hash
from limit_path import difference
from neighbor_path import _order_hash, ordered_centers, residual_path
import routes

DENSE_ID = "20261217T112106Z-gpu41-e7326018cf0b40f1807f06d6a9fb6908"
GPU_ID = "20261217T050302Z-gpu41-6fa0fe9b4de24a71b907a93e839d5166"
DENSE_SHA = "30c3987b21961d28b198129669cb0dbd18d710d26e604bb38b8ef4feee1708ca"
ARM = "D1_neighbors_10"
K = 10
CELLS = routes.CELLS
BUDGET = routes.BUDGET
F32 = np.float32


def identity(row):
    return row["dataset"], row["category"], int(row["image"])


def input_rows():
    dense = R / "runs" / DENSE_ID
    gpu = R / "runs" / GPU_ID
    sealed = load(dense / "accepted.json")
    require(sealed["evidence_sha256"] == DENSE_SHA == digest({
        k: v for k, v in sealed.items() if k not in ("sealed", "evidence_sha256")
    }), "dense receipt mismatch")
    design = sealed["design"]
    for name in ("anchors.csv", "scan.csv"):
        require(hashfile(dense / name) == sealed["raw"][Path(name).stem]["sha256"], name)
    for name in ("accepted.json", "index.json"):
        require(hashfile(gpu / name) == design["evidence"][str(gpu / name)], name)
    require(all(hashfile(density.DIR / name) == sha for name, sha in design["code"].items()),
            "dense implementation drift")
    kernel, native = density.prebuilt()
    require(hashfile(kernel) == design["kernel"] and hashfile(native) == design["native_sum"],
            "prebuilt libraries drift")
    normal, index = load(gpu / "accepted.json"), load(gpu / "index.json")
    response_lock = R / "extension/adaptive/response-lock.json"
    lock = load(response_lock)
    require(normal["run"] == GPU_ID and normal["phase"] == "normal_loo"
            and normal["stamp"] == lock["stamp"] == digest(lock["spec"])
            and lock["spec"]["parent"] == design["archive"]
            and normal["index_sha256"] == hashfile(gpu / "index.json"), "GPU run identity")
    first = density.DIR.parent / "adaptive/bank_response.py"
    require(hashfile(first) == lock["spec"]["sources"][first.name], "GPU routing source drift")

    with (dense / "anchors.csv").open(newline="") as stream:
        anchors = {identity(r): r for r in csv.DictReader(stream) if r["arm"] == ARM}
    groups = {}
    for key, row in sorted(anchors.items()):
        if row["same_set"] == "0":
            groups.setdefault(key[:2], []).append(key)
    require(len(anchors) == 876 and sum(map(len, groups.values())) == 17, "anchor population")
    cases = {}
    for product, discordant in groups.items():
        controls = [key for key, row in anchors.items()
                    if key[:2] == product and row["same_set"] == "1"]
        cases.update((key, "discordant") for key in discordant)
        for key in discordant:
            control = min(controls, key=lambda other: (abs(other[2] - key[2]), other[2]))
            controls.remove(control)
            cases[control] = "control"
    with (dense / "scan.csv").open(newline="") as stream:
        scan = {identity(r): r for r in csv.DictReader(stream)
                if r["family"] == "D1" and r["neighbors"] == str(K) and identity(r) in cases}
    require(set(scan) == set(cases), "scan join")
    print(json.dumps(dict(record="inputs", dense=DENSE_ID, gpu=GPU_ID, dense_evidence=DENSE_SHA,
                          anchors=sealed["raw"]["anchors"]["sha256"],
                          scan=sealed["raw"]["scan"]["sha256"], gpu_index=normal["index_sha256"],
                          gpu_route=hashfile(first), torch=str(torch.__version__),
                          numpy=np.__version__, threads=torch.get_num_threads()), sort_keys=True))
    return design, normal, index, anchors, scan, cases


def remove_image(unit, i):
    return torch.cat((unit[:i], unit[i + 1:])).flatten(0, 1)


def center_for(bank, indices, reduction):
    if reduction == "scan":
        return torch.from_numpy(ordered_centers(bank.numpy(), indices.numpy(), (K,))[K])
    dtype = torch.float64 if reduction == "fp64" else torch.float32
    total = torch.zeros((len(indices), bank.shape[1]), dtype=dtype)
    for offset in range(K):
        total.add_(bank.index_select(0, indices[:, offset]))
    return (total / K).float()


def fp64_order(x, bank):
    sim = x.double() @ bank.double().T
    dist = (1 - sim.clamp_(-1, 1)).float()
    values, order = torch.sort(dist, dim=1, stable=True)
    return values[:, :K + 1].clone(), order[:, :K + 1].clone()


def high_precision_residual(x, center):
    r = x.double() - center.double()
    norm = torch.linalg.vector_norm(r, dim=1, keepdim=True)
    direction = torch.where(norm < routes.EPS, x, r / norm.clamp_min(routes.EPS))
    return F32(1) - (direction @ direction.T).float().numpy()


def selection(gram, base, a0, residual):
    a0 = np.ascontiguousarray(a0, dtype=F32)
    order, pivots, fallbacks, _ = routes._trajectory(gram, base, a0, k=BUDGET, residual=residual)
    return order, pivots, fallbacks


def priority(base, residual, a0, prefix):
    active = np.setdiff1d(np.arange(CELLS), prefix, assume_unique=True)
    if len(prefix):
        raw, proposed = (x[np.ix_(prefix, active)].min(axis=0) for x in (base, residual))
    else:
        raw, proposed = (np.where(np.eye(CELLS, dtype=bool), np.inf, x).min(axis=0)
                         for x in (base, residual))
    mapped, fallback = routes._rank_scale(proposed, np.sort(raw, kind="stable"), raw)
    scores = mapped + F32(4) * a0[active]
    return active, raw, proposed, mapped, scores, fallback


def distance_perturbation_bound(raw, proposed, a0, cpu, gpu):
    """Necessary max error in either distance matrix to enable the archived GPU pick."""
    sorted_base = np.sort(raw.astype(np.float64))
    z = proposed.astype(np.float64)
    ranks = np.sort(z)
    a = 4 * a0.astype(np.float64)

    def gpu_can_tie(eps):
        # Min over the shared prefix is 1-Lipschitz. Candidate order can only
        # cross a point within 2 eps. Base order statistics are 1-Lipschitz too.
        rank_floor = np.searchsorted(ranks, z[cpu] - 2 * eps, side="left")
        rank_ceiling = np.searchsorted(ranks, z[gpu] + 2 * eps, side="right") - 1
        cpu_min = sorted_base[rank_floor]
        gpu_max = sorted_base[rank_ceiling]
        if ranks[-1] - ranks[0] <= 2 * eps:
            # A constant proposed map permits the selector's base fallback.
            cpu_min = min(cpu_min, float(raw[cpu]))
            gpu_max = max(gpu_max, float(raw[gpu]))
        return gpu_max + eps + a[gpu] + 1e-6 >= cpu_min - eps + a[cpu]

    low, high = 0.0, 2.0
    if gpu_can_tie(low):
        return low
    require(gpu_can_tie(high), "perturbation interval")
    for _ in range(36):
        middle = (low + high) / 2
        if gpu_can_tie(middle):
            high = middle
        else:
            low = middle
    return low


def trace(base, residual, a0, prefix, cpu_winner, gpu_pick, *, bound=False):
    active, raw, proposed, mapped, scores, fallback = priority(base, residual, a0, prefix)
    rank = np.empty(len(active), dtype=np.int64)
    rank[np.argsort(proposed, kind="stable")] = np.arange(len(active))
    cpu, gpu = (np.searchsorted(active, cell) for cell in (cpu_winner, gpu_pick))
    return dict(
        best=int(active[np.argmax(scores)]),
        gap=float(scores[cpu] - scores[gpu]),
        top2_gap=float(np.sort(scores)[-1] - np.sort(scores)[-2]),
        top_ties=int(np.sum(scores == scores.max())),
        residual_rank=[int(rank[j]) for j in (cpu, gpu)],
        residual_distance=[float(proposed[j]) for j in (cpu, gpu)],
        base_distance=[float(raw[j]) for j in (cpu, gpu)],
        mapped_diversity=[float(mapped[j]) for j in (cpu, gpu)],
        anomaly=[float(a0[active[j]]) for j in (cpu, gpu)],
        priority=[float(scores[j]) for j in (cpu, gpu)],
        rank_scale_fallback=int(fallback),
        distance_perturbation_lower_bound=(
            distance_perturbation_bound(raw, proposed, a0[active], cpu, gpu) if bound else None
        ),
    )


def nn_difference(candidate, baseline):
    cand, original = candidate[:, :K].numpy(), baseline[:, :K].numpy()
    matches = np.any(cand[:, :, None] == original[:, None, :], axis=2)
    return dict(changed_order=int(np.any(cand != original, axis=1).sum()),
                changed_membership=int(np.any(~matches, axis=1).sum()),
                replaced_neighbors=int((~matches).sum()))


def finite_delta(x, y):
    return float(np.max(np.abs(np.asarray(x) - np.asarray(y))))


@torch.inference_mode()
def rebuild(x, bank, a0, gpu, st_gpu):
    gram, base, _ = routes._image_scores(x @ x.T, a0)
    values, indices = torch.sort((x @ bank.T).clamp_(-1, 1).neg_().add_(1), dim=1, stable=True)
    near_values, full = values[:, :K + 1].clone(), indices[:, :K + 1].clone()
    del values, indices
    block_a0, _, block = stable_neighbors(x, bank)
    exact_values, exact = fp64_order(x, bank)

    c0 = center_for(bank, full, "scan")
    r0, fallback_cells = residual_path(x, c0)
    order, pivots, fallback_steps = selection(gram, base, a0, r0)
    baseline = difference(order, gpu)
    first = baseline["first_different_step"]
    prefix = order[:first - 1] if first else None

    alt_gram, alt_base, _ = routes._image_scores((x.double() @ x.double().T).float(), a0)
    c_block = center_for(bank, block, "scan")
    c_exact = center_for(bank, exact, "scan")
    c_torch = center_for(bank, full, "torch")
    c_block_torch = center_for(bank, block, "torch")
    r_block_torch, block_fallback = residual_path(x, c_block_torch)
    # Check that the all-Torch CPU path uses the production D1 distance arithmetic.
    actual, prod_fallback = routes._d1_distances(x, bank, block, {K})[K]
    require(np.array_equal(actual, r_block_torch) and prod_fallback == block_fallback,
            "CPU production residual reconstruction drift")
    variants = {
        "scan": (base, a0, r0),
        "block_search": (base, a0, residual_path(x, c_block)[0]),
        "fp64_search": (base, a0, residual_path(x, c_exact)[0]),
        "torch_divide": (base, a0, residual_path(x, c_torch)[0]),
        "fp64_center": (base, a0, residual_path(x, center_for(bank, full, "fp64"))[0]),
        "fp64_gram": (alt_base, a0, r0),
        "fp64_residual": (base, a0, high_precision_residual(x, c0)),
        "cpu_a0": (base, near_values[:, 0].numpy(), r0),
        "production_cpu": (base, a0, r_block_torch),
        "production_cpu_a0": (base, block_a0.numpy(), r_block_torch),
    }
    checks = {}
    for label, (b, a, r) in variants.items():
        o, _, _ = selection(gram if b is base else alt_gram, b, a, r)
        row = dict(vs_gpu=difference(o, gpu), vs_scan=difference(o, order),
                   sha256=_order_hash(o), residual_max_delta=finite_delta(r, r0))
        if first:
            row["at_scan_divergence"] = trace(
                b, r, a, prefix, order[first - 1], gpu[first - 1], bound=label == "scan"
            )
            if label == "scan":
                at_first = row["at_scan_divergence"]
                require(at_first["best"] == order[first - 1] and at_first["priority"][0] == pivots[first - 1],
                        "independent first-divergence priority does not match C++")
        checks[label] = row

    st = routes._trajectory(gram, base, a0, k=BUDGET)[0]
    gaps = near_values[:, K] - near_values[:, K - 1]
    return dict(
        baseline=baseline, variants=checks, scan_order_sha=_order_hash(order),
        gpu_order_sha=_order_hash(gpu), st_vs_gpu=difference(st, st_gpu),
        a0_max_error=finite_delta(near_values[:, 0].numpy(), a0),
        block_a0_max_error=finite_delta(block_a0.numpy(), a0),
        block_vs_full_a0_delta=finite_delta(block_a0.numpy(), near_values[:, 0].numpy()),
        fp64_a0_max_error=finite_delta(exact_values[:, 0].numpy(), a0),
        block_neighbors=nn_difference(block, full), exact_neighbors=nn_difference(exact, full),
        near_boundary_ties=int((gaps == 0).sum()),
        near_boundary_gap_min=float(gaps.min()),
        near_boundary_gap_counts={str(v): int((gaps <= v).sum()) for v in (1e-7, 1e-6, 1e-5)},
        center_divide_delta=finite_delta(c_torch, c0),
        center_block_delta=finite_delta(c_block, c0),
        center_exact_delta=finite_delta(c_exact, c0),
        base_fp64_delta=finite_delta(alt_base, base),
        fallback_cells=fallback_cells, fallback_steps=fallback_steps,
        first_picks=[int(order[first - 1]), int(gpu[first - 1])] if first else None,
        picks_neighbor_delta={
            label: [
                len(set(rows[cell, :K].tolist()) - set(full[cell, :K].tolist()))
                for cell in (order[first - 1], gpu[first - 1])
            ] for label, rows in (("block", block), ("fp64", exact))
        } if first else None,
    )


@torch.inference_mode()
def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "source runtime.sh for CPU-only work")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    design, normal, index, anchors, scan, cases = input_rows()
    for ds, product in sorted({key[:2] for key in cases}):
        refs = cohort(ds, "cal")[0][product]
        folder, meta_sha = bank_source(ds, product, design["archive"])
        meta = load(folder / "bank.json")
        file = folder / "bank.safetensors"
        require(hashfile(folder / "bank.json") == meta_sha and hashfile(file) == meta["sha256"]
                and meta["protocol"] == design["archive"]
                and meta["sha256"] == normal["products"][f"{ds}/{product}"]["library"]
                and keyset(refs) == meta["keyset"] == design["cohorts"][f"{ds}/{product}"]
                and [r["id"] for r in meta["order"]] == [r["id"] for r in refs], "bank identity")
        with safe_open(str(file), framework="pt", device="cpu") as features:
            raw = features.get_tensor("merger")
            require(raw.dtype == torch.bfloat16 and tensor_hash(raw) == meta["tensors"]["merger"]["sha"],
                    "frozen BF16 merger identity")
            unit = normalize(raw).view(len(refs), CELLS, -1)

        for key in sorted(k for k in cases if k[:2] == (ds, product)):
            i = key[2]
            ref, anchor, receipt = refs[i], anchors[key], index[f"{ds}/{product}/{i}"]
            row = read_row(receipt)
            require(row["excluded"] == i and row["library"] == meta["sha256"]
                    and row["membership"] == keyset(refs[:i] + refs[i + 1:])
                    and row["image"] == ref["sha256"] and row["id"] == ref["id"] == anchor["id"]
                    and row["run"] == normal["run"] and row["experiment"] == normal["stamp"]
                    and row["template"] == refs[int(i == 0)]["id"]
                    and all(row["mapping"][k] == meta["order"][i][k]
                            for k in ("visual_hash", "input_hash", "position_hash"))
                    and anchor["row_sha256"] == scan[key]["row_sha256"] == receipt["sha"],
                    "archive row provenance")
            a0 = unpack(row["maps"]["a0"])
            require(a0.dtype == F32, "expected archived GPU FP32 A0")
            order, st = (np.asarray(row["outputs"][arm]["selection_order"], dtype=np.int64)
                         for arm in (ARM, "ST"))
            for label, values in ((ARM, order), ("ST", st)):
                require(values.shape == (BUDGET,) and len(np.unique(values)) == BUDGET
                        and values.min() >= 0 and values.max() < CELLS
                        and sorted(values) == row["outputs"][label]["selected"],
                        "GPU selection shape, range, or selected-set mismatch")
            bank = remove_image(unit, i)
            require(len(bank) == int(anchor["n_bank"]) == int(scan[key]["n_bank"]), "bank width")
            result = rebuild(unit[i], bank, a0, order, st)
            require(result["scan_order_sha"] == scan[key]["order_sha256"]
                    and all(("" if v is None else str(v)) == anchor[k] for k, v in result["baseline"].items())
                    and result["a0_max_error"] == float(anchor["max_cpu_a0_error"]),
                    "CPU scan does not reconstruct archived anchor exactly")
            print(json.dumps(dict(record="image", group=cases[key], dataset=ds, product=product,
                                  library_index=i, id=ref["id"], receipt_sha=receipt["sha"],
                                  bank_sha=meta["sha256"], **result), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
