"""Identify the one CPU tenth-neighbor replacement that recovers the archived cashew order."""

import json
import os

import numpy as np
from safetensors import safe_open
import torch

from rebuild import (ARM, CELLS, K, bank_source, center_for, cohort, fp64_order, hashfile,
                     input_rows, load, normalize, priority, read_row, remove_image, require,
                     residual_path, routes, selection, tensor_hash, unpack)


@torch.inference_mode()
def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "source runtime.sh for CPU-only work")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    design, normal, index, _, _, cases = input_rows()
    ds, product, i = key = "VisA", "cashew", 30
    require(cases[key] == "discordant", "expected archived cashew image")
    refs = cohort(ds, "cal")[0][product]
    folder, meta_sha = bank_source(ds, product, design["archive"])
    meta = load(folder / "bank.json")
    file = folder / "bank.safetensors"
    require(hashfile(folder / "bank.json") == meta_sha
            and hashfile(file) == meta["sha256"] == normal["products"][f"{ds}/{product}"]["library"],
            "witness bank")
    with safe_open(str(file), framework="pt", device="cpu") as features:
        raw = features.get_tensor("merger")
        require(tensor_hash(raw) == meta["tensors"]["merger"]["sha"], "witness merger")
        unit = normalize(raw).view(len(refs), CELLS, -1)
    row = read_row(index[f"{ds}/{product}/{i}"])
    a0 = unpack(row["maps"]["a0"])
    gpu = np.asarray(row["outputs"][ARM]["selection_order"])
    x, bank = unit[i], remove_image(unit, i)
    distances, order = torch.sort((x @ bank.T).clamp_(-1, 1).neg_().add_(1), dim=1, stable=True)
    _, exact = fp64_order(x, bank)
    edits = torch.nonzero(order[:, :K] != exact[:, :K])
    require(edits.shape == (1, 2) and int(edits[0, 1]) == K - 1, "expected one tenth-neighbor replacement")
    cell = int(edits[0, 0])
    old, new = int(order[cell, K - 1]), int(exact[cell, K - 1])
    require(old < new and distances[cell, K - 1]
            == distances[cell, K] and int(order[cell, K]) == new, "expected FP32 boundary tie")
    gram, base, _ = routes._image_scores(x @ x.T, a0)
    prefix = gpu[:92]
    result = []
    for bank_row in (old, new):
        edited = order[:, :K].clone()
        edited[cell, K - 1] = bank_row
        residual, _ = residual_path(x, center_for(bank, edited, "scan"))
        picked, _, _ = selection(gram, base, a0, residual)
        active, _, proposed, _, _, _ = priority(base, residual, a0, prefix)
        j = np.searchsorted(active, cell)
        require(active[j] == cell and np.array_equal(picked[:92], prefix), "shared prefix and active cell")
        rank = int(np.flatnonzero(np.argsort(proposed, kind="stable") == j)[0])
        library_index, neighbor_cell = divmod(bank_row, CELLS)
        library_index += library_index >= i
        result.append(dict(reduced_bank_row=bank_row, library_index=library_index,
                           neighbor_cell=neighbor_cell, neighbor_id=refs[library_index]["id"],
                           fp32_distance=float(distances[cell, K - 1]),
                           fp64_distance=float(1 - (x[cell].double() @ bank[bank_row].double()).clamp(-1, 1)),
                           affected_residual_rank=rank, selected_step_93=int(picked[92]),
                           matches_gpu_order=bool(np.array_equal(picked, gpu))))
    require(not result[0]["matches_gpu_order"] and result[1]["matches_gpu_order"], "single-row witness")
    print(json.dumps(dict(affected_query_cell=cell, receipt_sha=index[f"{ds}/{product}/{i}"]["sha"],
                          candidates=result), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
