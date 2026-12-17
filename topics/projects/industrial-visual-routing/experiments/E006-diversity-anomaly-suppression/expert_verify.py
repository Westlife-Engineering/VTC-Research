#!/usr/bin/env python3
"""Compare adapter smoke outputs directly with each pinned upstream inference path."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits
from torchvision import transforms

from expert import DINO_SIDE, MEAN, PC_SIDE, SEED, STD, configure, load_dino, load_patchcore
from expert_assets import json_bytes, load_image, register_sources, sha256_file, verify_assets
from expert_maps import selection_maps


def absolute_difference(actual, expected):
    if np.shape(actual) != np.shape(expected):
        raise ValueError(f"Geometry differs: {np.shape(actual)} != {np.shape(expected)}")
    return float(np.abs(np.asarray(actual, dtype=np.float64) - np.asarray(expected, dtype=np.float64)).max())


def dino_inputs(report, selected, destination):
    """Keep the same ordered references and write the protocol's canonical RGB input losslessly."""
    paths = {
        "references": destination / report["product"] / "train/good",
        "queries": destination / report["product"] / "test/good",
    }
    pixel_fingerprints = {}
    for role, records in (("references", report["references"]), ("queries", selected)):
        root = paths[role]
        root.mkdir(parents=True)
        for idx, row in enumerate(records):
            source, _ = load_image(row)
            image = source.resize((DINO_SIDE, DINO_SIDE), Image.Resampling.BICUBIC)
            name = f"{idx:04d}.png"
            image.save(root / name, format="PNG")
            pixel_fingerprints[f"{role}/{name}"] = {
                "id": row["id"],
                "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            }
    return pixel_fingerprints


def upstream_dino(root, assets, device, report, selected, output):
    from src import detection

    # Only the upstream wall-clock sync requires CUDA even when faiss_on_cpu is set.
    # The replacement affects this module namespace and this independent process only.
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    upstream_torch = SimpleNamespace(
        inference_mode=torch.inference_mode, cuda=SimpleNamespace(synchronize=sync)
    )
    input_root = output / "dino_inputs"
    canonical = dino_inputs(report, selected, input_root)
    dino = load_dino(root, assets, device)
    product = report["product"]
    with patch.object(detection, "torch", upstream_torch):
        scores, bank_s, query_s = detection.run_anomaly_detection(
            model=dino, object_name=product, data_root=str(input_root), n_ref_samples=-1,
            object_anomalies={product: []}, plots_dir=str(output), save_examples=False,
            masking=None, mask_ref_images=False, rotation=False, knn_metric="L2_normalized",
            knn_neighbors=1, faiss_on_cpu=True, seed=SEED, save_patch_dists=True, save_tiffs=False,
        )
    raw_root = output / "anomaly_maps" / f"seed={SEED}" / product / "test/good"
    return scores, bank_s, query_s, raw_root, canonical


def compare(root, pending):
    output = pending.parent / "upstream-regression"
    output.mkdir()
    report = json.loads(pending.read_bytes())
    runtime = report["protocol"]["runtime"]
    device = torch.device(runtime["device"])
    threads = runtime["cpu_threads"]
    configure(device, threads)
    assets = verify_assets(root)
    register_sources(root)
    checks = []
    rows = report["queries"]
    selected = [rows[index] for index in sorted({0, len(rows) // 2})]
    transform = transforms.Compose([
        transforms.Resize((PC_SIDE, PC_SIDE), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    def patchcore_input(row):
        image, _ = load_image(row)
        return transform(image).unsqueeze(0)

    with threadpool_limits(limits=threads, user_api="blas"):
        pc = load_patchcore(root, assets, device, threads)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        pc.fit(patchcore_input(row) for row in report["references"])
        bank_file = Path(report["bank"]["path"]).parent / "patchcore_coreset_rows.npy"
        bank_core = np.load(bank_file, allow_pickle=False)
        coreset_equal = bool(np.array_equal(pc.featuresampler.rows, bank_core))
        upstream_dino_scores, dino_bank_s, dino_query_s, dino_raw, canonical = upstream_dino(
            root, assets, device, report, selected, output
        )

        for idx, row in enumerate(selected):
            adapter_file = pending.parent / row["npz"]["path"]
            if sha256_file(adapter_file) != row["npz"]["sha256"]:
                raise ValueError(f"Adapter artifact fingerprint mismatch: {row['id']}")
            pc_input = patchcore_input(row)
            with patch.object(
                pc.anomaly_segmentor, "convert_to_segmentation", wraps=pc.anomaly_segmentor.convert_to_segmentation
            ) as segmentation:
                pc_scores, _ = pc._predict(pc_input)
                pc_1nn = segmentation.call_args.args[0][0].copy()
            with torch.inference_mode():
                embeddings = np.asarray(pc.embed(pc_input.to(device)))
            pc_5nn, _ = pc.anomaly_scorer.nn_method.run(5, embeddings)
            pc_5nn = pc_5nn.reshape(*pc_1nn.shape, 5)
            dino_file = dino_raw / f"{idx:04d}.npy"
            dino_map = np.load(dino_file, allow_pickle=False)
            dino_score = upstream_dino_scores[f"good/{idx:04d}.png"]
            pc_file = output / f"pc-upstream-{idx:04d}.npz"
            np.savez(pc_file, patchcore_1nn=pc_1nn, patchcore_5nn=pc_5nn)
            expected = selection_maps(dino_map, pc_5nn)
            with np.load(adapter_file, allow_pickle=False) as actual:
                check = {
                    "id": row["id"],
                    "patchcore_1nn_max_abs_diff": absolute_difference(actual["pc_neighbors"][:, :, 0], pc_1nn),
                    "patchcore_5nn_max_abs_diff": absolute_difference(actual["pc_neighbors"], pc_5nn),
                    "dino_map_max_abs_diff": absolute_difference(actual["dino_raw"], dino_map),
                    "patchcore_score_abs_diff": abs(row["scores"]["PatchCore224"] - float(pc_scores[0])),
                    "dino_score_abs_diff": abs(row["scores"]["AnomalyDINO672"] - float(dino_score)),
                    "scores_upstream": {"PatchCore224": float(pc_scores[0]), "AnomalyDINO672": float(dino_score)},
                    "scores_adapter": row["scores"],
                    "order_equal": {
                        arm: bool(np.array_equal(actual[f"{arm}_order"], expected[f"{arm}_order"]))
                        for arm in ("dino192", "pc_map_1", "pc_map_5")
                    },
                    "upstream_arrays": {
                        str(path.relative_to(output)): sha256_file(path) for path in (pc_file, dino_file)
                    },
                    "adapter_arrays_sha256": row["npz"]["sha256"],
                }
            checks.append(check)

    passing = coreset_equal and all(
        row["patchcore_1nn_max_abs_diff"] <= 1e-5
        and row["patchcore_5nn_max_abs_diff"] <= 1e-5
        and row["patchcore_score_abs_diff"] <= 1e-5
        and row["dino_map_max_abs_diff"] <= 1e-7
        and row["dino_score_abs_diff"] <= 1e-7
        and all(row["order_equal"].values())
        for row in checks
    )
    summary = {
        "passed": passing, "device": device.type, "protocol_sha256": report["protocol_sha256"],
        "reference_ids": [row["id"] for row in report["references"]],
        "patchcore_same_coreset_rows": coreset_equal,
        "dino_canonical_inputs": canonical,
        "dino_upstream_bank_s": dino_bank_s, "dino_upstream_queries_s": dino_query_s,
        "checks": checks,
        "diff_tolerance": {"patchcore": 1e-5, "dino": 1e-7},
        "upstream_changes": {
            "patchcore": "Pinned local checkpoint and 224 square input applied before the official calls",
            "anomalydino": "Pinned local checkpoint, ordered 672 square PNG fixture, scoped CPU timing sync",
        },
    }
    (output / "verification.json").write_bytes(json_bytes(summary))
    if not passing:
        raise RuntimeError("Pinned upstream comparison failed; inspect verification.json")
    print(f"Upstream regression passed on {len(checks)} queries and {len(report['references'])} references", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    compare(args.assets, args.manifest)
