#!/usr/bin/env python3
"""Score one E006 product with frozen PatchCore and AnomalyDINO banks."""
import argparse
import fcntl
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import faiss
import numpy as np
import PIL
import torch
import torchvision
from PIL import Image
from threadpoolctl import threadpool_limits
from torchvision import transforms

from expert_assets import (
    DATASETS, HERE, PHASES, fingerprint, json_bytes, load_image, read_manifest,
    register_sources, sha256_file, verify_assets,
)
from expert_maps import mean_top_one_percent, selection_maps


SEED = 42
PC_SIDE = 224
DINO_SIDE = 672
PC_SHAPE = (28, 28)
DINO_SHAPE = (48, 48)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def configure(device, threads):
    if not 1 <= threads <= 4:
        raise ValueError("Expert runs support one to four CPU threads per process")
    os.environ["XFORMERS_DISABLED"] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    faiss.omp_set_num_threads(threads)
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA device to each expert worker")


def strict_load(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_patchcore(root, assets, device, threads):
    from patchcore.common import FaissNN
    from patchcore.patchcore import PatchCore
    from patchcore.sampler import ApproximateGreedyCoresetSampler

    class RecordedCoreset(ApproximateGreedyCoresetSampler):
        def _compute_greedy_coreset_indices(self, features):
            self.rows = super()._compute_greedy_coreset_indices(features)
            return self.rows

    checkpoint = assets["weights"]["patchcore"]
    expected = torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1.url
    if checkpoint["url"] != expected:
        raise ValueError("Unexpected TorchVision Wide ResNet checkpoint URL")
    backbone = strict_load(torchvision.models.wide_resnet50_2(weights=None), root / "weights" / checkpoint["file"])
    sampler = RecordedCoreset(0.10, device, number_of_starting_points=10, dimension_to_project_features_to=128)
    model = PatchCore(device)
    model.load(
        backbone=backbone,
        layers_to_extract_from=["layer2", "layer3"],
        device=device,
        input_shape=(3, PC_SIDE, PC_SIDE),
        pretrain_embed_dimension=1024,
        target_embed_dimension=1024,
        patchsize=3,
        patchstride=1,
        anomaly_score_num_nn=1,
        featuresampler=sampler,
        nn_method=FaissNN(False, threads),
    )
    return model.eval()


def load_dino(root, assets, device):
    from dinov2.hub.backbones import dinov2_vits14
    from src.backbones import DINOv2Wrapper

    def local_hub(repository, name):
        if (repository, name) != ("facebookresearch/dinov2", "dinov2_vits14"):
            raise ValueError(f"Unexpected DINOv2 hub request: {(repository, name)}")
        checkpoint = root / "weights" / assets["weights"]["dinov2"]["file"]
        return strict_load(dinov2_vits14(pretrained=False), checkpoint)

    with patch.object(torch.hub, "load", local_hub):
        return DINOv2Wrapper("dinov2_vits14", device, smaller_edge_size=DINO_SIDE)


def patchcore_inputs(rgb):
    prep = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return prep(rgb.resize((PC_SIDE, PC_SIDE), Image.Resampling.BILINEAR)).unsqueeze(0)


@torch.inference_mode()
def patchcore_embedding(model, rgb):
    inputs = patchcore_inputs(rgb).to(model.device)
    rows, shapes = model._embed(inputs, provide_patch_shapes=True)
    features = np.ascontiguousarray(rows, dtype=np.float32)
    if tuple(shapes[0]) != PC_SHAPE or features.shape != (PC_SHAPE[0] * PC_SHAPE[1], 1024):
        raise ValueError("Unexpected PatchCore patch geometry")
    return features


@torch.inference_mode()
def dino_embedding(model, rgb):
    image = rgb.resize((DINO_SIDE, DINO_SIDE), Image.Resampling.BICUBIC)
    inputs, shape = model.prepare_image(image)
    features = np.ascontiguousarray(model.extract_features(inputs), dtype=np.float32)
    if tuple(shape) != DINO_SHAPE or features.shape != (DINO_SHAPE[0] * DINO_SHAPE[1], 384):
        raise ValueError("Unexpected DINOv2 patch geometry")
    return features


def make_index(features):
    if not np.isfinite(features).all():
        raise ValueError("Non-finite reference features")
    index = faiss.IndexFlatL2(features.shape[1])
    index.add(features)
    return index


def runtime_info(device, threads):
    detail = dict(
        python=platform.python_version(), torch=str(torch.__version__),
        torchvision=torchvision.__version__, numpy=np.__version__, pillow=PIL.__version__,
        faiss=faiss.__version__, cpu_threads=threads, device=device.type,
        cuda=torch.version.cuda if device.type == "cuda" else None,
        cudnn=torch.backends.cudnn.version() if device.type == "cuda" else None,
        accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )
    return detail


def protocol_info(assets, runtime):
    return {
        "assets": assets,
        "adapter_sha256": {
            name: sha256_file(HERE / name)
            for name in ("expert.py", "expert_assets.py", "expert_maps.py", "expert_verify.py")
        },
        "runtime": runtime,
        "input": {"decode": "Pillow RGB, stored orientation", "normalize": [MEAN, STD]},
        "patchcore": {
            "size": [PC_SIDE, PC_SIDE], "resize": "direct bilinear",
            "layers": ["layer2", "layer3"], "embed_dimensions": [1024, 1024],
            "patch_size": 3, "stride": 1, "coreset": "official ApproximateGreedyCoresetSampler",
            "coreset_fraction": 0.10, "seed": SEED, "start_points": 10, "projection_dim": 128,
            "search": "CPU IndexFlatL2, squared L2, query k=5",
            "readout": "maximum of 1-NN raw patch distances",
        },
        "anomalydino": {
            "size": [DINO_SIDE, DINO_SIDE], "resize": "direct bicubic",
            "layers": "last block, normalized patch features, no class token",
            "masking": False, "rotation": False,
            "search": "CPU IndexFlatL2, features L2 normalized, squared distance divided by 2",
            "readout": "mean of 23 largest raw patch distances",
        },
        "selection": {
            "grid": [24, 24], "keep": 192, "tie_break": "smaller row-major index",
            "dino192": "non-overlapping 2x2 max pool",
            "pc_map_1": "area weighted mean of squared 1-NN patch distances",
            "pc_map_5": "area weighted mean of mean squared 5-NN patch distances",
        },
        "math": {"dtype": "float32", "tf32": False, "xformers": False, "batch": 1},
    }


def build_bank(temporary, binding, references, pc, dino):
    started = perf_counter()
    pc_rows, dino_rows, checked = [], [], []
    pc_wall, dino_wall = 0., 0.
    for row in references:
        image, meta = load_image(row)
        checked.append(meta)
        stamp = perf_counter()
        pc_rows.append(patchcore_embedding(pc, image))
        pc_wall += perf_counter() - stamp
        stamp = perf_counter()
        dino_rows.append(dino_embedding(dino, image))
        dino_wall += perf_counter() - stamp
    stamp = perf_counter()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    with torch.no_grad():
        pc_coreset = pc.featuresampler.run(np.concatenate(pc_rows, axis=0))
    coreset_rows = pc.featuresampler.rows
    faiss.write_index(make_index(pc_coreset), str(temporary / "patchcore.index"))
    np.save(temporary / "patchcore_coreset_rows.npy", coreset_rows, allow_pickle=False)
    pc_index_s = perf_counter() - stamp
    stamp = perf_counter()
    dino_bank = np.concatenate(dino_rows, axis=0)
    faiss.normalize_L2(dino_bank)
    faiss.write_index(make_index(dino_bank), str(temporary / "dino.index"))
    dino_index_s = perf_counter() - stamp
    filenames = ("patchcore.index", "patchcore_coreset_rows.npy", "dino.index")
    bank = {
        "binding": binding,
        "binding_sha256": fingerprint(binding),
        "references": checked,
        "files": {
            name: {"sha256": sha256_file(temporary / name), "bytes": (temporary / name).stat().st_size}
            for name in filenames
        },
        "shapes": {"patchcore": list(pc_coreset.shape), "dino": list(dino_bank.shape)},
        "timings_s": {
            "wall": perf_counter() - started,
            "patchcore_reference_encode": pc_wall, "dino_reference_encode": dino_wall,
            "patchcore_index": pc_index_s, "dino_index": dino_index_s,
        },
    }
    (temporary / "bank.json").write_bytes(json_bytes(bank))


def freeze_bank(root, dataset, phase, product, references, protocol_hash, pc, dino):
    bank_home = root / "banks" / ("smoke" if phase == "smoke" else "formal") / dataset
    bank_home.mkdir(parents=True, exist_ok=True)
    source = bank_home / product
    binding = {
        "dataset": dataset, "product": product, "protocol_sha256": protocol_hash,
        "references": [
            {key: row[key] for key in ("id", "sha256", "pixel_sha")} for row in references
        ],
    }
    with (bank_home / f"{product}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reused = source.exists()
        if not reused:
            with tempfile.TemporaryDirectory(dir=bank_home, prefix=f".{product}-") as staging:
                temp = Path(staging)
                build_bank(temp, binding, references, pc, dino)
                temp.rename(source)
        bank_path = source / "bank.json"
        bank = json.loads(bank_path.read_bytes())
        if bank["binding"] != binding or bank["binding_sha256"] != fingerprint(binding):
            raise ValueError(f"Frozen bank configuration or reference order drift: {source}")
        if reused:
            for row in references:
                if sha256_file(row["path"]) != row["sha256"]:
                    raise ValueError(f"Frozen reference image bytes drift: {row['id']}")
        for name, record in bank["files"].items():
            path = source / name
            if path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
                raise ValueError(f"Frozen bank bytes drift: {path}")
        indexes = {
            name: faiss.read_index(str(source / f"{name}.index"))
            for name in ("patchcore", "dino")
        }
    expected = {
        "patchcore": [int(len(references) * PC_SHAPE[0] * PC_SHAPE[1] * 0.10), 1024],
        "dino": [len(references) * DINO_SHAPE[0] * DINO_SHAPE[1], 384],
    }
    for name, index in indexes.items():
        if [index.ntotal, index.d] != expected[name] or expected[name] != bank["shapes"][name]:
            raise ValueError(f"Unexpected {name} bank shape: {source}")
    if indexes["patchcore"].ntotal < 5:
        raise ValueError("PatchCore bank contains fewer than five neighbors")
    return indexes, {
        "path": str(bank_path), "sha256": sha256_file(bank_path), "reused": reused, **bank,
    }


def score_query(row, pc, dino, indexes):
    timings = {}
    stamp = perf_counter()
    image, meta = load_image(row)
    timings["load_rgb"] = perf_counter() - stamp

    stamp = perf_counter()
    pc_features = patchcore_embedding(pc, image)
    timings["patchcore_encode"] = perf_counter() - stamp
    stamp = perf_counter()
    pc_distances, pc_ids = indexes["patchcore"].search(pc_features, 5)
    pc_distances = pc_distances.reshape(*PC_SHAPE, 5)
    timings["patchcore_search"] = perf_counter() - stamp

    stamp = perf_counter()
    dino_features = dino_embedding(dino, image)
    timings["dino_encode"] = perf_counter() - stamp
    stamp = perf_counter()
    faiss.normalize_L2(dino_features)
    dino_distances, dino_ids = indexes["dino"].search(dino_features, 1)
    dino_distances = dino_distances.reshape(DINO_SHAPE) / 2
    timings["dino_search"] = perf_counter() - stamp
    if (pc_ids < 0).any() or (dino_ids < 0).any():
        raise ValueError(f"FAISS returned missing neighbors for {row['id']}")

    stamp = perf_counter()
    arrays = {
        "dino_raw": dino_distances,
        "pc_neighbors": pc_distances,
        "dino_neighbor_ids": dino_ids.reshape(DINO_SHAPE).astype(np.int32),
        "pc_neighbor_ids": pc_ids.reshape(*PC_SHAPE, 5).astype(np.int32),
    }
    arrays.update(selection_maps(dino_distances, pc_distances))
    scores = {
        "PatchCore224": float(pc_distances[:, :, 0].max()),
        "AnomalyDINO672": mean_top_one_percent(dino_distances),
    }
    timings["map_select_readout"] = perf_counter() - stamp
    return {**meta, "scores": scores, "timings_s": timings}, arrays


def run(args):
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory must be empty for a new attempt: {output}")
    device = torch.device(args.device)
    configure(device, args.threads)
    root = args.assets.resolve(strict=True)
    manifest = read_manifest(args.manifest.resolve(strict=True), args.dataset, args.phase)
    started = perf_counter()
    assets = verify_assets(root)
    register_sources(root)
    runtime = runtime_info(device, args.threads)
    protocol = protocol_info(assets, runtime)
    protocol_hash = fingerprint(protocol)
    with threadpool_limits(limits=args.threads, user_api="blas"):
        stamp = perf_counter()
        pc = load_patchcore(root, assets, device, args.threads)
        dino = load_dino(root, assets, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        model_load_s = perf_counter() - stamp
        stamp = perf_counter()
        indexes, bank = freeze_bank(
            root, args.dataset, args.phase, manifest["product"], manifest["references"], protocol_hash, pc, dino
        )
        bank_path_s = perf_counter() - stamp
        print(f"Bank ready: {bank['path']} (reused={bank['reused']}, {bank_path_s:.2f}s)", flush=True)

        arrays_root = output / "queries"
        arrays_root.mkdir()
        records = []
        for idx, row in enumerate(manifest["queries"]):
            stamp = perf_counter()
            record, arrays = score_query(row, pc, dino, indexes)
            file = arrays_root / f"{idx:06d}.npz"
            np.savez(file, **arrays)
            record["npz"] = {
                "path": str(file.relative_to(output)), "sha256": sha256_file(file), "bytes": file.stat().st_size,
            }
            record["timings_s"]["total_with_output"] = perf_counter() - stamp
            records.append(record)
            if idx == 0 or (idx + 1) % 25 == 0 or idx + 1 == len(manifest["queries"]):
                print(f"Queries complete: {idx + 1}/{len(manifest['queries'])} last={record['id']}", flush=True)

    result = {
        "schema": 1, "run_id": args.run_id,
        "dataset": args.dataset, "phase": args.phase, "product": manifest["product"],
        "input": {"path": str(args.manifest.resolve()), "sha256": sha256_file(args.manifest)},
        "references": bank["references"], "bank": bank, "queries": records,
        "protocol": protocol, "protocol_sha256": protocol_hash,
        "placement": {"hostname": platform.node(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "timings_s": {"model_load": model_load_s, "bank_build_or_reuse": bank_path_s, "before_regression": perf_counter() - started},
    }
    if device.type == "cuda":
        result["placement"]["max_memory_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        result["placement"]["max_memory_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    pending = output / "manifest.pending.json"
    pending.write_bytes(json_bytes(result))
    if args.phase == "smoke":
        command = [
            sys.executable, "-B", str(HERE / "expert_verify.py"),
            "--assets", str(root), "--manifest", str(pending),
        ]
        stamp = perf_counter()
        subprocess.run(command, check=True)
        evidence = output / "upstream-regression/verification.json"
        result["upstream_regression"] = {"path": str(evidence.relative_to(output)), "sha256": sha256_file(evidence)}
        result["timings_s"]["upstream_regression"] = perf_counter() - stamp
        pending.write_bytes(json_bytes(result))
    pending.replace(output / "manifest.json")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--run-id")
    return parser.parse_args()


if __name__ == "__main__":
    run(arguments())
