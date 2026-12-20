"""Build the independent Real-IAD E001 normal banks with the frozen Qwen vision tower."""

import argparse
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import PIL
from PIL import Image
from safetensors.torch import save_file
import torch

from bank.assets import AP192, FIELDS, MERGER, METHODS, MODEL_REVISION, P61, TAPS, tensor_hash
from bank.policy import fit
from bank.router import FEATURE_DIM, PATCH_DIM
from e007.features import leave_image_out, local_stats, loo_distances, normalize, unit_rows
from ivt.model import Host
from ivt.route import Arm
from ivt.spec import PROMPT, RUNS, put, sha

from .asset import ARCHIVE, RECIPE, SCHEMA, read_bank_manifest
from .sources import (
    BINARY_CAL_SHA, BUDGETS, CATALOG_SHA, CELLS, DATASET, EDGE, GRID, LOCK_SHA, REVISION,
    digest, locked_products, member_sources,
)


def original(archive, member):
    raw = archive.read(member["image_member"])
    if hashlib.sha256(raw).hexdigest() != member["source_sha256"]:
        raise ValueError(f"changed archive member: {member['view_id']}")
    with Image.open(io.BytesIO(raw)) as source:
        if (source.format != "JPEG" or source.size != (1024, 1024)
                or getattr(source, "n_frames", 1) != 1 or source.getexif().get(274, 1) != 1):
            raise ValueError(f"unexpected original raster: {member['view_id']}")
        rgb = source.convert("RGB")
    pixels = hashlib.sha256(f"{rgb.width}x{rgb.height}\n".encode())
    pixels.update(rgb.tobytes())
    if pixels.hexdigest() != member["rgb_sha256"]:
        raise ValueError(f"changed decoded RGB: {member['view_id']}")
    return rgb


@torch.inference_mode()
def feature_rows(host, archive, member, method, *, merger):
    with original(archive, member) as image:
        tapped = []

        def on_merger(_module, _inputs, output):
            tapped.append(output)

        hook = host.vi.merger.register_forward_hook(on_merger) if merger else None
        try:
            arm = Arm(method, 3) if method != "full" else Arm("full")
            prepared = host.prepare(image, PROMPT, arm, edge=EDGE, check=True)
        finally:
            if hook is not None:
                hook.remove()
    if (prepared.shape != GRID or prepared.grid != [[1, 48, 48]] or prepared.ref_n != 0
            or prepared.query.shape != (CELLS, FEATURE_DIM)):
        raise ValueError("expected one 672x672 image and 576 Qwen merger rows")
    result = {}
    if merger:
        inverse = host.inverse(GRID)
        if len(tapped) != 1 or not torch.equal(tapped[0].index_select(0, inverse), prepared.query):
            raise ValueError("merger output restoration disagrees with original raster cell order")
        result["merger"] = prepared.query.cpu()
    for layer in TAPS.get(method, ()):
        raw = prepared.blocks[layer]
        if raw.shape != (4 * CELLS, PATCH_DIM) or not torch.isfinite(raw).all():
            raise ValueError(f"unexpected Qwen block {layer} patch geometry")
        result[f"layer{layer}"] = (
            raw.view(CELLS, 4, PATCH_DIM).index_select(0, prepared.inverse).view(-1, PATCH_DIM).cpu()
        )
    if any(t.dtype != torch.bfloat16 for t in result.values()):
        raise ValueError("captured normal bank must be raw BF16")
    return result


@torch.inference_mode()
def cross_bank_maps(normal, probes, device):
    """Merger nearest-normal maps on disjoint probes, with E006's FP32 block boundaries."""
    result = []
    for probe in probes:
        query = normalize(probe.to(device))
        best = query.new_full((CELLS,), -torch.inf)
        for block in normal.split(2048):
            best = torch.maximum(best, (query @ block.T).amax(1))
        result.append((1.0 - best.clamp(-1, 1)).cpu().numpy())
    return np.stack(result)[:, None, :]


def fit_maps(path, maps, names):
    stats = fit(maps)
    mapped = {name: [part.tolist() for part in pair] for name, pair in stats.items()}
    np.save(path, maps, allow_pickle=False)
    evidence = {"path": path.name, "sha256": sha(path), "shape": list(maps.shape), "order": names}
    return mapped, evidence


def existing(destination, category, sources, methods):
    record, manifest_sha = read_bank_manifest(destination / "bank.json", category)
    if (record["methods"] != methods or member_sources(record["references"]) != list(sources.references)
            or member_sources(record["calibration"]) != list(sources.calibration)
            or record["sha256"] != sha(destination / ARCHIVE)
            or (record["bank_merger_loo_sha256"] is not None
                and record["bank_merger_loo_sha256"] != sha(destination / "bank-merger-loo.npy"))
            or any(sha(destination / x["path"]) != x["sha256"] for x in record["maps"].values())):
        raise ValueError(f"existing bank differs from requested frozen build: {destination}")
    return manifest_sha


def build_product(host, root, category, sources, methods):
    destination = root / category
    if destination.exists():
        manifest_sha = existing(destination, category, sources, methods)
        print(f"{category} retained {manifest_sha}", flush=True)
        return
    wants_merger = P61 in methods or MERGER in methods
    capture = P61 if P61 in methods else AP192 if AP192 in methods else "full"
    fields = sorted({key for method in methods for key in FIELDS[method]} - {"window3"})
    current = {field: [] for field in fields}
    refs, calibration, probes, stats, maps = [], [], [], {}, {}
    with ZipFile(sources.references[0]["archive_path"]) as archive:
        for member in sources.references:
            rows = feature_rows(host, archive, member, capture, merger=wants_merger)
            for field in fields:
                current[field].append(rows[field])
            refs.append({**member, "features": {k: tensor_hash(v) for k, v in rows.items()}})
        for member in sources.calibration:
            rows = feature_rows(host, archive, member, "full", merger=True)
            probes.append(rows["merger"])
            calibration.append({**member, "features": {"merger": tensor_hash(probes[-1])}})
    tensors = {field: torch.cat(images) for field, images in current.items()}
    del current
    with TemporaryDirectory(prefix=f".{category}-", dir=root) as temp:
        temp = Path(temp)
        if wants_merger:
            normal = unit_rows(tensors["merger"].to(host.device))
            loo = loo_distances(normal, rows=CELLS)
            tensors["window3"] = local_stats(loo, side=3, shape=GRID)
            np.save(temp / "bank-merger-loo.npy", loo.cpu().numpy(), allow_pickle=False)
            if MERGER in methods:
                matrix = cross_bank_maps(normal, probes, host.device)
                stats[MERGER], maps[MERGER] = fit_maps(
                    temp / "independent-merger-maps.npy", matrix, ["merger"]
                )
            del normal
        if P61 in methods:
            layers = [loo.cpu().numpy()]
            for layer in TAPS[P61]:
                z = normalize(tensors[f"layer{layer}"].to(host.device)).view(len(refs), 4 * CELLS, PATCH_DIM)
                layers.append(leave_image_out(z))
                del z
            stats[P61], maps[P61] = fit_maps(
                temp / "bank-p61-maps.npy", np.stack(layers, axis=1), ["merger", "layer8", "layer16", "layer24"]
            )

        source_manifest_sha = digest([member_sources(refs), member_sources(calibration)])
        path = temp / ARCHIVE
        save_file(tensors, path, metadata={"source_manifest_sha256": source_manifest_sha})
        record = {
            "schema": SCHEMA, "recipe": RECIPE, "dataset": DATASET, "dataset_revision": REVISION,
            "category": category, "partition": "train-bank", "revision": MODEL_REVISION,
            "edge": EDGE, "shape": GRID, "budgets": BUDGETS, "methods": methods,
            "source_lock_sha256": LOCK_SHA, "source_catalog_sha256": CATALOG_SHA,
            "binary_calibration_sha256": BINARY_CAL_SHA if calibration else None,
            "host_assets_sha256": sha(RUNS / "provenance/assets.json"),
            "torch_version": torch.__version__, "pillow_version": PIL.__version__,
            "file": ARCHIVE, "sha256": sha(path), "bytes": path.stat().st_size,
            "fields": {k: {"shape": list(v.shape), "sha": tensor_hash(v), "dtype": str(v.dtype),
                           "bytes": v.nbytes} for k, v in tensors.items()},
            "references": refs, "reference_order_sha256": digest(refs),
            "calibration": calibration, "calibration_order_sha256": digest(calibration),
            "source_manifest_sha256": source_manifest_sha, "stats": stats, "maps": maps,
            "bank_merger_loo_sha256": sha(temp / "bank-merger-loo.npy") if wants_merger else None,
        }
        put(temp / "bank.json", record)
        temp.rename(destination)
    print(f"{category} {len(refs)} references, {len(calibration)} normal probes, "
          f"{record['bytes']} bytes, manifest {sha(destination / 'bank.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=RUNS / "E003/real-s0/data")
    parser.add_argument("--binary-calibration", type=Path, default=RUNS / "E002/real-design/calibration_images.jsonl")
    parser.add_argument("--category", action="append", help="repeat to limit products, defaults to all 24")
    parser.add_argument("--method", action="append", choices=METHODS, help="repeat to limit arms, defaults to all three")
    args = parser.parse_args()
    methods = [method for method in METHODS if method in (args.method or METHODS)]
    output = args.output.resolve()
    if (RUNS / "E001/realbank").resolve() not in output.parents:
        raise ValueError("use a private build directory under IVT_RUNS/E001/realbank")
    sources = locked_products(args.data, args.binary_calibration, args.category, include_calibration=MERGER in methods)
    host = Host()
    output.mkdir(parents=True, exist_ok=True)
    for category, members in sources.items():
        build_product(host, output, category, members, methods)


if __name__ == "__main__":
    main()
