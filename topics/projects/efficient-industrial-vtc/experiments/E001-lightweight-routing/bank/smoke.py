"""Replay live E006 bank inputs and compare K=192 selectors with frozen raw orders."""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image
import torch

from .assets import AP192, LEGACY_ROOT, MERGER, METHODS, P61, legacy_indexes, tensor_hash, verified_json
from .native import E006, RUN_ROOT
from .router import BankRouter, capture_blocks


SOURCE = Path.home() / "vtc-assets/baseline-sources/gpu41-official/S2Prune"
MODEL = Path.home() / "vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct"
DATASETS = ("KSDD2", "MVTec", "VisA")


def _verified_raw(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"input bytes changed: {path}")
    return data


def _ap_indices():
    historical = json.loads((E006 / "results/execution.json").read_bytes())
    out = {}
    for dataset in DATASETS:
        source = historical["files"][f"test-{dataset}"]
        manifest = verified_json(source["uri"].removeprefix("ssh://gpu41"), source["sha256"])
        relative = f"runs/{manifest['run_id']}/index.json"
        _, expected = manifest["members"][relative]
        out[dataset] = verified_json(LEGACY_ROOT / relative, expected)
    return out


def _samples(all_cohort):
    assets, replay = legacy_indexes()
    pointer = replay["files"]["oracle.json.gz"]
    oracle = json.loads(gzip.decompress(_verified_raw(pointer["path"], pointer["sha256"])))
    order = assets["timing"]["warm"] + assets["timing"]["timed"]
    inventory = {}
    for ds in DATASETS:
        record = assets["data"]["archives"][ds]["manifest"]
        inventory.update({r["id"]: r for r in verified_json(record["path"], record["sha256"])})
    if not all_cohort:
        # Coverage uses route labels only and preserves frozen product/image membership.
        groups = {}
        for row in order:
            source, sid = row["source"], row["id"]
            action = oracle[sid]["methods"][P61]["route"]["action"]
            key = (source, action) if source == "KSDD2" else source
            groups.setdefault(key, row)
        order = list(groups.values())
    indices = _ap_indices()
    for row in order:
        sid, dataset = row["id"], row["source"]
        sample = inventory[sid]
        raw = indices[dataset][sid]
        original = json.loads(gzip.decompress(_verified_raw(raw["path"], raw["sha"])))
        if ((sample["sha256"], sample["source"], sample["category"]) !=
                (row["sha"], dataset, row["category"]) or original["id"] != sid):
            raise ValueError("sample identity drift")
        yield sample, oracle[sid], original["outputs"][AP192]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--all-cohort", action="store_true")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(RUN_ROOT):
        parser.error(f"output must be under {RUN_ROOT}")
    if torch.cuda.device_count() != 1:
        raise ValueError("bind the run to one verified idle CUDA device")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path.insert(0, str(SOURCE))
    from s2prune import qwen

    started = perf_counter()
    model, processor, _ = qwen.load_model(str(MODEL), attention_implementation="sdpa")
    torch.cuda.synchronize()
    model_load = perf_counter() - started
    started = perf_counter()
    samples = list(_samples(args.all_cohort))
    evidence_read = perf_counter() - started
    products = {(s["source"], s["category"]) for s, _, _ in samples}
    routers, setup = {}, {}
    for arm in METHODS:
        started = perf_counter()
        routers[arm] = BankRouter.legacy_many(arm, products)
        setup[arm] = dict(seconds=perf_counter() - started,
                          cpu_pinned_bytes=sum(router.bank.nbytes for router in routers[arm].values()),
                          products={f"{ds}/{cat}": router.bank.nbytes
                                    for (ds, cat), router in routers[arm].items()})
    run_info = dict(torch=torch.__version__, cuda=torch.version.cuda,
                    model_revision=next(iter(routers[P61].values())).bank.revision,
                    vision_attention=type(model.visual.blocks[0].attn).__name__,
                    gpu=torch.cuda.get_device_name(), visible_device=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    cpu_affinity=sorted(os.sched_getaffinity(0)), model_load_seconds=model_load,
                    evidence_read_seconds=evidence_read, preload=setup)
    print(json.dumps(run_info, allow_nan=False), flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    count = 0
    with args.output.open("x") as out, torch.inference_mode():
        for sample, oracle, old_ap in samples:
            sid = sample["id"]
            device = model.device
            raw = _verified_raw(sample["image_path"], sample["sha256"])
            with Image.open(io.BytesIO(raw)) as original:
                image = original.convert("RGB")
            if tensor_hash(torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)) != sample["pixel_sha"]:
                raise ValueError(f"decoded pixels changed: {sid}")
            visual_input_hashes = []
            handle = model.visual.register_forward_pre_hook(
                lambda _module, values: visual_input_hashes.append(tensor_hash(values[0]))
            )
            try:
                with image, capture_blocks(model.visual, P61) as blocks:
                    prep = qwen.prepare_input(model, processor, sample["prompt"], image, 576)
            finally:
                handle.remove()
            if not torch.equal(prep.input_ids[0].cpu(), torch.tensor(oracle["mapping"]["input_ids"])):
                raise ValueError(f"Qwen chat IDs changed: {sid}")
            for a, b in (
                (tensor_hash(prep.visual_tokens), oracle["mapping"]["visual_hash"]),
                (tensor_hash(prep.position_ids), oracle["mapping"]["position_hash"]),
                (visual_input_hashes[0], oracle["mapping"]["input_hash"]),
                (prep.image_grid_thw.tolist(), oracle["mapping"]["grid"]),
            ):
                if a != b:
                    raise ValueError(f"visual inputs or RoPE changed: {sid}, {a} vs {b}")
            permutation = model.visual.get_window_index(prep.image_grid_thw.cpu())[0].argsort().to(device)
            key = sample["source"], sample["category"]
            for method in METHODS:
                both = {}
                for k in (192, 72):
                    selected, metadata = routers[method][key].route(
                        prep.visual_tokens, shape=(24, 24), k=k, blocks=blocks,
                        inverse_window=permutation, trace=True,
                    )
                    observed = selected.tolist()
                    assert selected.dtype == torch.long and selected.device == device
                    assert observed == sorted(set(observed)) and len(observed) == k
                    assert observed == sorted(metadata["selection_order"])
                    both[k] = metadata
                if method == AP192:
                    assert both[192]["selection_order"] == old_ap["selection_order"], sid
                    assert both[72]["selection_order"] == old_ap["selection_order"][:72], sid
                if method == P61:
                    p61 = oracle["methods"][P61]
                    actual = both[192]
                    assert actual["maps_sha"] == oracle["maps_sha"], sid
                    assert actual["selection_order"] == p61["endpoint"]["selection_order"], sid
                    for field in ("action", "branch", "x", "steps", "prefixes"):
                        assert actual.get(field) == p61["route"].get(field), (sid, field, actual, p61)
                    for field, value in actual["signals"].items():
                        assert value == oracle["signals"][field], (sid, field, value, oracle["signals"][field])
                out.write(json.dumps(dict(id=sid, method=method, by_budget=both), allow_nan=False) + "\n")
                out.flush()
                count += 1
            print(f"verified {sid}", flush=True)
    torch.cuda.synchronize()
    run_info.update(images=len(samples), method_pairs=count, checks_seconds=perf_counter() - started,
                    peak_gpu_allocated=torch.cuda.max_memory_allocated(),
                    peak_gpu_reserved=torch.cuda.max_memory_reserved())
    with args.output.with_suffix(".meta.json").open("x") as out:
        json.dump(run_info, out, allow_nan=False, indent=2)
        out.write("\n")
    print(f"{len(samples)} images, {count} method pairs", flush=True)


if __name__ == "__main__":
    main()
