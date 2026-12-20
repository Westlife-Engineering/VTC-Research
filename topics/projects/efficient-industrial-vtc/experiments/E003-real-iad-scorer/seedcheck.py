"""Fit and replay one arm of the fixed 20-epoch E003 S0 seed check."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import torch

import adaptive
from s0 import fit4096
from s0.materialized import load_split
from s0.metrics4096 import baselines, evaluate
from s0.recipe4096 import Recipe4096
from s0.records import canonical, code_fingerprint, sha_bytes, sha_file

HERE = Path(__file__).resolve().parent
DIRECTORY = "seed-sensitivity-v1"
SCHEMA = "e003-s0-seed-sensitivity-v1"
SEEDS = (43, 44)
HEADS = fit4096.HEADS
EPOCHS = Recipe4096().epochs
CACHE_DIGESTS = {
    "train": "9b829839c23853274bd40e915165f88df091b66970bd39a887f59bba62261785",
    "design": "adae936f051dccd2e3580519571e797b4860df244c3108829e1a815d4d5e9ef8",
}


def options(parser):
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--kind", required=True, choices=HEADS)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--train-sha256", required=True)
    parser.add_argument("--design-sha256", required=True)
    parser.add_argument("--resume", action="store_true")
    return parser


def check_layout(launcher, cache, train, design):
    if (not launcher.is_absolute() or launcher != launcher.resolve()
            or launcher.name != "launcher" or launcher.parent.name != DIRECTORY
            or launcher.is_relative_to(HERE.parents[4])):
        raise ValueError(f"set S0_RUNS to the absolute {DIRECTORY}/launcher directory for this stage")
    root = launcher.parent
    if (cache != root.parent / "cache" or cache != cache.resolve()
            or (train, design) != (CACHE_DIGESTS["train"], CACHE_DIGESTS["design"])):
        raise ValueError("pass the absolute original S0 cache path and locked train and design SHA-256 digests")
    return root


def arm_directory(root, seed, head):
    return root / "fit" / f"seed-{seed}" / head


def winner(block):
    return min((row for _, row in block.validations),
               key=lambda row: (row["validation"]["loss"], row["epoch"]))


def receipt(block, seed, gpu_uuid):
    row = winner(block)
    return {
        "schema": SCHEMA, "seed": seed, "head": block.run["head"], "gpu_uuid": gpu_uuid,
        "selected": adaptive.selection(block, block.directory, row),
        "replay": {"exact_logits": True, "exact_loss": True,
                   "metrics_sha256": sha_bytes(canonical(row["validation"]["metrics"]))},
    }


def fit_and_replay(directory, train, design, *, kind, recipe, device, gpu_uuid, resume, invocation):
    output = fit4096.run_training(
        directory, train, design, kind=kind, smoke=False, device=device,
        evaluate=evaluate, baselines=baselines, recipe=recipe, resume=resume, invocation=invocation,
    )
    block = adaptive.collect(directory, recipe.epochs, None, recipe=recipe, code=code_fingerprint(),
                             pinned_summary=output["summary_sha256"])
    row = winner(block)
    adaptive.verify_replay(block.run, block.run_sha256, directory, row, design, device, evaluate, recipe)
    return receipt(block, recipe.seed, gpu_uuid)


def main(argv=None):
    args = options(argparse.ArgumentParser(description=__doc__, allow_abbrev=False)).parse_args(argv)
    launcher = Path(os.environ["S0_RUNS"])
    root = check_layout(launcher, args.cache, args.train_sha256, args.design_sha256)
    if not (launcher / "jobs").is_dir():
        raise ValueError("launch this stage with gpu_run.py and the independent jobs directory")
    gpu_uuid = os.environ.get("IVT_GPU", "")
    if (not gpu_uuid.startswith("GPU-") or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_uuid
            or not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise ValueError("seed check requires the one GPU leased by gpu_run.py")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    recipe = Recipe4096(seed=args.seed)
    directory = arm_directory(root, args.seed, args.kind)
    lock = root / "inputs" / f"seed-{args.seed}-{args.kind}.json"
    identity = {
        "schema": SCHEMA, "seed": args.seed, "head": args.kind, "gpu_uuid": gpu_uuid,
        "cache": str(args.cache), "cache_digests": CACHE_DIGESTS,
        "worker_sha256": sha_file(HERE / "seedcheck.py"), "fit_sha256": code_fingerprint(),
        "adaptive_sha256": sha_file(HERE / "adaptive.py"), "gate_sha256": sha_file(HERE / "valgate.py"),
    }
    if args.resume and not lock.is_file():
        raise ValueError("resume requires the arm's original input and GPU record")
    if args.resume != (directory / "run.json").is_file():
        raise ValueError("use --resume for an existing fit with its original GPU")
    lock.parent.mkdir(parents=True, exist_ok=True)
    adaptive.publish(lock, identity)
    command = [sys.executable, "-B", "-m", "seedcheck", *(sys.argv[1:] if argv is None else argv)]
    started = time.perf_counter()
    train = fit4096.Split.from_cache(load_split(args.cache, "train", args.train_sha256), recipe.train_views)
    train_seconds = time.perf_counter() - started
    started = time.perf_counter()
    design = fit4096.Split.from_cache(load_split(args.cache, "design", args.design_sha256), recipe.design_views)
    invocation = {"command": command, "cwd": str(HERE), "gpu_uuid": gpu_uuid,
                  "cache_load_seconds": {"train": train_seconds, "design": time.perf_counter() - started}}
    result = fit_and_replay(directory, train, design, kind=args.kind, recipe=recipe,
                            device=torch.device("cuda:0"), gpu_uuid=gpu_uuid,
                            resume=args.resume, invocation=invocation)
    output = adaptive.publish(directory / "seed-receipt.json", result)
    print(canonical({"seed": args.seed, "head": args.kind, "receipt_sha256": output}).decode(), end="")


if __name__ == "__main__":
    main()
