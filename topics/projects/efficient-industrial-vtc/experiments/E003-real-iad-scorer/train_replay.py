"""Replay each saved S0 seed-42 epoch on the frozen train and validation caches."""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import sys

import torch

from analysis4096.sources import load_chain, read_logits
from blocks import HEADS
from curve_metrics import DATA, FINAL, OBSERVED_EPOCHS, check
from s0 import fit4096
from s0.materialized import load_split
from s0.recipe4096 import Recipe4096
from s0.records import canonical, read_json, sha_bytes, sha_file


SPLIT = {"normal": 1367, "visible": 1365, "invisible": 1364}
REPLAY = "train-replay-v1"


def inputs(home):
    recipe = Recipe4096()
    dev, chain, proof = load_chain(home, FINAL, DATA)
    cache = load_split(home / "cache", "train", proof["training_cache_sha256"])
    train = fit4096.Split.from_cache(cache, recipe.train_views)
    fit4096.validate_design(train, dev.split, recipe.category_count)
    check(Counter(train.visibility) == SPLIT and train.census()["positive_cells"] == 9757,
          "training population changed")
    return train, dev.split, chain, proof


def checkpoints(train, chain):
    census = train.census()
    for name in HEADS:
        epochs = []
        for _, by_head in chain:
            block = by_head[name]
            check(block.run["train"] == train.provenance and block.run["training_census"] == census
                  and block.run["head"] == name and block.run["positive_weight"] == 20,
                  "training features, head, class weight or labels changed")
            for row in block.summary["epochs"]:
                epochs.append(row["epoch"])
                yield name, block, row
        check(tuple(epochs) == OBSERVED_EPOCHS, "missing or duplicated saved epoch")


def identity(name, block, row):
    return dict(head=name, epoch=row["epoch"], step=row["step"], model_sha256=row["model"]["sha256"],
                run_sha256=block.hashes["run"], summary_sha256=block.hashes["summary"],
                design_logits_sha256=row["validation"]["logits_sha256"])


@torch.no_grad()
def forward(head, split, device):
    scores = torch.empty_like(split.coverage)
    bs = Recipe4096().batch_size
    for start in range(0, len(split.ids), bs):
        window = slice(start, start + bs)
        scores[window].copy_(head(split.rows[window].to(device), fit4096.TRAIN_GRID))
    check(torch.isfinite(scores).all().item(), "nonfinite replay output")
    return scores.contiguous()


def payload(scores):
    return scores.numpy().astype("<f4", copy=False).tobytes()


def verified_design(scores, block, row):
    check(sha_bytes(payload(scores)) == row["validation"]["logits_sha256"]
          and torch.equal(scores, read_logits(block, row, scores.shape)),
          "validation logits differ from the original GPU run")


def job_directory(launcher, ident, gpu):
    folder = launcher / "jobs" / ident
    check(ident and folder.resolve() == folder and folder.parent == launcher / "jobs"
          and folder.name == ident and folder.is_dir(), "invalid replay job directory")
    req = read_json(folder / "request.json")
    check(req["run_id"] == ident and req["device"] == gpu and req["stage"] == "train_replay"
          and req["cmd"][-3:] == ["-m", "train_replay", ident], "wrong launcher job")
    return folder


def main():
    launcher = Path(os.environ["S0_RUNS"])
    gpu = os.environ.get("IVT_GPU", "")
    check(len(sys.argv) == 2 and launcher.is_absolute() and launcher == launcher.resolve()
          and launcher.name == "launcher" and launcher.parent.name == REPLAY
          and (launcher / "jobs").is_dir() and gpu.startswith("GPU-")
          and gpu == os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.device_count() == 1,
          "launch via gpu_run.py in a separate train-replay-v1/launcher directory")
    folder = job_directory(launcher, sys.argv[1], gpu)
    device = torch.device("cuda:0")
    runtime = fit4096._configure(device)
    home = launcher.parent.parent
    train, dev, chain, proof = inputs(home)
    out = folder / "scores"
    out.mkdir()
    records = []
    for name, block, row in checkpoints(train, chain):
        meta = identity(name, block, row)
        check(runtime == block.run["runtime"], "runtime differs from the original GPU run")
        head = fit4096._restore_epoch(block.directory, block.hashes["run"], row, name, device)
        verified_design(forward(head, dev, device), block, row)
        logits = forward(head, train, device)
        if row["epoch"] == 4:
            check(torch.equal(logits, forward(head, train, device)), "repeated train replay disagrees")
        raw = payload(logits)
        digest = sha_bytes(raw)
        with (out / f"{name}-{row['epoch']:03d}-{digest}.f32le").open("xb") as output:
            output.write(raw)
        records.append(dict(meta, train_logits_sha256=digest))
        print(name, row["epoch"], "validation=exact", digest, flush=True)
    result = dict(schema=REPLAY, job=folder.name, gpu=gpu, runtime=runtime, train=proof["training_cache_sha256"],
                  design=proof["design_cache_sha256"], final=FINAL, data=DATA,
                  source=sha_file(Path(__file__)), records=records)
    receipt = canonical(result)
    with (out / "receipt.json").open("xb") as output:
        output.write(receipt)
    print(canonical(dict(receipt_sha256=sha_bytes(receipt), count=len(records))).decode(), end="")


if __name__ == "__main__":
    main()
