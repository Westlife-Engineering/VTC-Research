"""Direct within-process timing pair for VisionSelector's unconsumed soft branch."""
from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import timing
from .route import Arm
from .spec import RUNS, put, read, sha

original_pairs = timing.pairs


def requests():
    return {f"bisection.{p}.{d}.{j}": ["bisection", f"public-{j}", f"vs-{d}", p, "wall", "0"]
            for p in ("last","all") for d in (3,8) for j in range(4)}


def save():
    data = requests()
    for stem, tasks in [("bisection", data)] + [
            (f"bisection-{col}-{d}", {k:v for k,v in data.items() if v[2:4]==[f"vs-{d}",col]})
            for col in ("last","all") for d in (3,8)]:
        path = RUNS/"matrix"/(stem+".json")
        if not path.exists():
            put(path,tasks)
        assert read(path) == tasks and len(tasks) == (16 if stem=="bisection" else 4)
        print(stem, len(tasks), sha(path))


def controlled_pairs(job, fixed, phase, groups_in):
    """Keep the original sampling, order and warm-ups. Only substitute the control arm."""
    assert job.method == "vs" and not fixed
    baseline = Arm("vs_fast", job.divisor)
    for record, choice, item in original_pairs(job, fixed, phase, groups_in):
        assert choice == job or choice == Arm("full")
        yield record, (choice if choice == job else baseline), item


def protocol(spec):
    assert spec in requests().values()
    return dict(spec=spec, control=spec[2].replace("vs-", "vs_fast-"), candidate=spec[2],
                full_present=False, steps=64, score="matrix", independent_visual_passes=True)


def run(folder, dataset, candidate, projection, suite, length):
    metadata = protocol(["bisection",dataset,candidate,projection,suite,length])
    assert timing.pairs is original_pairs
    put(folder/"bisection.json", metadata)
    # Fresh process. The existing Selector supports both arms using the same loaded matrices.
    with patch.object(timing, "pairs", new=controlled_pairs):
        timing.main(folder, dataset, candidate, projection, suite, [int(length)])
    assert timing.pairs is original_pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("args", nargs=5)
    args = parser.parse_args()
    try:
        run(args.folder,*args.args)
    except torch.cuda.OutOfMemoryError:
        put(args.folder/"oom.json",dict(peak=torch.cuda.max_memory_allocated(),
                                        reserved=torch.cuda.max_memory_reserved()))
        raise
