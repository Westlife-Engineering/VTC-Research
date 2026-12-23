"""Repeat the ten public wall pairs with a verified implicit causal prefill in both arms."""
from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import timing
from .ablate import CausalMask
from .model import Host
from .spec import RUNS, put, read, sha


def requests():
    return {f"implicit.last.{a.name}.{j}":
            ["implicit", f"public-{j}", a.name, "last", "wall", "0"]
            for a in timing.FREE_COMPARE for j in range(4)}


def save():
    rows = requests()
    path = RUNS / "matrix/implicit.json"
    if not path.exists():
        put(path, rows)
    assert read(path) == rows and len(rows) == 40
    print(len(rows), sha(path))


def run(folder, dataset, candidate, projection, suite, length):
    spec = ["implicit", dataset, candidate, projection, suite, length]
    assert spec in requests().values() and timing.Host is Host
    def make_host():
        h = Host()
        assert h.q.create_causal_mask is None
        h.q = CausalMask(h.q)
        put(folder/"attention.json", dict(spec=spec, mask="B1 unpadded implicit causal prefill",
            full=True, candidate=True, backend=h.lm.config._attn_implementation,
            torch=str(torch.__version__), initialized=h.q.base.__name__))
        return h
    # One new process per pair. Limit the binding to the local factory in the timing module.
    # The original class, original method code and model library stay untouched.
    with patch.object(timing, "Host", new=make_host):
        timing.main(folder, dataset, candidate, projection, suite, [int(length)])
    assert timing.Host is Host


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("args", nargs=5)
    a = p.parse_args()
    try:
        run(a.folder, *a.args)
    except torch.cuda.OutOfMemoryError:
        put(a.folder / "oom.json", dict(peak=torch.cuda.max_memory_allocated(),
                                       reserved=torch.cuda.max_memory_reserved()))
        raise
