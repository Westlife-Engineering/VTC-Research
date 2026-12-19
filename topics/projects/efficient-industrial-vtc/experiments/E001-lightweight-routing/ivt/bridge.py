"""Run label-free GPU interface checks only. No Real-IAD metadata, training or scores."""
from __future__ import annotations

from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
import torch

from .model import Host, tensor_hash
from .spec import E1, PROMPT, ROOT, SEED, put, sha
from .timing import Watch


def sources(folder):
    sources = {}
    for directory, package in (("E002-defect-context", "diagnostics"), ("E003-real-iad-scorer", "s0")):
        path = E1.parent / directory
        sys.path.insert(0, str(path))
        for source in sorted((path / package).glob("*.py")):
            dest = folder / "code" / source.relative_to(ROOT)
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, dest)
            assert sha(source) == sha(dest)
            sources[str(source.relative_to(ROOT))] = sha(dest)
    put(folder / "bridged_sources.json", sources)


@torch.inference_mode()
def run(folder):
    sources(folder)
    from diagnostics.geometry import Grid as EditGrid
    from diagnostics.operators import host_keep
    from s0.geometry import Grid, validate_restore
    from s0.head import HEADS, S0Head, budget_count, rank_rows, select_rows

    h = Host()
    watch = Watch()
    watch.read()
    # Deterministic tensor fixture. No photographed product or question labels.
    rgb = np.random.default_rng(SEED).integers(0, 256, (371, 553, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)
    taps = []
    token = h.vi.merger.register_forward_hook(lambda module, args, out: taps.append(out.detach()))
    try:
        first = h.prepare(image, PROMPT, check=True)
    finally:
        token.remove()
    assert len(taps) == 1
    grid = Grid(*first.shape)
    edits = EditGrid((image.height, image.width), (28*grid.h, 28*grid.w), first.shape)
    assert grid.n == 576 and first.query.shape == (grid.n, 3584)
    assert first.query.dtype == torch.bfloat16
    order = h.vi.get_window_index(torch.tensor(first.grid))[0]
    validate_restore(grid, taps[0], first.query, order)
    second = h.prepare(image, "Give a one word description.", check=True)
    assert torch.equal(first.query, second.query) and not torch.equal(first.inputs, second.inputs)
    assert host_keep(first, edits, tuple(range(grid.n))) is None
    checks = []
    for kind in HEADS:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            head = S0Head(kind)
        head = head.to(h.device).eval()
        scores = head(first.query, grid)
        assert scores.shape == (grid.n,) and torch.isfinite(scores).all()
        ranking = rank_rows(scores)
        assert torch.equal(rank_rows(head(second.query, grid)), ranking)
        prev = None
        for divisor in (3, 8):
            idx = select_rows(ranking, budget_count(grid.n, divisor))
            assert (idx.diff() > 0).all()
            if prev is not None:
                assert torch.isin(idx, prev).all()
            prev = idx
            for j, p in enumerate((first, second)):
                keep = host_keep(p, edits, tuple(idx.tolist()))
                assert torch.equal(keep, idx)
                generated = h.answer(p, keep, "last", limit=1, check=True)
                assert len(generated[0]) == 1
                checks.append(dict(kind=kind, d=divisor, prompt=j, n=grid.n, k=len(idx), selected=tensor_hash(idx),
                                   position=tensor_hash(generated[2]), sequence=generated[2].shape[2]))
        watch.read()
    assert len(checks) == 12
    put(folder / "summary.json", dict(source="synthetic noise only", seed=SEED, fixture=list(rgb.shape),
                                      trained=False, labeled_examples=0, grid=first.grid,
                                      visual=tensor_hash(first.query), checks=checks,
                                      peak=torch.cuda.max_memory_allocated(),
                                      reserved=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
