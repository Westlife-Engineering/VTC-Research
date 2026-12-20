"""Run label-free GPU interface checks only. No Real-IAD metadata, training or scores."""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
import torch

from .model import Host, tensor_hash
from .spec import E1, PROMPT, ROOT, SEED, put, sha
from .timing import Watch


def direct_reference(scores, height, width):
    """Independent scalar check of the three uncalibrated host readouts."""
    values = scores.detach().cpu().tolist()
    assert len(values) == height * width and all(map(math.isfinite, values))
    ordered = sorted(range(len(values)), key=lambda i: -values[i])
    row, col = divmod(ordered[0], width)
    top = ordered[:math.ceil(len(values) / 100)]
    return dict(max=values[ordered[0]], top_one_percent=math.fsum(values[i] for i in top) / len(top),
                quadrant=("top" if row + .5 < height / 2 else "bottom") + "-" +
                         ("left" if col + .5 < width / 2 else "right"))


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
    from diagnostics.host_records import HostRecord, freeze_request, prepare_query
    from s0.e001 import Question, answers_for_view
    from s0.geometry import Grid, validate_restore
    from s0.head import HEADS, S0Head, budget_count, rank_rows, select_rows

    h = Host()
    watch = Watch()
    watch.read()
    # Deterministic tensor fixture. No photographed product or question labels.
    rgb = np.random.default_rng(SEED).integers(0, 256, (371, 553, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)
    qa = (Question("binary", "synthetic", PROMPT, ()),
          Question("appearance", "synthetic", "How does the image appear?", ("Uniform", "Varied")))
    requests = [freeze_request(q.view_id, q.question_id, image, q.prompt) for q in qa]
    taps = []
    token = h.vi.merger.register_forward_hook(lambda module, args, out: taps.append(out.detach()))
    try:
        q0 = prepare_query(h, requests[0], image, qa[0].prompt)
        first = q0.prompt
    finally:
        token.remove()
    assert len(taps) == 1
    grid = Grid(*first.shape)
    edits = EditGrid((image.height, image.width), (28*grid.h, 28*grid.w), first.shape)
    assert grid.n == 576 and first.query.shape == (grid.n, 3584)
    assert first.query.dtype == torch.bfloat16
    order = h.vi.get_window_index(torch.tensor(first.grid))[0]
    validate_restore(grid, taps[0], first.query, order)
    q1 = prepare_query(h, requests[1], image, qa[1].prompt)
    second = q1.prompt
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
        reference = direct_reference(scores, grid.h, grid.w)
        put(folder / f"{kind}-cells.json", dict(kind=kind, grid=[grid.h, grid.w],
                                                dtype=str(scores.dtype), logits=scores.cpu().tolist()))
        ranking = rank_rows(scores)
        assert torch.equal(rank_rows(head(second.query, grid)), ranking)
        selections = {d:select_rows(ranking, budget_count(grid.n,d)) for d in (3,8)}
        assert torch.isin(selections[8], selections[3]).all()
        independent = list(answers_for_view(h, head, image, qa))
        assert len(independent) == 6
        for j, q in enumerate((q0, q1)):
            for column, divisor in enumerate((1, 3, 8)):
                idx = selections.get(divisor)
                rows = tuple(idx.tolist()) if divisor != 1 else None
                if rows is not None:
                    keep = host_keep(q.prompt, edits, rows)
                    assert torch.equal(keep, idx) and (idx.diff() > 0).all()
                record = q.answer(f"{kind}-{divisor}", rows, options=qa[j].labels,
                                  limit=8 if qa[j].options else 32)
                restored = HostRecord.from_dict(record.to_dict())
                value = restored.result_for(requests[j], record.arm)
                try:
                    restored.result_for(requests[1-j], record.arm)
                except ValueError:
                    pass
                else:
                    raise AssertionError("a record matched a different question")
                other = independent[3*j+column]
                assert other["divisor"] == divisor and other["question_id"] == qa[j].question_id
                assert all(other[k] == v for k, v in value.items())
                assert other["direct_scores"] == reference
                checks.append(dict(kind=kind, d=divisor, prompt=j, n=grid.n, k=value["k"],
                                   direct=reference,
                                   selected=value["selected_sha"], position=value["position_hash"],
                                   sequence=value["length"], envelope=record.sha256, nt=value["nt"]))
                put(folder / f"{kind}-{j}-{divisor}.json", dict(e002=record.to_dict(), e003=other))
        watch.read()
    assert len(checks) == 18
    put(folder / "summary.json", dict(source="synthetic noise only", seed=SEED, fixture=list(rgb.shape),
                                      trained=False, labeled_examples=0, grid=first.grid,
                                      visual=tensor_hash(first.query), checks=checks,
                                      peak=torch.cuda.max_memory_allocated(),
                                      reserved=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
