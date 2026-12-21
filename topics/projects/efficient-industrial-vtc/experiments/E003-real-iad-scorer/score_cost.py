"""Measure the frozen S0 scoring branch on the GPU-resident design cache."""
from __future__ import annotations

import csv
import io
from itertools import islice
import math
import os
from pathlib import Path
import socket
from time import perf_counter_ns

import torch

from analysis4096.sources import load_design
from s0.fit4096 import TRAIN_GRID, _configure, _restore_epoch
from s0.geometry import MODEL_REVISION, WIDTH
from s0.head import HEADS, local_mean
from s0.manifest import DATASET_REVISION
from s0.recipe4096 import Recipe4096
from s0.records import atomic_bytes, canonical, code_fingerprint, read_json, sha_bytes, sha_file
import valgate


SCHEMA = "e003-s0-score-cost-v1"
FINAL = "1c7644a088b819288b5350810f60edbe68c4a705fa7aa93efb1510682b893e67"
DATA = "3635c7f0c9255b3b1e0087c3b65d452e2e3b167b0387df11bfd7a6947b6a9abf"
DESIGN = "adae936f051dccd2e3580519571e797b4860df244c3108829e1a815d4d5e9ef8"
EPOCH, SEED = 4, 42
WARMUP_VIEWS = 24
HEAD_ORDERS = (
    ("pointwise", "local", "global"), ("local", "global", "pointwise"),
    ("global", "pointwise", "local"), ("global", "local", "pointwise"),
    ("local", "pointwise", "global"), ("pointwise", "global", "local"),
)
SEGMENTS = ("cast", "norm", "aggregate_concat", "linear1", "gelu", "linear2")
TIMING_FIELDS = ("round", "view_index", "view_id", "head", "head_order", "cuda_full_ms",
                 *(f"cuda_{name}_ms" for name in SEGMENTS), "wall_full_ns")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _inputs(home, device):
    """Read the recorded winner once and verify every design-cache shard."""
    formal = home / "formal"
    final = read_json(formal / "final.json", FINAL)
    require((final["schema"], final["epoch"], final["extend"], final["next_epoch"])
            == (valgate.SCHEMA, 140, False, None)
            and final["source_sha256"] == code_fingerprint(), "Unexpected S0 terminal record or source")
    last = read_json(formal / "decision-140.json", final["legacy_sha256"])
    valgate.verify_final(formal, final, last)
    design = load_design(home, DATA, DESIGN).split
    protocol = read_json(formal / "protocol.json", final["protocol_sha256"])
    require(protocol["design"] == DESIGN, "Formal record references another design cache")
    heads, checkpoints = {}, {}
    for kind in HEADS:
        winner = final["heads"][kind]["validation_best"]
        folder, original, row = valgate.selected(winner, kind)
        recipe = Recipe4096()
        require(folder == formal / "epoch-020" / kind and original["mode"] == "train"
                and original["recipe"] == recipe.resolved() and recipe.seed == SEED
                and winner["epoch"] == row["epoch"] == EPOCH
                and row["step"] == EPOCH * recipe.steps_per_epoch
                and original["design"] == design.provenance and original["train"]["sha256"] == protocol["train"]
                and (original["model_revision"], original["dataset_revision"]) == (MODEL_REVISION, DATASET_REVISION),
                f"Unexpected epoch, seed, input cache or model for {kind}")
        head = _restore_epoch(folder, winner["run_sha256"], row, kind, device).requires_grad_(False)
        require(not head.training and all(p.dtype == torch.float32 and p.device == device
                                         for p in head.parameters()), f"Expected a frozen FP32 head for {kind}")
        cost = analytic_cost(head)
        require(original["parameters"] == cost["parameters"]
                and original["linear_macs_per_view"] == cost["linear_macs_total"],
                f"Architecture differs from the recorded head for {kind}")
        heads[kind] = head
        checkpoints[kind] = dict(winner, step=row["step"], model_file=row["model"]["file"], analytic_cost=cost)
    return design, heads, checkpoints


def _noop():
    pass


def decomposed(head, rows, mark=_noop):
    """Replay the original B1 operators with optional markers at scoring boundaries."""
    batch = rows.unsqueeze(0)
    with torch.autocast(device_type=batch.device.type, enabled=False):
        mark()
        x = batch.detach().float()
        mark()
        x = head.norm(x)
        mark()
        if head.kind == "local":
            x = torch.cat((x, x - local_mean(x, TRAIN_GRID)), dim=-1)
            mark()
        elif head.kind == "global":
            x = torch.cat((x, x - x.mean(dim=1, keepdim=True)), dim=-1)
            mark()
        output = head.mlp[0](x)
        mark()
        output = head.mlp[1](output)
        mark()
        output = head.mlp[2](output)
        mark()
    return output.squeeze(-1)[0]


def analytic_cost(head):
    """Count mathematical operations per view, independently of the CUDA kernels."""
    h, w = TRAIN_GRID.h, TRAIN_GRID.w
    n = TRAIN_GRID.n
    linear1, linear2 = (n * layer.in_features * layer.out_features for layer in (head.mlp[0], head.mlp[2]))
    aggregation = None
    if head.kind == "local":
        edges = (3 * h - 2) * (3 * w - 2) - n
        aggregation = dict(neighbor_terms=edges, adds=(edges - n) * WIDTH, scales=n * WIDTH)
    elif head.kind == "global":
        aggregation = dict(neighbor_terms=n, adds=(n - 1) * WIDTH, scales=WIDTH)
    if aggregation is not None:
        aggregation.update(residual_subtractions=n * WIDTH, concat_output_elements=2 * n * WIDTH)
    return dict(parameters=sum(p.numel() for p in head.parameters()), linear1_macs=linear1,
                linear2_macs=linear2, linear_macs_total=linear1 + linear2, aggregation=aggregation)


def _score_bytes(scores):
    return scores.cpu().numpy().astype("<f4", copy=False).tobytes()


def verify_decomposition(heads, resident):
    """Compare exact FP32 bytes on all design views, outside both timers."""
    verification = {}
    for kind, head in heads.items():
        original = torch.stack([head(rows, TRAIN_GRID) for rows in resident])
        instrumented = torch.stack([decomposed(head, rows) for rows in resident])
        require(original.shape == instrumented.shape == (len(resident), TRAIN_GRID.n)
                and original.dtype == instrumented.dtype == torch.float32
                and torch.isfinite(original).all().item(), f"Invalid original B1 logits for {kind}")
        original_bytes, instrumented_bytes = _score_bytes(original), _score_bytes(instrumented)
        require(original_bytes == instrumented_bytes, f"Decomposed B1 logits differ bytewise for {kind}")
        verification[kind] = dict(views=len(resident), scores_per_view=TRAIN_GRID.n,
                                  original_sha256=sha_bytes(original_bytes),
                                  decomposed_sha256=sha_bytes(instrumented_bytes))
    return verification


def measurement_order(round_number, n):
    indices = range(n) if round_number == 1 else reversed(range(n))
    for index in indices:
        order = HEAD_ORDERS[index % len(HEAD_ORDERS)]
        yield index, order if round_number == 1 else order[::-1]


def _event_duration(start, end):
    duration = start.elapsed_time(end)
    require(math.isfinite(duration) and duration >= 0, "Invalid CUDA event duration")
    return duration


def _cuda_full(head, rows, events, stream):
    start, end = events
    start.record(stream)
    scores = head(rows, TRAIN_GRID)
    end.record(stream)
    end.synchronize()
    return _event_duration(start, end)


def _cuda_segments(head, rows, events, stream):
    markers = iter(events)
    scores = decomposed(head, rows, lambda: next(markers).record(stream))
    events[-1].synchronize()
    names = SEGMENTS if head.kind != "pointwise" else tuple(name for name in SEGMENTS if name != "aggregate_concat")
    return {f"cuda_{name}_ms": _event_duration(start, end)
            for name, start, end in zip(names, events[:-1], events[1:], strict=True)}


def _wall_full(head, rows):
    torch.cuda.synchronize(rows.device)
    start = perf_counter_ns()
    scores = head(rows, TRAIN_GRID)
    torch.cuda.synchronize(rows.device)
    elapsed = perf_counter_ns() - start
    require(elapsed > 0, "Invalid synchronized wall duration")
    return elapsed


def _run_timings(heads, resident, ids):
    stream = torch.cuda.current_stream(resident.device)
    full = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
    segments = {kind: tuple(torch.cuda.Event(enable_timing=True)
                            for _ in range(len(SEGMENTS) + (kind != "pointwise"))) for kind in HEADS}
    rows = []
    peak = []
    for round_number in (1, 2):
        for index, order in islice(measurement_order(round_number, len(ids)), WARMUP_VIEWS):
            for kind in order:
                _cuda_full(heads[kind], resident[index], full, stream)
                _cuda_segments(heads[kind], resident[index], segments[kind], stream)
                _wall_full(heads[kind], resident[index])
        torch.cuda.reset_peak_memory_stats(resident.device)
        for index, order in measurement_order(round_number, len(ids)):
            image = resident[index]
            for position, kind in enumerate(order, start=1):
                head = heads[kind]
                if round_number == 1:
                    cuda_full = _cuda_full(head, image, full, stream)
                    pieces = _cuda_segments(head, image, segments[kind], stream)
                    wall_full = _wall_full(head, image)
                else:
                    wall_full = _wall_full(head, image)
                    pieces = _cuda_segments(head, image, segments[kind], stream)
                    cuda_full = _cuda_full(head, image, full, stream)
                rows.append(dict(round=round_number, view_index=index, view_id=ids[index], head=kind,
                                 head_order=position, cuda_full_ms=cuda_full, wall_full_ns=wall_full, **pieces))
        peak.append(dict(round=round_number,
                         allocated_bytes=torch.cuda.max_memory_allocated(resident.device),
                         reserved_bytes=torch.cuda.max_memory_reserved(resident.device)))
    return rows, peak


@torch.inference_mode()
def run(output: Path):
    """Write a timing receipt and per-view samples into the launcher's new output directory."""
    output = output.resolve(strict=True)
    require(output.is_dir() and not any(output.iterdir()), "Expected a new empty launcher output directory")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one allocated CUDA device")
    device = torch.device("cuda:0")
    runtime = _configure(device)
    require(runtime["model"] == "NVIDIA GeForce RTX 3090", "Expected the authorized RTX 3090")
    home = Path(os.environ["IVT_RUNS"]).resolve(strict=True) / "E003" / "real-s0"
    design, heads, checkpoints = _inputs(home, device)
    resident = design.rows.to(device)
    torch.cuda.synchronize(device)
    verification = verify_decomposition(heads, resident)
    print("S0 input receipts and all B1 decompositions verified", flush=True)
    observations, peak = _run_timings(heads, resident, design.ids)
    require(len(observations) == 2 * len(design.ids) * len(heads), "Incomplete measurements")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=TIMING_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(observations)
    raw = buffer.getvalue().encode("utf-8")
    protocol = dict(
        schema=SCHEMA, scope="design exact B1 raw score forward", runs_root=str(home), seed=SEED, epoch=EPOCH,
        final_sha256=FINAL, data_lock_sha256=DATA, design=design.provenance,
        model_revision=MODEL_REVISION, dataset_revision=DATASET_REVISION,
        view_order_sha256=sha_bytes(canonical(list(design.ids))), views=len(design.ids), batch_size=1,
        grid=[TRAIN_GRID.h, TRAIN_GRID.w], width=WIDTH, merger_dtype="bfloat16", head_dtype="float32",
        resident_bytes=resident.numel() * resident.element_size(), device=str(device), host=socket.gethostname(),
        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), cpu_affinity=sorted(os.sched_getaffinity(0)),
        runtime=runtime, source_sha256=sha_file(Path(__file__)), s0_source_sha256=code_fingerprint(),
        checkpoints=checkpoints, exact_b1_verification=verification, peak_memory=peak, rounds=2,
        warmup_views_per_round=WARMUP_VIEWS, head_orders_round_1=HEAD_ORDERS,
        schedule="round 1 uses ascending cache order; round 2 reverses cache order and each view's head order",
        measurement_order={1: ["cuda_full", "cuda_segments", "wall_full"],
                           2: ["wall_full", "cuda_segments", "cuda_full"]},
        cuda_full="independent original forward; events bracket the call on the current CUDA stream",
        cuda_segments="separate forward; adjacent events bracket eager operators and can include launch gaps",
        wall_full="independent original forward; host timer starts after device sync and ends after final device sync",
        aggregation="mathematical mean and residual operations; neighbor terms count row contributions before "
                    "channel-wise replication; scales count one division or multiplication per mean element; "
                    "local implementation pools with center, subtracts center and computes valid counts",
        linear_macs="matrix products only; excludes bias, GELU, normalization and residual arithmetic",
        excluded=["I/O", "host-to-device copies", "visual tower", "ranking", "selection", "7B generation"],
        timings=dict(file="timings.csv", rows=len(observations), sha256=sha_bytes(raw)),
    )
    atomic_bytes(output / "timings.csv", raw)
    payload = canonical(protocol)
    atomic_bytes(output / "protocol.json", payload)
    print(f"S0 cost complete: {len(observations)} observations, protocol sha256 {sha_bytes(payload)}", flush=True)
    return protocol
