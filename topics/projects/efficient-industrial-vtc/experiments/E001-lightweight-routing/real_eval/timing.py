"""Single fresh process for one Real-IAD latency arm and one run direction."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
import gc
import gzip
import hashlib
import math
import os
from pathlib import Path
import socket
import time

import pynvml as nv
import torch

from ivt.model import Host
from ivt.route import Arm, Selector
from ivt.spec import BANKS, BASELINE, FREE, RUNS, SIZES, digest, put, sha, stable
from ivt.timing import Meter, REJECT, THERMAL, Watch
from real_eval.stimuli import Cohort

SCHEMA = "realiad-e001-timing-v1"
SHARDS = 4
WARM = 10
CAL_IMAGES = 8
DIRECTIONS = ("forward", "reverse")
PROJECTIONS = ("last", "all")
LENGTHS = (1, 8, 0)
FULL = Arm("full")
ARMS = {arm.name: arm for arm in (
    FULL,
    *(Arm(name, divisor) for name in ("prefix", *FREE, "balanced", *BANKS) for divisor in (3, 8)),
    *(Arm("resize", scale=scale) for scale in SIZES),
)}


def main_pairs(cohort):
    """One matched normal/visible pair per category, prioritizing frozen quick pairs."""
    quick = cohort.rows("quick_pairs")
    design = cohort.rows("design_pairs")
    when = {row["pair_id"]: row for row in design}
    if len(when) != len(design) or any(when.get(row["pair_id"]) != row for row in quick):
        raise ValueError("quick pairs must be identical to frozen design pairs")
    groups = {cohort.images[name].group: name for name in cohort.keys["design"]}
    selected = {}
    for row in quick + design:
        category = row["category"]
        if category in selected:
            continue
        names = tuple(groups[row[f"{state}_group_id"]] for state in ("visible", "normal"))
        if any((cohort.images[n].category, cohort.images[n].camera) != (category, row["camera"])
               for n in names):
            raise ValueError("design pairs must match category and camera")
        selected[category] = names
    if (len(selected) != 24 or len(quick) != 4
            or set(sum(tuple(selected.values())[:4], ())) != set(cohort.keys["quick"])):
        raise ValueError("unexpected Real-IAD timing pair count or quick membership")
    return tuple(selected.values())


def calibration_order(cohort, categories=None):
    """Frozen within-category order interleaved across categories."""
    grouped = defaultdict(list)
    for name in cohort.keys["calibration"]:
        category = cohort.images[name].category
        if categories is None or category in categories:
            grouped[category].append(name)
    if len({len(names) for names in grouped.values()}) != 1:
        raise ValueError("expected a balanced normal calibration inventory")
    return [name for level in zip(*grouped.values(), strict=True) for name in level]


def requests(cohort, scope, shard, direction):
    if scope == "main":
        images = sum(main_pairs(cohort)[shard::SHARDS], ())
    elif scope == "cal":
        images = calibration_order(cohort)[:CAL_IMAGES]
    else:
        images = cohort.keys["quick"]
    categories = {cohort.images[name].category for name in images}
    formal = (cohort.batches["calibration"] if scope == "cal" else cohort.batches["original"])
    timed = [q for name in images for q in formal[name] if scope != "cal" or q.repeat == 1]
    normals = calibration_order(cohort, categories)
    warm_images = [name for name in normals if name not in images][:WARM]
    warm = [q for name in warm_images for q in cohort.batches["calibration"][name] if q.repeat == 1]
    rows = timed + warm
    assert len(warm) == WARM and len(rows) == len({q.question_id for q in rows})
    groups = lambda seq: {cohort.images[q.native_image].group for q in seq}
    assert groups(timed).isdisjoint(groups(warm))
    assert len(groups(timed)) == len(images) == {"quick": 8, "cal": CAL_IMAGES, "main": 12}[scope]
    if direction == "reverse":
        timed.reverse()
        warm.reverse()
    return timed, warm


def input_record(cohort, q):
    info = cohort.images[q.native_image]
    return dict(id=q.question_id, kind=q.kind, image_id=info.name,
                source_sha256=info.source_sha256, rgb_sha256=info.pixels,
                category=info.category, camera=info.camera, group=info.group,
                prompt_sha256=digest(q.prompt), limit=q.limit)


def protocol(cohort, args, timed, warm):
    # A common inter-request gap keeps sustained load out of the shortest measurements.
    # The initial 672 quick check retains its original cadence, including all retries.
    pace = {} if args.scope == "quick" and args.edge == 672 else {
        "rest_ms": [130, 0, 90] if args.edge == 672 else [240, 120, 200]}
    if getattr(args, "condition", False):
        if args.scope == "quick" and args.edge == 672:
            raise ValueError("the original 672 quick check must retain its original setup")
        pace["setup_full_requests"] = 8
    return dict(schema=SCHEMA, design_sha256=cohort.sha, scope=args.scope, shard=args.shard,
                projection=args.projection, direction=args.direction, candidate=args.candidate,
                role=args.role, edge=args.edge, suite=args.suite, lengths=args.lengths,
                model=BASELINE, dtype="bfloat16", attention="sdpa", tf32=False, batch=1,
                timed=[input_record(cohort, q) for q in timed],
                warm=[input_record(cohort, q) for q in warm], deadline_unix=args.deadline_unix, **pace)


def require_time(deadline):
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError(f"Real-IAD timing input deadline reached at {deadline:g}")


def load_selector(arm, device, edge, bank_root, categories):
    if arm.method == "prefix":
        # The pinned processor rounds a square image to a multiple of 28.
        n = round(edge / 28) ** 2
        return None, torch.arange(arm.count(n), device=device)
    if arm.method in BANKS:
        from realbank import RealBankSelector

        return RealBankSelector(bank_root, {arm.method}, [("Real-IAD", c) for c in categories]), None
    return Selector({arm.method}, device), None


@torch.inference_mode()
def trial(host, watch, rgb, q, metadata, arm, selector, prefix, *, args, fixed, check):
    meter = Meter() if args.suite == "segments" else None
    before = watch.read()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    stamp = {"begin": time.perf_counter()}
    p = host.prepare(rgb, q.prompt, arm, edge=args.edge, meter=meter, check=check)
    if prefix is not None:
        keep, info = prefix, {}
    elif arm.method in BANKS:
        keep, info = selector.pick(arm, p, ("Real-IAD", metadata["category"]),
                                   camera=metadata["camera"], meter=meter)
    else:
        with meter.segment("select") if meter and arm.divisor > 1 else nullcontext():
            keep, info = selector.pick(arm, p)
    generated = host.answer(p, keep, args.projection, fixed=fixed, limit=q.limit,
                            check=check, meter=meter, stamp=stamp)
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    after = watch.read()

    # All checks, fingerprints and serialization follow the synchronized final ID.
    e2e = (stamp["end"] - stamp["begin"]) * 1000
    ttft = (stamp["first"] - stamp["begin"]) * 1000
    result = host.result(p, keep, generated, host.options(p, q.labels), fixed=fixed, detail=True)
    g, hh, ww = p.grid[0]
    side = round(args.edge / 28) if arm.method != "resize" else math.floor(args.edge * arm.scale / 28 + .5)
    assert (g, hh, ww) == (1, side * 2, side * 2) and result["n"] == side**2
    assert result["reference_n"] == 0 and result["k"] == arm.count(result["n"])
    assert 0 < ttft <= e2e and (not fixed or result["nt"] == fixed)
    assert 0 < result["nt"] <= (fixed or q.limit)
    if keep is not None:
        assert (keep.diff() > 0).all() and 0 <= keep[0] <= keep[-1] < len(p.query)
    if meter is not None:
        residual = e2e - sum(meter.spans.values())
        assert not meter.open and residual >= -1e-5
        result["parts"] = dict(**meter.spans, residual=max(0, residual))
    result.update(metadata, arm=arm.name, projection=args.projection, fixed=fixed,
                  direction=args.direction, route=info, before=before, after=after,
                  start_alloc=baseline, peak=allocated, reserved=reserved,
                  transient=allocated - baseline, e2e=e2e, ttft=ttft, stamp=stamp,
                  decode_ms=e2e - ttft, processor_px=[hh * 14, ww * 14])
    return result, generated[1]


def close_health(folder, fixed, watch, begin, warnings, start):
    end = watch.counters()
    delta = {name: end[name] - value for name, value in begin.items()}
    clean = min(delta.values()) >= 0 and not warnings and not any(delta[name] for name in THERMAL)
    record = dict(begin=begin, end=end, delta=delta, warnings=warnings, clean=clean,
                  seconds=time.time() - start)
    put(folder / f"health-{fixed}.json", record)
    return record


def run(args, folder, cohort, data, timed, warm):
    assert not torch.autograd._profiler_enabled() and not torch.distributed.is_initialized()
    require_time(args.deadline_unix)
    put(folder / "protocol.json", data)
    arm = FULL if args.role == "full" else ARMS[args.candidate]
    started = time.time()
    host = Host()
    watch = Watch()
    device_name = torch.cuda.get_device_name(host.device)
    assert "RTX 3090" in device_name and os.environ["CUDA_VISIBLE_DEVICES"] == watch.uid
    records = data["warm"] + data["timed"]
    categories = {row["category"] for row in records}
    load_started = time.monotonic()
    selector, prefix = load_selector(arm, host.device, args.edge, args.bank_root, categories)
    preload = time.monotonic() - load_started
    mapping = {row["id"]: row for row in records}
    torch.cuda.empty_cache()
    gc.collect()
    gc.disable()
    rows = 0
    health = {}
    with ExitStack() as stack:
        images = {}
        for name in dict.fromkeys(row["image_id"] for row in records):
            require_time(args.deadline_unix)
            images[name] = stack.enter_context(cohort.load(name))
        if data.get("setup_full_requests"):
            # All roles exercise exactly the same uncompressed path in this setup.
            # These normal images are drawn from warm-up only, never the measured cohort.
            setup = []
            defaults = Selector({"full"}, host.device)
            for q in warm[:data["setup_full_requests"]]:
                require_time(args.deadline_unix)
                rec, vector = trial(host, watch, images[q.native_image], q, mapping[q.question_id],
                                    FULL, defaults, None, args=args, fixed=8, check=True)
                setup.append(rec)
                del vector
            put(folder / "setup.json", setup)
            torch.cuda.synchronize()
        log_path = folder / "timing.jsonl.gz"
        raw_path = folder / "natural-first-bf16.bin.gz"
        log = stack.enter_context(gzip.open(log_path, "xt", compresslevel=1))
        # Keep lossless full-vocabulary values for projection audits on natural requests.
        raw = (stack.enter_context(gzip.open(raw_path, "xb", compresslevel=1))
               if 0 in args.lengths and args.suite == "wall" else None)
        for fixed in args.lengths:
            require_time(args.deadline_unix)
            pause = data.get("rest_ms", [0, 0, 0])[LENGTHS.index(fixed)] / 1000
            begin = watch.counters()
            warnings = []
            start = time.time()
            for is_warm, items in ((True, warm), (False, timed)):
                for ordinal, q in enumerate(items):
                    if pause:
                        time.sleep(pause)
                    require_time(args.deadline_unix)
                    rec, first = trial(host, watch, images[q.native_image], q, mapping[q.question_id],
                                       arm, selector, prefix, args=args, fixed=fixed,
                                       check=is_warm and ordinal == 0)
                    rec.update(warm=is_warm, ordinal=ordinal)
                    if raw is not None and fixed == 0 and not is_warm:
                        assert first.dtype == torch.bfloat16 and first.ndim == 1
                        bits = first.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                        assert hashlib.sha256(bits).hexdigest() == rec["first_hash"]
                        rec.update(first_offset=raw.tell(), first_bytes=len(bits))
                        raw.write(bits)
                    log.write(stable(rec) + "\n")
                    flags = (rec["before"]["reasons"] | rec["after"]["reasons"]) & REJECT
                    if flags:
                        warnings.append([rows, flags])
                    rows += 1
                log.flush()
            health[str(fixed)] = close_health(folder, fixed, watch, begin, warnings, start)
            print("complete length", fixed, "rows", rows, "clean", health[str(fixed)]["clean"], flush=True)
    files = [log_path, raw_path] if raw is not None else [log_path]
    if data.get("setup_full_requests"):
        files.append(folder / "setup.json")
    put(folder / "summary.json", dict(schema=SCHEMA, rows=rows, pid=os.getpid(), gpu=watch.uid,
                                     hostname=socket.gethostname(), affinity=sorted(os.sched_getaffinity(0)),
                                     torch=torch.__version__, device_name=device_name,
                                     driver_version=nv.nvmlSystemGetDriverVersion(),
                                     started=started, finished=time.time(), router_load=preload,
                                     protocol_sha256=sha(folder / "protocol.json"),
                                     files={p.name: sha(p) for p in files}, clean={k: v["clean"] for k, v in health.items()}))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("quick", "cal", "main"))
    parser.add_argument("candidate", choices=ARMS)
    parser.add_argument("projection", choices=PROJECTIONS)
    parser.add_argument("direction", choices=DIRECTIONS)
    parser.add_argument("role", choices=("full", "candidate"))
    parser.add_argument("--suite", choices=("wall", "segments"), default="wall")
    parser.add_argument("--edge", type=int, choices=(672, 1024), default=672)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--lengths", nargs="+", type=int, choices=LENGTHS)
    parser.add_argument("--bank-root", type=Path)
    parser.add_argument("--condition", action="store_true",
                        help="run the fixed common Full startup check before the per-arm warm-up")
    parser.add_argument("--deadline-unix", type=float, default=os.environ.get("REAL_DEADLINE"))
    parser.add_argument("--manifest", action="store_true", help="print frozen protocol and exit before GPU loading")
    args = parser.parse_args(argv)
    method = ARMS[args.candidate].method
    args.lengths = args.lengths or ([8] if args.scope == "cal" else list(LENGTHS))
    if args.lengths != [length for length in LENGTHS if length in args.lengths]:
        parser.error("lengths must be an ordered unique subset of 1 8 0")
    if args.scope == "cal" and (args.lengths != [8] or args.suite != "wall"):
        parser.error("calibration measures wall time with exactly 8 output IDs")
    if args.scope != "main" and args.shard != 0:
        parser.error("only the main cohort has four shards")
    if args.edge == 1024 and (args.scope != "quick" or method in (*BANKS, "balanced")):
        parser.error("1024px is a quick diagnostic for arm methods with a compatible grid")
    if args.role == "candidate" and method in BANKS and not args.bank_root and not args.manifest:
        parser.error("a normal bank root is required for this candidate")
    if args.candidate == "full" and args.role != "full":
        parser.error("standalone Full uses the full role")
    if args.deadline_unix is not None and not math.isfinite(args.deadline_unix):
        parser.error("deadline must be a finite Unix timestamp")
    return args


def main():
    args = parse_args()
    cohort = Cohort()
    timed, warm = requests(cohort, args.scope, args.shard, args.direction)
    data = protocol(cohort, args, timed, warm)
    if args.manifest:
        print(stable(data))
        return
    folder = Path(os.environ["REAL_OUTPUT"])
    try:
        run(args, folder, cohort, data, timed, warm)
    except (torch.cuda.OutOfMemoryError, TimeoutError) as exc:
        details = dict(error=str(exc), at=time.time(), deadline_unix=args.deadline_unix)
        if torch.cuda.is_initialized():
            details.update(peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
        failure = "deadline" if isinstance(exc, TimeoutError) else "oom"
        put(folder / f"{failure}.json", details)
        raise


if __name__ == "__main__":
    main()
