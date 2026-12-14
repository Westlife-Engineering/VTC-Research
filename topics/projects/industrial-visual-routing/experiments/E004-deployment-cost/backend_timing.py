"""Same workloads, sibling process and calibration, no mixing of backends."""

from __future__ import annotations
import os, sys, argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import timing_health as health
from shared.driver import iso, dispatch
from shared.evidence import idrun, load, R, digest, atomic, verify_config, parentruns
from shared.holdout import check_seal, config_hash
from dispatch import configure_timing
from segment_scope import ADDENDUM, PATCHED_FILE, patched, verify_patch
from scoped_dispatch import current
from retest import subset
from sdpa import ADD, apply_backend, check_backend, labels, design, ENGINE


def anchor(run, scale):
    rec = load(run / "complete.json")
    assert rec["config"] == digest(run / "config.json")
    refs = {}
    for name in ("reference.json", "summary.json", "quality.csv", "drift.csv", "cutoffs.csv"):
        p = run / "outputs" / name
        h = rec["outputs"]["outputs/" + name]["sha"]
        assert digest(p) == h
        refs[str(p.relative_to(R))] = h
    q = load(run / "outputs/summary.json")
    assert q["input_mismatch"] == 0 and q["scale"] == scale and q["backend"] == "sdpa"
    assert q["arms"] == labels(scale) and q["references"] == 220 and q["protocol"] == digest(ADD)
    ref = load(run / "outputs/reference.json")
    test = R / ref["raw"]
    cfg = verify_config(test)
    check_backend(test, cfg)
    assert cfg["kind"] == "sdpa_test" and cfg["scale"] == scale and cfg["arms"] == ref["arms"]
    assert ref["config"] == digest(test / "config.json")
    return ref, refs


def verify_sdpa(runs):
    check_seal()
    assert runs and len(runs) == len(set(runs))
    configs = [verify_config(p) for p in runs]
    first = configs[0]
    scale, suite = first["scale"], first["suite"]
    assert [c["created"] for c in configs] == sorted(c["created"] for c in configs)
    assert suite in ("main", "segments") and first["kind"] == "sdpa_timing"
    assert first["backend"] == "sdpa"
    assert config_hash(first["jobs"]) == load(ADD)["protocol"]["scales"][scale][suite]
    if "first_wave" in first:
        assert suite == "main" and first["first_wave"] == preferred_cards(
            idrun("time" + scale[0]), first["jobs"]
        )
    summary = R / first["parents"][0]
    ref, files = anchor(summary, scale)
    for idx, (r, cfg) in enumerate(zip(runs, configs, strict=True)):
        check_backend(r, cfg)
        verify_patch(r, cfg)
        for k in (
            "kind",
            "suite",
            "scale",
            "model",
            "model_dir",
            "interpreter",
            "batch",
            "seed",
            "dtype",
            "backend",
            "base",
            "worker",
            "files",
            "engine_patch",
        ):
            assert cfg[k] == first[k]
        for k in (
            "bench/measure.py",
            ENGINE,
            "shared/routing.py",
            "shared/specs.py",
            "shared/jobs.py",
            "bench/timing_health.py",
        ):
            assert cfg["code"][k] == first["code"][k]
        for f, h in files.items():
            assert cfg["files"][f] == h
        assert all(cfg[k] == x for k, x in ref["protocol"].items())
        assert all(ref["arms"][l] == v for l, v in cfg["arms"].items())
        assert load(summary / "complete.json")["at"] < cfg["created"]
        if idx:
            assert cfg["parents"] == [p.name for p in runs[:idx]]
            assert cfg["parent_receipts"] == {p.name: digest(p / "complete.json") for p in runs[:idx]}
            done, missing = review_prior(runs[:idx], first)
            assert cfg["jobs"] == subset(first["jobs"], missing) and cfg["eligibility"] == done
    return first


def review_prior(runs, first):
    # Runs 0..i-1 have already been checked, so repeat only the eligibility pass.
    def validated(prefix):
        assert prefix == runs
        return first

    guard = health.verify_suites
    try:
        health.verify_suites = validated
        return health.review(runs)
    finally:
        health.verify_suites = guard


@contextmanager
def independent_backend():
    # Only the format guard changes in this CPU process. Use the original
    # ordering, health rules, selection, timing distributions and prefix checks.
    guard = health.verify_suites
    try:
        health.verify_suites = verify_sdpa
        yield
    finally:
        health.verify_suites = guard


def inspect(runs):
    with independent_backend():
        ledger, missing = health.review(runs)
    print(
        "health",
        Counter(row["status"] for row in ledger),
        "selected",
        sum(x["included"] for x in ledger),
        "pending",
        len(missing),
        sorted(missing),
        flush=True,
    )
    return ledger, missing


def preferred_cards(base, jobs):
    """Try to repeat the first GPU allocations without modifying the worker or the job list."""
    pairs = []
    shards = {j["key"]: j["sha"] for j in load(base / "complete.json")["shards"]}
    for j in jobs[:8]:
        p = base / "outputs" / (j["name"] + ".done")
        assert digest(p) == shards[j["name"]]
        done = load(p)
        assert done["key"] == j["name"]
        pairs.append(done["uuid"])
    assert len(pairs) == len(set(pairs)) == 8
    return dict(
        source=base.name, receipt=digest(base / "complete.json"), uuids=pairs, spacing_seconds=2.5
    )


@contextmanager
def first_wave(policy):
    """Stagger admission only. Retain the driver’s live idle, lease and process safeguards."""
    import time
    import shared.driver as drv

    if not policy:
        yield
        return
    preferred = policy["uuids"]
    assert len(set(preferred)) == len(preferred) == 8
    previous = drv.inventory_gpu
    start = time.monotonic()

    def choose():
        idle = previous()
        if any(uuid not in preferred for _, uuid in idle):
            return idle
        width = 1 + int((time.monotonic() - start) / policy["spacing_seconds"])
        return sorted(
            (pair for pair in idle if pair[1] in preferred[:width]), key=lambda p: preferred.index(p[1])
        )

    try:
        drv.inventory_gpu = choose
        yield
    finally:
        drv.inventory_gpu = previous


def launch(args):
    assert load(ADD)["protocol"] == design()
    scale = args.scale
    suite = args.suite
    score = idrun(args.score)
    ref, files = anchor(score, scale)
    same = ("time" if suite == "main" else "parts") + scale[0]
    orig = idrun(same)
    base = verify_config(orig)
    assert base["backend"] == "eager"
    jobs = base["jobs"]
    names = labels(scale)[1:]
    parents = [args.score, same]
    if args.retry:
        parents = args.retry
        prior = [idrun(t) for t in parents]
        before = verify_config(prior[0])
        assert (
            before["suite"] == suite and before["scale"] == scale and before["parents"][0] == score.name
        )
        ledger, missing = inspect(prior)
        if not missing:
            return
        jobs = subset(jobs, missing)
        names = list(dict.fromkeys(j["labels"][1] for j in jobs))
    run = configure_timing(args.tag, scale, suite, parents, names)
    cfg = load(run / "config.json")
    cfg.update(kind="sdpa_timing", backend="sdpa", engine_patch=apply_backend(run))
    cfg["code"][ENGINE] = cfg["engine_patch"]["after"]
    cfg["files"]["inputs/backend-protocol.json"] = digest(ADD)
    cfg["files"].update(files)
    if suite == "segments":
        proof = load(ADDENDUM)
        for k, v in current().items():
            assert proof[k] == v
        amend = proof["amendment"]
        path = run / "snapshot" / PATCHED_FILE
        with path.open("x") as f:
            f.write(patched(run / "snapshot/bench/measure.py"))
        cfg.update(worker=amend["worker"], amendment=amend)
        cfg["code"][PATCHED_FILE] = digest(path)
        cfg["files"]["inputs/segment-scope.json"] = digest(ADDENDUM)
    verify_patch(run, cfg)
    if args.retry:
        assert cfg["files"] == before["files"]
        cfg.update(
            jobs=jobs,
            eligibility=ledger,
            retry_policy="first complete clean pair on the same backend",
            parent_receipts={p.name: digest(p / "complete.json") for p in prior},
        )
    assert cfg["jobs"] == jobs and cfg["worker"] == base["worker"]
    for k, v in ref["protocol"].items():
        assert cfg[k] == v
    for k in ("bench/measure.py", "shared/routing.py", "shared/jobs.py", "shared/specs.py"):
        assert cfg["code"][k] == base["code"][k]
    assert all(cfg["arms"][l] == ref["arms"][l] for l in names)
    if suite == "main" and not args.retry and args.devices == 8:
        cfg["first_wave"] = preferred_cards(orig, jobs)
    atomic(run / "config.json", cfg)
    print(iso(), run, len(jobs), sum(j["predictions"] for j in jobs), flush=True)
    with first_wave(cfg.get("first_wave")):
        dispatch(run, min(args.devices, len(jobs)))


def main():
    if sys.argv[1] == "check":
        inspect([idrun(t) for t in sys.argv[2:]])
        return
    if len(sys.argv) == 2:
        from timing_results import read_reference, preflight

        score, *runs = parentruns()
        ref = read_reference(score, runs)
        assert load(runs[0] / "config.json")["parents"][0] == score.name
        with independent_backend():
            preflight(ref, runs, Path(sys.argv[1]))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("scale", choices=["3B", "7B"])
    parser.add_argument("suite", choices=["main", "segments"])
    parser.add_argument("score")
    parser.add_argument("--retry", nargs="+")
    parser.add_argument("--devices", type=int, choices=range(1, 9), default=8)
    launch(parser.parse_args())


if __name__ == "__main__":
    main()
