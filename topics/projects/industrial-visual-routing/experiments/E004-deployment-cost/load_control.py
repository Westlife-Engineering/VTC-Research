"""Repeat the same healthy 3B pairs on one UUID, with no concurrent project GPU task."""

from __future__ import annotations
import argparse, os, shutil
from pathlib import Path
from contextlib import contextmanager
from shared.evidence import R, load, atomic, idrun, digest, verify_config, tasks, raw_rows
from shared.driver import iso
import shared.driver as drv
from shared.holdout import check_seal
from dispatch import configure_timing
from timing_health import frozen_cohort, verify_order, health
from retest import subset
from sdpa import apply_backend, check_backend, ENGINE

BASE = {"eager": "time3", "sdpa": "sdtime3"}
FOLDER = Path(os.environ["E4"])
NAME = "007-defect-C"
CARD = (4, "GPU-0944de37-be30-db09-0684-03a22cc09a0a")
LENGTHS = (0, 16, 64)
RULE = R / "inputs/host-control.json"


def selection(orig, wanted):
    return subset(orig["jobs"], {("defect", "C", n) for n in wanted})


def overlap(worker):
    """Pin other project workers in the original period, including conservative interrupted bounds."""
    seen = {}
    for f in sorted(R.glob("20*/attempt-??/[0-7].json")):
        v = load(f)
        if v["start"] < worker["end"] and v.get("end", 0) > worker["start"]:
            seen[str(f.relative_to(R))] = digest(f)
    return seen


def design():
    check_seal()
    configs = {}
    for backend, tag in BASE.items():
        src = idrun(tag)
        cfg = verify_config(src)
        assert (cfg["scale"], cfg["backend"], cfg["worker"], cfg["suite"]) == (
            "3B",
            backend,
            "bench.measure",
            "main",
        )
        assert load(src / "outputs" / (NAME + ".done"))["uuid"] == CARD[1]
        jobs = selection(cfg, LENGTHS)
        assert len(jobs) == 1 and jobs[0]["name"] == NAME and jobs[0]["predictions"] == 1400
        configs[tag] = dict(
            run=src.name,
            sha=digest(src / "config.json"),
            receipt=digest(src / "complete.json"),
            jobs=jobs,
            overlapping=overlap(load(src / "attempt-01/4.json")),
        )
    return dict(
        card=list(CARD),
        controls=configs,
        files={p: digest(FOLDER / p) for p in ("CONCURRENCY.md", "load_control.py", "load_effects.py")},
    )


def units(run):
    cfg = verify_config(run)
    if cfg["backend"] == "sdpa":
        check_backend(run, cfg)
    matches = [(j, p) for j, p in tasks(run) if j["name"] == NAME]
    ((j, p),) = matches
    done = load(p.with_suffix("").with_suffix(".done"))
    rec = load(run / "attempt-01/4.json")
    assert rec["uuid"] == done["uuid"] == CARD[1] and rec["config_sha"] == digest(run / "config.json")
    assert j["task"] == "defect" and j["labels"] == ["D", "C"]
    events = list(raw_rows(p))
    ns = verify_order(j, events, "main", frozen_cohort())
    for n in ns:
        if n not in LENGTHS:
            continue
        block = [r for r in events if r["fixed"] == n]
        h = health(block, done, cfg["tag"], "main", "3B", j, rec)
        yield n, h, block


def key(r):
    return tuple(r[k] for k in ("id", "arm", "phase", "warm", "iteration", "order", "fixed"))


def align(ref, observed):
    index = {key(r): r for r in ref}
    assert len(index) == len(ref) == len(observed)
    for other in observed:
        a = index.pop(key(other))
        for k in (
            "job",
            "source",
            "sha",
            "generated_ids",
            "raw",
            "nt",
            "first_id",
            "stop",
            "yes",
            "no",
            "s",
            "index",
            "visual",
            "text",
            "rows",
            "kv_shape",
            "cache_prompt",
            "cache_final",
            "scale",
            "gpu",
        ):
            assert a[k] == other[k], (k, other["id"])
    assert not index


def review(backend, attempts):
    lock = load(RULE)
    src = idrun(BASE[backend])
    proto = verify_config(src)
    core = lock["protocol"]["controls"][BASE[backend]]
    assert core["sha"] == digest(src / "config.json") and core["receipt"] == digest(
        src / "complete.json"
    )
    originals = {}
    for n, h, block in units(src):
        assert h["status"] == "clean"
        originals[n] = block
    assert set(originals) == set(LENGTHS)
    accepted = {}
    ledger = []
    previous = [src.name]
    last = 0
    for run in attempts:
        cfg = verify_config(run)
        assert cfg["kind"] == "host_control" and cfg["parents"] == previous
        assert cfg["files"] == dict(proto["files"], **{"inputs/host-control.json": digest(RULE)})
        assert all(
            cfg[k] == proto[k]
            for k in (
                "worker",
                "scale",
                "suite",
                "model",
                "model_dir",
                "interpreter",
                "backend",
                "dtype",
                "batch",
                "seed",
                "base",
            )
        )
        for k in (
            "bench/measure.py",
            ENGINE,
            "shared/routing.py",
            "shared/driver.py",
            "shared/specs.py",
        ):
            assert cfg["code"][k] == proto["code"][k]
        for p, h in lock["protocol"]["files"].items():
            assert digest(run / "snapshot" / "bench" / p) == h
        assert cfg["jobs"] == selection(proto, set(LENGTHS) - set(accepted))
        assert cfg["card"] == list(CARD)
        (worker,) = list(run.glob("attempt-??/[0-7].json"))
        rec = load(worker)
        assert worker.stem == "4" and rec["start"] > last
        last = rec["end"]
        for n, h, block in units(run):
            align(originals[n], block)
            h["included"] = int(h["status"] == "clean")
            ledger.append(h)
            if h["included"]:
                assert n not in accepted
                accepted[n] = block
        previous.append(run.name)
    return originals, accepted, ledger


@contextmanager
def one_device():
    original = drv.inventory_gpu

    def eligible():
        return [x for x in original() if x == CARD]

    try:
        drv.inventory_gpu = eligible
        yield
    finally:
        drv.inventory_gpu = original


def launch(name, backend, previous):
    assert load(RULE)["protocol"] == design()
    _, valid, records = review(backend, previous)
    wanted = set(LENGTHS) - set(valid)
    assert wanted
    src = idrun(BASE[backend])
    base = verify_config(src)
    # The diagnostic is serialized with every other GPU worker of this project.
    assert not [f for f in R.glob("20*/attempt-??/[0-7].json") if load(f).get("end") is None]
    assert CARD in drv.inventory_gpu()
    assert shutil.disk_usage(R).free >= 100 * 1024**3
    tags = [BASE[backend]] + [load(p / "config.json")["tag"] for p in previous]
    run = configure_timing(name, "3B", "main", tags, ["C"])
    cfg = load(run / "config.json")
    assert all(base["files"][f] == h for f, h in cfg["files"].items())
    cfg.update(
        kind="host_control",
        backend=backend,
        card=list(CARD),
        jobs=selection(base, wanted),
        prior=records,
        files={**base["files"], "inputs/host-control.json": digest(RULE)},
    )
    if backend == "sdpa":
        cfg["engine_patch"] = apply_backend(run)
        cfg["code"][ENGINE] = cfg["engine_patch"]["after"]
    shutil.copy2(FOLDER / "CONCURRENCY.md", run / "snapshot/bench/CONCURRENCY.md")
    for k in ("bench/measure.py", ENGINE, "shared/routing.py", "shared/driver.py", "shared/specs.py"):
        assert cfg["code"][k] == base["code"][k]
    atomic(run / "config.json", cfg)
    print(iso(), run, cfg["jobs"][0]["predictions"], flush=True)
    with one_device():
        drv.dispatch(run, 1)
    _, valid, ledger = review(backend, previous + [run])
    print(
        "review",
        backend,
        [(r["tag"], r["fixed"], r["status"]) for r in ledger],
        "pending",
        sorted(set(LENGTHS) - set(valid)),
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["lock", "check", *BASE])
    cli.add_argument("name", nargs="?")
    cli.add_argument("--prior", nargs="*", default=[])
    args = cli.parse_args()
    if args.mode == "lock":
        assert not RULE.exists()
        atomic(RULE, dict(created=iso(), protocol=design()))
        print(digest(RULE))
    elif args.mode == "check":
        print(design()["card"])
        for backend in BASE:
            a, _, _ = review(backend, [])
            for block in a.values():
                align(block, block[::-1])
            print(backend, [len(b) for b in a.values()])
    else:
        assert args.name
        launch(args.name, args.mode, [idrun(k) for k in args.prior])


if __name__ == "__main__":
    main()
