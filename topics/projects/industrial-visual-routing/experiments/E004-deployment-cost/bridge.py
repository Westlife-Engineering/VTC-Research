"""Frozen cross-tower contrasts and native dense controls. All executions are untimed."""

from __future__ import annotations
import os, sys, argparse, shutil, shlex
from pathlib import Path
from shared.driver import newrun, inventory, iso, DEADLINE, dispatch
from shared.evidence import R, IND, verify_config, idrun, prepared, load, digest, atomic, spec
from shared.holdout import check_seal, config_hash
from timing_health import frozen_cohort
from sdpa import ADD, apply_backend, design, check_backend

E = Path(os.environ["E4"])
LOCKFILE = R / "inputs" / "drift-checks.json"


def cases(scale):
    table = frozen_cohort()
    anchors = {s["id"] for group in table.values() for key in ("timed", "warm") for s in group[key]}
    assert len(anchors) == 220
    observed = set()
    jobs = []
    for d in IND:
        crossed = scale == "7B" and d in ("TRODO", "KSDD2")
        for split in ("cal", "test") if crossed and d == "KSDD2" else ("test",):
            ids = [s["id"] for s in prepared(d, split) if crossed or s["id"] in anchors]
            assert not observed.intersection(ids) and len(ids) == len(set(ids))
            observed.update(ids)
            for i in range(0, len(ids), 24):
                chunk = ids[i : i + 24]
                jobs.append(
                    dict(
                        name=f"{len(jobs):03}-{d}-{split}",
                        source=d,
                        split=split,
                        ids=chunk,
                        native=sorted(set(chunk) & anchors),
                        cross=crossed,
                        predictions=len(chunk),
                        labels=["D"],
                        parity=False,
                    )
                )
    assert anchors <= observed
    assert sum(len(j["native"]) for j in jobs) == 220
    assert sum(j["predictions"] for j in jobs if j["cross"]) == (4608 if scale == "7B" else 0)
    assert len(observed) == (4684 if scale == "7B" else 220)
    return jobs


def protocol():
    check_seal()
    assert load(ADD)["protocol"] == design()
    return dict(
        backend_lock=digest(ADD),
        declaration=digest(E / "DRIFT.md"),
        dispatch=digest(E / "bridge.py"),
        worker=digest(E / "bridge_worker.py"),
        jobs={s: config_hash(cases(s)) for s in ("3B", "7B")},
    )


def prepare(args):
    scale = args.scale
    assert load(LOCKFILE)["protocol"] == protocol()
    s = scale[0]
    backend = args.backend
    tag = args.tag
    origin = idrun(("sd" if backend == "sdpa" else "") + "test" + s)
    cfg = verify_config(origin)
    if backend == "sdpa":
        check_backend(origin, cfg)
    assert cfg["backend"] == backend and cfg["scale"] == scale
    jobs = cases(scale)
    ancestors = [idrun(t + s) for t in ("anchor", "sdscore")]
    for t in ancestors:
        assert load(t / "complete.json")["config"] == digest(t / "config.json")
    run = newrun(tag)
    b = run / "snapshot/bench"
    b.mkdir()
    for f in E.glob("*.py"):
        shutil.copy2(f, b / f.name)
    shutil.copy2(E / "DRIFT.md", b / "DRIFT.md")
    amendment = dict(engine_patch=apply_backend(run)) if backend == "sdpa" else {}
    obj = dict(
        {
            k: cfg[k]
            for k in (
                "model",
                "model_dir",
                "interpreter",
                "backend",
                "scale",
                "seed",
                "dtype",
                "batch",
                "base",
            )
        },
        command=shlex.join(sys.orig_argv),
        created=iso(),
        run_id=run.name,
        tag=tag,
        kind="backend_diagnostic",
        worker="bench.bridge_worker",
        deadline=DEADLINE,
        jobs=jobs,
        parents=[a.name for a in ancestors],
        arms={"D": spec("D").dump()},
        **inventory(run, IND),
        **amendment,
    )
    for f in (
        LOCKFILE,
        ADD,
        R / "inputs/industrial-lock.json",
        R / "inputs/timing.json",
        R / "inputs/TRODO.review.json",
    ):
        obj["files"][str(f.relative_to(R))] = digest(f)
    for f in ("shared/engine.py", "shared/worker.py", "shared/specs.py", "shared/jobs.py"):
        assert obj["code"][f] == cfg["code"][f]
    atomic(run / "config.json", obj)
    print(iso(), run, len(jobs), sum(len(j["ids"]) for j in jobs), flush=True)
    return run


if __name__ == "__main__":
    if sys.argv[1:] == ["seal"]:
        assert not LOCKFILE.exists()
        atomic(LOCKFILE, dict(protocol=protocol(), created=iso(), command=shlex.join(sys.orig_argv)))
        print(digest(LOCKFILE))
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("tag")
        parser.add_argument("scale", choices=["3B", "7B"])
        parser.add_argument("backend", choices=["eager", "sdpa"])
        parser.add_argument("--devices", type=int, choices=range(1, 9), default=8)
        args = parser.parse_args()
        dispatch(prepare(args), args.devices)
